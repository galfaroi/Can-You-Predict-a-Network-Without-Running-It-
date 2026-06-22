"""Profile production estimator: FLOP breakdown + wall-time by stage.

Run: python scripts/profile_estimator.py
"""

from __future__ import annotations

import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

import flopscope as flops
import flopscope.numpy as fnp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from estimator import (  # noqa: E402
    Estimator,
    _ANTITHETIC,
    _forward_to_final_preact,
    _sample_count,
    _sample_inputs,
    _whiten_fold,
)
from local_engine import build_mlp  # noqa: E402

BUDGET = int(2.72e11)
WARMUP = 2
REPS = 5


def _timed_predict(est: Estimator, mlp, budget: int):
    """Return (total_s, stage_seconds dict) for one predict()."""
    k = _sample_count(budget, mlp.width, mlp.depth)
    rng = fnp.random.default_rng(mlp.seed)
    stages: dict[str, float] = {}

    t0 = time.perf_counter()
    t = time.perf_counter()
    x = _sample_inputs(rng, k, mlp.width)
    stages["sample_inputs"] = time.perf_counter() - t

    t = time.perf_counter()
    x0 = _whiten_fold(x, mlp.weights[0])
    stages["whiten_fold_L0"] = time.perf_counter() - t

    t = time.perf_counter()
    h = x0
    for w in mlp.weights[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
    stages["hidden_L1-L30"] = time.perf_counter() - t

    t = time.perf_counter()
    z = h @ mlp.weights[-1]
    stages["final_preact"] = time.perf_counter() - t
    stages["forward"] = (
        stages["whiten_fold_L0"] + stages["hidden_L1-L30"] + stages["final_preact"]
    )

    t = time.perf_counter()
    final_mean = fnp.mean(fnp.maximum(z, 0.0), axis=0)
    stages["final_mean"] = time.perf_counter() - t

    t = time.perf_counter()
    zero_rows = fnp.zeros((mlp.depth - 1, mlp.width))
    out = fnp.concatenate([zero_rows, final_mean[None, :]], axis=0)
    stages["pack_output"] = time.perf_counter() - t

    stages["total"] = time.perf_counter() - t0
    return stages, k, out


def main() -> None:
    mlp = build_mlp(width=256, depth=32, seed=0)
    est = Estimator()
    est.setup(type("C", (), {"seed": 0})())

    k = _sample_count(BUDGET, mlp.width, mlp.depth)
    print(f"Production profile | budget={BUDGET:.2e} k={k} width=256 depth=32\n")

    # --- FLOP breakdown (single run) ---
    print("=" * 60)
    print("FLOP breakdown (flopscope budget_summary)")
    print("=" * 60)
    with flops.BudgetContext(flop_budget=BUDGET, quiet=True):
        _ = est.predict(mlp, BUDGET)
        flops.budget_summary()

    # --- Wall-time by stage ---
    print("\n" + "=" * 60)
    print(f"Wall-time by stage ({REPS} reps after {WARMUP} warmup)")
    print("=" * 60)

    for _ in range(WARMUP):
        est.predict(mlp, BUDGET)

    acc: dict[str, list[float]] = {}
    for _ in range(REPS):
        stages, _, _ = _timed_predict(est, mlp, BUDGET)
        for name, dt in stages.items():
            acc.setdefault(name, []).append(dt)

    total_mean = sum(acc["total"]) / len(acc["total"])
    print(f"\n{'stage':>14} {'mean ms':>10} {'% wall':>8} {'FLOP tracked':>14}")
    print("-" * 52)
    flop_tracked = {
        "sample_inputs": "RNG (~16/elem)",
        "forward": "yes (matmul/eigh)",
        "final_mean": "yes (mean/relu)",
        "pack_output": "no (free ops)",
    }
    for name in (
        "sample_inputs",
        "whiten_fold_L0",
        "hidden_L1-L30",
        "final_preact",
        "forward",
        "final_mean",
        "pack_output",
        "total",
    ):
        mean_ms = 1000 * sum(acc[name]) / len(acc[name])
        pct = 100 * (mean_ms / 1000) / total_mean if name != "total" else 100.0
        ft = flop_tracked.get(name, "")
        print(f"{name:>14} {mean_ms:>10.2f} {pct:>7.1f}% {ft:>14}")

    rm_s = total_mean
    lambda_flops = 1e11
    rm_flops = lambda_flops * rm_s
    print(f"\nResidual wall-time R_m ≈ {rm_s*1000:.1f} ms/run")
    print(f"λ·R_m ≈ {rm_flops/1e9:.2f}e9 FLOP-equiv (@ λ=1e11 FLOPs/s)")

    with flops.BudgetContext(flop_budget=BUDGET, quiet=True) as ctx:
        est.predict(mlp, BUDGET)
        f_flops = ctx.flops_used
        rm_ctx = ctx.residual_wall_time_s or 0.0
    util_f = f_flops / BUDGET
    util_c = (f_flops + lambda_flops * rm_ctx) / BUDGET
    print(f"F_m (analytical) = {f_flops/1e9:.3f}e10  util_F = {util_f:.3f}")
    print(f"flopscope residual (in ctx) R_m = {rm_ctx*1000:.2f} ms")
    print(f"C_m (ctx residual) util_C = {util_c:.3f}")

    # --- cProfile top functions ---
    print("\n" + "=" * 60)
    print("cProfile top 20 (cumulative time)")
    print("=" * 60)
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(3):
        est.predict(mlp, BUDGET)
    pr.disable()
    buf = io.StringIO()
    ps = pstats.Stats(pr, stream=buf).sort_stats("cumulative")
    ps.print_stats(20)
    print(buf.getvalue())


if __name__ == "__main__":
    main()
