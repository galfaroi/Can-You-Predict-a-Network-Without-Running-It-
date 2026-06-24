"""Audit production R_m: decompose wall-time vs F_m-tracked FLOPs.

Identifies avoidable fixed costs in gaussian+anti+fold-whiten path @ k≈9826.
Compares flopscope ctx.residual_wall_time_s vs manual stage timers.

Run: python scripts/audit_prod_rm.py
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
    _sample_count,
    _sample_inputs,
    _whiten_fold,
)
from local_engine import build_mlp  # noqa: E402

BUDGET = int(2.72e11)
LAM = 1e11
REPS = 8
WARMUP = 2


def time_stage(fn, reps: int = REPS) -> float:
    for _ in range(WARMUP):
        fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps


def whiten_fold_breakdown(x, w0):
    """Sub-stages of _whiten_fold."""
    n = x.shape[0] // 2
    u = x[:n]
    t = {}
    t0 = time.perf_counter()
    cov = (u.T @ u) / float(n)
    t["cov_uTu"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    eigvals, eigvecs = fnp.linalg.eigh(cov)
    t["eigh"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    eigvals = fnp.maximum(eigvals, 1e-6)
    inv_sqrt = (eigvecs / fnp.sqrt(eigvals)) @ eigvecs.T
    t["inv_sqrt_build"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    w0_folded = inv_sqrt @ w0
    t["w0_fold"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    out = fnp.maximum(x @ w0_folded, 0.0)
    t["x@w0_relu"] = time.perf_counter() - t0
    t["total"] = sum(t.values())
    return t


def main() -> None:
    mlp = build_mlp(256, 32, 0)
    est = Estimator()
    est.setup(type("C", (), {"seed": 0})())
    k = _sample_count(BUDGET, mlp.width, mlp.depth)
    w0 = mlp.weights[0]

    print("=" * 72)
    print(f"Production R_m audit  budget={BUDGET:.2e}  k={k}")
    print("=" * 72)

    # Full predict with flopscope ctx
    with flops.BudgetContext(flop_budget=BUDGET, quiet=True) as ctx:
        est.predict(mlp, BUDGET)
        f_m = ctx.flops_used
        r_ctx = ctx.residual_wall_time_s or 0.0

    print(f"\nflopscope ctx: F_m={f_m/1e9:.3f}e9  R_m={r_ctx*1000:.2f} ms  "
          f"C_m util={(f_m + LAM*r_ctx)/BUDGET:.4f}")

    # Manual stage breakdown
    rng = fnp.random.default_rng(0)
    x_ref = _sample_inputs(rng, k, mlp.width)

    t_sample = time_stage(lambda: _sample_inputs(fnp.random.default_rng(0), k, mlp.width))
    t_whiten = time_stage(lambda: _whiten_fold(x_ref, w0))

    sub_acc = {k: [] for k in ("cov_uTu", "eigh", "inv_sqrt_build", "w0_fold", "x@w0_relu", "total")}
    for _ in range(REPS):
        rng2 = fnp.random.default_rng(0)
        x = _sample_inputs(rng2, k, mlp.width)
        for _ in range(WARMUP):
            whiten_fold_breakdown(x, w0)
        t0 = time.perf_counter()
        sub = whiten_fold_breakdown(x, w0)
        for key in sub_acc:
            sub_acc[key].append(sub[key])

    def hidden_forward(x_in):
        h = _whiten_fold(x_in, w0)
        for w in mlp.weights[1:-1]:
            h = fnp.maximum(h @ w, 0.0)
        return h @ mlp.weights[-1]

    t_hidden = time_stage(lambda: hidden_forward(x_ref)) - t_whiten
    t_final = time_stage(
        lambda: fnp.mean(fnp.maximum(hidden_forward(x_ref), 0.0), axis=0)
    ) - t_whiten - t_hidden

    t_pack = time_stage(
        lambda: fnp.concatenate(
            [fnp.zeros((31, 256)), fnp.zeros((1, 256))], axis=0
        )
    )
    t_total = time_stage(lambda: est.predict(mlp, BUDGET))

    print(f"\n{'stage':>18} {'ms':>8} {'% total':>8} {'F_m tracked?':>14} {'avoidable?':>12}")
    print("-" * 66)
    stages = [
        ("sample_inputs", t_sample, "partial (RNG)", "already f32"),
        ("whiten_fold total", t_whiten, "yes (eigh/matmul)", "see sub"),
        ("hidden L1-L30", t_hidden, "yes", "no"),
        ("final preact+mean", t_final, "yes", "no"),
        ("pack zeros", t_pack, "no (free)", "already minimal"),
        ("TOTAL predict", t_total, "—", "—"),
    ]
    for name, dt, tracked, note in stages:
        print(f"{name:>18} {dt*1000:8.2f} {100*dt/t_total:7.1f}% {tracked:>14} {note:>12}")

    print(f"\n_whiten_fold sub-stages (mean of {REPS} reps):")
    for key in ("cov_uTu", "eigh", "inv_sqrt_build", "w0_fold", "x@w0_relu", "total"):
        ms = 1000 * sum(sub_acc[key]) / len(sub_acc[key])
        pct = 100 * ms / (1000 * t_whiten)
        print(f"  {key:>16} {ms:7.2f} ms  ({pct:5.1f}% of whiten_fold)")

    # Untracked residual estimate
    tracked_ms = (t_sample + t_whiten + t_hidden + t_final + t_pack) * 1000
    total_ms = t_total * 1000
    gap_ms = total_ms - tracked_ms
    print(f"\nManual sum stages: {tracked_ms:.1f} ms  total: {total_ms:.1f} ms  gap: {gap_ms:.1f} ms")
    print(f"flopscope R_m: {r_ctx*1000:.2f} ms  (includes Python/framework overhead)")

    # What-if: if eigh+inv_sqrt were free (impossible — in F_m), vs if sample were 2× faster
    eigh_ms = 1000 * sum(sub_acc["eigh"]) / len(sub_acc["eigh"])
    inv_ms = 1000 * sum(sub_acc["inv_sqrt_build"]) / len(sub_acc["inv_sqrt_build"])
    print(f"\nWhat-if savings (wall-time only; eigh IS in F_m budget):")
    print(f"  eigh alone: {eigh_ms:.2f} ms → +{LAM*eigh_ms/1000/1e9:.2f}e9 FLOP-equiv if R_m")
    print(f"  inv_sqrt build: {inv_ms:.2f} ms")
    print(f"  sample 2× faster: save {t_sample*500:.2f} ms → +{LAM*t_sample*0.5/1e9:.2f}e9 k headroom")

    per_sample = 32 * (2 * 256 * 256 + 256) + 256 * 256
    fixed = 151_000_000 + 2 * (2 * 256**3)
    for label, save_s in [
        ("sample −50% R_m", t_sample * 0.5),
        ("whiten_fold −30% R_m", t_whiten * 0.3),
        ("both", t_sample * 0.5 + t_whiten * 0.3),
    ]:
        extra_k = int(LAM * save_s / per_sample)
        flop_budget = int(0.155 * BUDGET)
        k_now = (flop_budget - fixed) // per_sample
        print(f"  {label:25s}: ~+{extra_k} samples (k {k_now}→{k_now+extra_k}) if R_m only")

    print("\n" + "=" * 72)
    print("cProfile top 15 (production predict)")
    print("=" * 72)
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(3):
        est.predict(mlp, BUDGET)
    pr.disable()
    buf = io.StringIO()
    pstats.Stats(pr, stream=buf).sort_stats("cumulative").print_stats(15)
    print(buf.getvalue())

    print("Leader-gap hypothesis:")
    print("  Production R_m is dominated by forward matmuls (F_m-tracked), not hidden fixed costs.")
    print("  Untracked R_m in prod is small vs LHS ppf; leader edge likely variance/k tuning,")
    print("  not avoidable eigh overhead (eigh is already paid in F_m with matched accounting).")


if __name__ == "__main__":
    main()
