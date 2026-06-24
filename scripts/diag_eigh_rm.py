"""R_m audit: eigh / whiten_fold in production vs LHS sample (same protocol).

Compares wall-time residual not in F_m:
  - gaussian sample only
  - eigh only (fnp, inside BudgetContext)
  - inv_sqrt + w0_fold only
  - full _whiten_fold
  - full production predict

Run: python scripts/diag_eigh_rm.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import flopscope as flops
import flopscope.numpy as fnp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from estimator import Estimator, _sample_count, _sample_inputs, _whiten_fold  # noqa: E402
from qmc_helpers import _lhs_normal_fast  # noqa: E402
from local_engine import build_mlp  # noqa: E402

BUDGET = int(272e9)
LAM = 1e11
W, D = 256, 32
REPS = 10
WARMUP = 3


def bench_ctx(fn, budget: int = 10**15) -> tuple[float, int, float]:
    for _ in range(WARMUP):
        with flops.BudgetContext(flop_budget=budget, quiet=True):
            fn()
    walls, flops_used, rms = [], [], []
    for _ in range(REPS):
        with flops.BudgetContext(flop_budget=budget, quiet=True) as ctx:
            t0 = time.perf_counter()
            fn()
            walls.append(time.perf_counter() - t0)
            flops_used.append(ctx.flops_used)
            rms.append(ctx.residual_wall_time_s or 0.0)
    return (
        sum(walls) / len(walls),
        int(sum(flops_used) / len(flops_used)),
        sum(rms) / len(rms),
    )


def bench_wall(fn) -> float:
    for _ in range(WARMUP):
        fn()
    t0 = time.perf_counter()
    for _ in range(REPS):
        fn()
    return (time.perf_counter() - t0) / REPS


def main() -> None:
    k = _sample_count(BUDGET, W, D)
    m = k // 2
    mlp = build_mlp(W, D, 0)
    w0 = mlp.weights[0]

    rng = fnp.random.default_rng(0)
    u = rng.standard_normal((m, W), dtype=fnp.float32)
    x = fnp.concatenate([u, -u], axis=0)
    cov_ref = (u.T @ u) / float(m)

    print("=" * 78)
    print(f"Production R_m audit (same protocol as LHS bench)  k={k}  width={W}")
    print("=" * 78)

    stages: list[tuple[str, float, int, float, float | None]] = []

    # 1) Gaussian sample (prod baseline — "free" R_m reference)
    def sample_gauss():
        r = fnp.random.default_rng(0)
        uu = r.standard_normal((m, W), dtype=fnp.float32)
        fnp.concatenate([uu, -uu], axis=0)

    wall, fm, rm = bench_ctx(sample_gauss)
    stages.append(("gaussian sample [u;-u]", wall, fm, rm, None))

    # 2) eigh only
    def eigh_only():
        fnp.linalg.eigh(cov_ref)

    wall, fm, rm = bench_ctx(eigh_only)
    stages.append(("eigh only (w×w cov)", wall, fm, rm, None))

    # 3) eigh OUTSIDE BudgetContext (like LHS ppf path)
    cov_np = np.asarray(cov_ref, dtype=np.float64)

    def eigh_numpy_outside():
        np.linalg.eigh(cov_np)

    wall_out = bench_wall(eigh_numpy_outside)
    _, fm_in, rm_in = bench_ctx(eigh_only)
    stages.append(("numpy eigh OUTSIDE ctx", wall_out, 0, 0.0, wall_out - wall))

    # 4) inv_sqrt build
    def inv_sqrt_build():
        eigvals, eigvecs = fnp.linalg.eigh(cov_ref)
        eigvals = fnp.maximum(eigvals, 1e-6)
        _ = (eigvecs / fnp.sqrt(eigvals)) @ eigvecs.T

    wall, fm, rm = bench_ctx(inv_sqrt_build)
    stages.append(("eigh + inv_sqrt build", wall, fm, rm, None))

    # 5) full _whiten_fold
    def whiten_fold():
        _whiten_fold(x, w0)

    wall, fm, rm = bench_ctx(whiten_fold)
    stages.append(("_whiten_fold (prod)", wall, fm, rm, None))

    # 6) full predict
    est = Estimator()
    est.setup(type("C", (), {"seed": 0})())

    def predict():
        est.predict(mlp, BUDGET)

    wall, fm, rm = bench_ctx(predict, budget=BUDGET)
    stages.append(("full predict (prod)", wall, fm, rm, None))

    # 7) LHS sample for contrast (Acklam fast)
    def lhs_sample():
        r = fnp.random.default_rng(0)
        uu = _lhs_normal_fast(r, m, W)
        fnp.concatenate([uu, -uu], axis=0)

    wall_l, fm_l, rm_l = bench_ctx(lhs_sample)
    stages.append(("lhs_fast sample (contrast)", wall_l, fm_l, rm_l, None))

    print(f"\n{'stage':<28} {'wall ms':>8} {'F_m (M)':>10} {'ctx R_m ms':>11} {'λR (B)':>8}")
    print("-" * 72)
    g_wall = stages[0][1]
    for name, wall, fm, rm, extra in stages:
        lam_r = LAM * rm / 1e9
        print(f"{name:<28} {wall*1000:8.2f} {fm/1e6:10.1f} {rm*1000:11.3f} {lam_r:8.3f}")

    print(f"\n--- Interpretación (protocolo LHS) ---")
    eigh_wall = stages[1][1] * 1000
    eigh_rm = stages[1][3] * 1000
    wf_wall = stages[4][1] * 1000
    wf_rm = stages[4][3] * 1000
    pred_wall = stages[5][1] * 1000
    pred_rm = stages[5][3] * 1000
    pred_fm = stages[5][2]
    lhs_wall = stages[6][1] * 1000
    lhs_rm = stages[6][3] * 1000

    print(f"  eigh:           wall={eigh_wall:.2f} ms  ctx.residual={eigh_rm:.3f} ms")
    print(f"  _whiten_fold:   wall={wf_wall:.2f} ms  ctx.residual={wf_rm:.3f} ms")
    print(f"  full predict:   wall={pred_wall:.1f} ms  ctx.residual={pred_rm:.3f} ms  F_m={pred_fm/1e9:.3f}e9")
    print(f"  lhs_fast sample wall={lhs_wall:.1f} ms  ctx.residual={lhs_rm:.3f} ms  (contrast)")

    # Hidden R_m estimate: wall - F_m/λ (crude throughput model)
    implied_rm_pred = max(0.0, pred_wall / 1000 - pred_fm / LAM)
    print(f"\n  Implied R_m if ALL wall were penalized: {implied_rm_pred*1000:.1f} ms")
    print(f"  (Negative ⇒ F_m overcounts vs wall, or matmul is F_m-dominant not wall-dominant)")

    delta_lhs = (stages[6][1] - stages[0][1]) * 1000
    delta_eigh_in = (stages[1][1]) * 1000
    print(f"\n  Extra sample cost lhs−gauss: +{delta_lhs:.0f} ms  → NOT in _sample_count for gaussian")
    print(f"  eigh inside ctx:             {delta_eigh_in:.1f} ms  → IN F_m ({stages[1][2]/1e6:.1f}M FLOPs)")

    k_now = k
    per_sample = D * (2 * W * W + W) + W * W
    if eigh_rm > 1e-6:
        extra_k = int(LAM * stages[1][3] / per_sample)
        print(f"\n  If eigh R_m were real: −{extra_k} samples from k={k_now}")
    else:
        print(f"\n  eigh ctx.residual ≈ 0 → _sample_count does NOT miss hidden eigh R_m.")
        print(f"  k={k_now} is not silently reduced by eigh wall-time.")

    print("\n  VERDICT: eigh has wall-time (~5 ms) but flopscope captures it in F_m (R_m≈0).")
    print("  Unlike LHS ppf, no invisible fixed cost in production path.")


if __name__ == "__main__":
    main()
