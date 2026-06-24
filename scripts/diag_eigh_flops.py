"""Verify flopscope eigh FLOP coefficient vs width; production R_m check.

Run: python scripts/diag_eigh_flops.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import flopscope as flops
import flopscope.numpy as fnp

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from estimator import Estimator, _BUDGET_FRACTION, _sample_count, _whiten_fold  # noqa: E402
from qmc_helpers import _EIGH_FLOP_COEF, _eigh_flops  # noqa: E402
from local_engine import build_mlp  # noqa: E402

BUDGET = int(2.72e11)
LAM = 1e11
WIDTHS = [64, 128, 256, 384, 512]


def measure_eigh_flops(width: int) -> int:
    rng = fnp.random.default_rng(0)
    u = rng.standard_normal((max(512, width), width), dtype=fnp.float32)
    cov = (u.T @ u) / float(u.shape[0])
    with flops.BudgetContext(flop_budget=10**15, quiet=True) as ctx:
        fnp.linalg.eigh(cov)
        return ctx.flops_used


def main() -> None:
    print("=" * 72)
    print("eigh FLOP audit (flopscope vs _eigh_flops)")
    print("=" * 72)
    print(f"{'width':>6} {'flopscope':>14} {'9·w³':>14} {'1.51·w³':>14} {'_eigh_flops':>14}")
    for w in WIDTHS:
        fm = measure_eigh_flops(w)
        old = int(1.51 * w**3)
        est = _eigh_flops(w)
        print(f"{w:6d} {fm:14,} {int(_EIGH_FLOP_COEF * w**3):14,} {old:14,} {est:14,}")

    print(f"\nCoef flopscope / w³ = {_EIGH_FLOP_COEF} (constant across widths above)")
    print("Old else-branch 1.51·w³ understates eigh by ~6× vs flopscope.")

    w_comp = 256
    flop_budget = int(_BUDGET_FRACTION * BUDGET)
    ps = 32 * (2 * w_comp * w_comp + w_comp) + w_comp * w_comp
    k_before = (flop_budget - (151_000_000 + 2 * (2 * w_comp**3))) // ps
    k_before -= k_before & 1
    k_after = _sample_count(BUDGET, w_comp, 32)
    print(f"\n@ width=256: k {k_before} → {k_after} (Δ={k_after - k_before})")
    print(f"  eigh: 151_000_000 → {_eigh_flops(w_comp):,} (flopscope exact)")

    print("\n" + "=" * 72)
    print("Grader width: phase-1 eval is fixed 256×32 (docs/use-evaluation-datasets.md)")
    print("else-branch bug was INOCUOUS for submit; fixed for correctness if width varies.")

    print("\n" + "=" * 72)
    print("Production R_m @ width=256")
    print("=" * 72)
    w = 256
    mlp = build_mlp(w, 32, 0)
    est = Estimator()
    est.setup(type("C", (), {"seed": 0})())
    est.predict(mlp, BUDGET)
    with flops.BudgetContext(flop_budget=BUDGET, quiet=True) as ctx:
        t0 = time.perf_counter()
        est.predict(mlp, BUDGET)
        wall = time.perf_counter() - t0
        fm = ctx.flops_used
        rm = ctx.residual_wall_time_s or 0.0
    k = _sample_count(BUDGET, w, 32)
    rng = fnp.random.default_rng(0)
    x = fnp.concatenate(
        [fnp.random.default_rng(0).standard_normal((k // 2, w), dtype=fnp.float32)] * 2
    )
    x = fnp.concatenate(
        [
            fnp.random.default_rng(0).standard_normal((k // 2, w), dtype=fnp.float32),
            -fnp.random.default_rng(0).standard_normal((k // 2, w), dtype=fnp.float32),
        ],
        axis=0,
    )
    with flops.BudgetContext(flop_budget=10**15, quiet=True) as ctx2:
        _whiten_fold(x, mlp.weights[0])
        wf_flops = ctx2.flops_used
        wf_rm = ctx2.residual_wall_time_s or 0.0
    print(f"  k={k}  predict wall={wall*1000:.1f} ms  ctx.residual={rm*1000:.2f} ms")
    print(f"  F_m={fm/1e9:.3f}e9  util_F={fm/BUDGET:.4f}  λ·R_m={LAM*rm/1e9:.3f}e9")
    print(f"  _whiten_fold F_m={wf_flops/1e6:.1f}M  ctx.residual={wf_rm*1000:.2f} ms")
    print("  → eigh/LAPACK wall-time is INSIDE flopscope F_m; no hidden R_m like LHS ppf.")


if __name__ == "__main__":
    main()
