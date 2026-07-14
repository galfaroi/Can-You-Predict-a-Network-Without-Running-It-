#!/usr/bin/env python3
"""Partial correlation: y_var @ prefix vs final MSE | truth_var.

Closes the feedback-telemetry thread: if y_var early signal vanishes after
controlling truth_var, it is not a new control lever.

Run:
  .venv/bin/python scripts/diag_feedback_partial.py --quick
  .venv/bin/python scripts/diag_feedback_partial.py --seeds 80 --at-n 1000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from diag_feedback_telemetry import (  # noqa: E402
    BUDGET,
    RunRecord,
    adj_from_mse,
    flops_for_k,
    run_streaming_telemetry,
)
from estimator import _sample_count  # noqa: E402
from gate_radial_strata import truth_final  # noqa: E402
from local_engine import build_mlp  # noqa: E402


def partial_pearson(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    x, y, z = map(lambda a: np.asarray(a, dtype=np.float64), (x, y, z))
    r_xy = pearsonr(x, y)[0]
    r_xz = pearsonr(x, z)[0]
    r_yz = pearsonr(y, z)[0]
    denom = np.sqrt(max(1e-30, (1 - r_xz * r_xz) * (1 - r_yz * r_yz)))
    return float((r_xy - r_xz * r_yz) / denom)


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    from scipy.stats import rankdata

    rx = rankdata(x)
    ry = rankdata(y)
    rz = rankdata(z)
    return partial_pearson(rx, ry, rz)


def obs_at_n(rec: RunRecord, n_target: int, field: str) -> float:
    best = min(rec.checkpoints, key=lambda c: abs(c.n - n_target))
    return float(getattr(best, field))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=80)
    p.add_argument("--at-n", type=int, default=1000)
    p.add_argument("--chunk", type=int, default=500)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    if args.quick:
        args.seeds = 30

    k = _sample_count(BUDGET, WIDTH := 256, DEPTH := 32)
    flops = flops_for_k(k)

    records: list[RunRecord] = []
    truth_vars: list[float] = []
    for s in range(args.seeds):
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truth = truth_final(w, s)
        truth_vars.append(float(np.var(truth)))
        records.append(run_streaming_telemetry(w, truth, k, s * 10_000 + 17, args.chunk))

    y_var = np.array([obs_at_n(r, args.at_n, "y_var") for r in records])
    sigma_cond = np.array([obs_at_n(r, args.at_n, "sigma_cond") for r in records])
    mse = np.array([r.final_mse for r in records])
    adj = np.array([r.final_adj for r in records])
    tv = np.array(truth_vars)

    def report(label: str, x: np.ndarray, y: np.ndarray, z: np.ndarray | None = None) -> None:
        pr = float(pearsonr(x, y)[0])
        sr = float(spearmanr(x, y)[0])
        print(f"{label}")
        print(f"  raw:      ρ={pr:+.3f}  ρ_sp={sr:+.3f}  R²={pr*pr:.3f}")
        if z is not None:
            ppr = partial_pearson(x, y, z)
            psr = partial_spearman(x, y, z)
            print(f"  |truth_var: ρ_part={ppr:+.3f}  ρ_sp_part={psr:+.3f}  R²_part={ppr*ppr:.3f}")

    print("=" * 60)
    print(f"Partial correlation @ n≈{args.at_n}  ({args.seeds} seeds  k={k})")
    print("=" * 60)

    report("y_var → final_mse", y_var, mse, tv)
    report("y_var → final_adj", y_var, adj, tv)
    report("sigma_cond → final_mse", sigma_cond, mse, tv)
    print()
    report("truth_var → final_mse (reference)", tv, mse)
    print()

    y_part = partial_pearson(y_var, mse, tv)
    if abs(y_part) < 0.15:
        print("VERDICT: y_var adds ~nothing beyond truth_var — not a new feedback lever.")
    elif abs(y_part) < 0.30:
        print("VERDICT: weak residual signal in y_var | truth_var — unlikely to beat prod.")
    else:
        print("VERDICT: residual partial signal worth a small gate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
