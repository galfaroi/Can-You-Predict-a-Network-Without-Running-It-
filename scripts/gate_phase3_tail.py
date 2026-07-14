"""Phase 3 — tail compression: oracle ceilings + honest deployable rules.

Focus: leader gap is IQR/tail MLPs (truth_var correlates with adj). Tests rules that
do not use pre-ReLU linear combos and do not change L0 geometry (Phase 2 closed).

Arms @ fixed k_total (~9942):

  prod                    — single-batch radial IS prod
  oracle_kshift_tv55      — oracle: truth_var>0.55 → k_pilot=2%, else 10% pilot tax
  honest_kshift_yvar      — pilot 10%; if batch y_var > p70 cal → k_pilot=2% on main
  subbag5                 — average 5 random half-pair subbag IS means (same batch)
  winsor99                — downweight top 1% pair leverage in IS mean
  hybrid05_if_yvar        — 5% iid mix when batch y_var > 0.70

Oracle must beat prod ≤0.95× mean MSE before honest promotion.

Run:
  .venv/bin/python scripts/gate_phase3_tail.py --quick
  .venv/bin/python scripts/gate_phase3_tail.py --seeds 20 --batches 20
  .venv/bin/python scripts/diag_public_tail.py --seeds 50 --frac 0.155
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import flopscope.numpy as fnp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from estimator import (  # noqa: E402
    _WHITEN_FIXED_FLOPS,
    _chi2_ppf,
    _cov_einsum_flops,
    _radial_is_weights,
    _sample_count,
    _sample_radial_antithetic,
    _weighted_mean_antithetic,
    _whiten_fold,
)
from gate_radial_strata import adj_proxy, truth_final  # noqa: E402
from local_engine import build_mlp  # noqa: E402
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
N_TRUTH = 100_000
CHUNK = 20_000
PASS_RATIO = 0.95
WIN_BAND = 0.03
RM_S = 0.0
YVAR_THRESH = 0.70
YVAR_CAL_FRAC = 0.70


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def even_k(k: int) -> int:
    k = int(max(32, min(1_000_000, k)))
    return k - (k & 1)


def flops_for_k(k: int) -> int:
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def to_fnp_weights(weights: list[np.ndarray]) -> list[fnp.ndarray]:
    return [fnp.asarray(w, dtype=fnp.float32) for w in weights]


def forward_final_y(wf: list[fnp.ndarray], x: fnp.ndarray) -> fnp.ndarray:
    h = _whiten_fold(x, wf[0])
    for w in wf[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
    return fnp.maximum(h @ wf[-1], 0.0)


def batch_y_var(y: np.ndarray) -> float:
    return float(np.var(y))


def pair_scalar(y: np.ndarray) -> np.ndarray:
    n = y.shape[0] // 2
    return np.mean(y[:n] + y[n:], axis=1)


def run_prod(wf: list[fnp.ndarray], k: int, seed: int) -> tuple[np.ndarray, float]:
    rng = fnp.random.default_rng(seed)
    x = _sample_radial_antithetic(rng, k, WIDTH)
    y = forward_final_y(wf, x)
    w = _radial_is_weights(x[: k // 2])
    pred = np.asarray(_weighted_mean_antithetic(y, w), dtype=np.float64)
    return pred, batch_y_var(np.asarray(y))


def run_split_main(
    wf: list[fnp.ndarray],
    k_total: int,
    seed: int,
    pilot_frac: float,
) -> np.ndarray:
    """Pilot tax: discard pilot whitening pass; main radial IS on remaining k."""
    k_pilot = even_k(max(int(round(pilot_frac * k_total)), 32))
    k_pilot = min(k_pilot, k_total - 64)
    k_main = even_k(k_total - k_pilot)
    rng = fnp.random.default_rng(seed)
    _ = _sample_radial_antithetic(rng, k_pilot, WIDTH)
    x = _sample_radial_antithetic(rng, k_main, WIDTH)
    y = forward_final_y(wf, x)
    w = _radial_is_weights(x[: k_main // 2])
    return np.asarray(_weighted_mean_antithetic(y, w), dtype=np.float64)


def run_subbag5(wf: list[fnp.ndarray], k: int, seed: int) -> np.ndarray:
    rng = fnp.random.default_rng(seed)
    x = _sample_radial_antithetic(rng, k, WIDTH)
    y = forward_final_y(wf, x)
    w_half = np.asarray(_radial_is_weights(x[: k // 2]), dtype=np.float64)
    y_np = np.asarray(y, dtype=np.float64)
    n_pairs = k // 2
    preds = []
    for b in range(5):
        rng_b = np.random.default_rng(seed + 1000 + b)
        idx = rng_b.choice(n_pairs, size=n_pairs // 2, replace=False)
        idx_full = np.concatenate([idx, idx + n_pairs])
        wt = np.concatenate([w_half[idx], w_half[idx]])
        preds.append((y_np[idx_full] * wt[:, None]).sum(0) / wt.sum())
    return np.mean(preds, axis=0)


def run_winsor99(wf: list[fnp.ndarray], k: int, seed: int) -> np.ndarray:
    rng = fnp.random.default_rng(seed)
    x = _sample_radial_antithetic(rng, k, WIDTH)
    y = forward_final_y(wf, x)
    w_half = np.asarray(_radial_is_weights(x[: k // 2]), dtype=np.float64)
    y_np = np.asarray(y, dtype=np.float64)
    n_pairs = k // 2
    scal = pair_scalar(y_np)
    lev = scal * w_half
    cut = np.quantile(np.abs(lev), 0.99)
    scale = np.where(np.abs(lev) > cut, cut / (np.abs(lev) + 1e-12), 1.0)
    w_adj = w_half * scale
    w_full = np.concatenate([w_adj, w_adj])
    return (y_np * w_full[:, None]).sum(0) / w_full.sum()


def run_hybrid05_yvar(wf: list[fnp.ndarray], k: int, seed: int, yvar_thr: float) -> np.ndarray:
    rng = fnp.random.default_rng(seed)
    k_iid = even_k(max(int(0.05 * k), 32))
    k_rad = even_k(k - k_iid)
    if k_rad < 64:
        return run_prod(wf, k, seed)[0]
    # probe radial branch
    x_rad = _sample_radial_antithetic(rng, k_rad, WIDTH)
    y_rad = forward_final_y(wf, x_rad)
    yv = batch_y_var(np.asarray(y_rad))
    if yv <= yvar_thr:
        w = _radial_is_weights(x_rad[: k_rad // 2])
        return np.asarray(_weighted_mean_antithetic(y_rad, w), dtype=np.float64)
    # 5% iid + 95% radial on full k re-split
    k_iid = even_k(max(int(0.05 * k), 32))
    k_rad = even_k(k - k_iid)
    u_iid = rng.standard_normal((k_iid // 2, WIDTH), dtype=fnp.float32)
    x_iid = fnp.concatenate([u_iid, -u_iid], axis=0)
    x_rad = _sample_radial_antithetic(rng, k_rad, WIDTH)
    y_iid = forward_final_y(wf, x_iid)
    y_rad = forward_final_y(wf, x_rad)
    w_rad = np.asarray(_radial_is_weights(x_rad[: k_rad // 2]), dtype=np.float64)
    w_full = np.concatenate([w_rad, w_rad])
    acc = y_iid.sum(0) + (y_rad * w_full[:, None]).sum(0)
    return acc / float(k)


@dataclass
class ArmSpec:
    name: str
    mode: str


def calibrate_yvar_threshold(seeds: list[int], k: int, wf_cache: dict) -> float:
    vals: list[float] = []
    for s in seeds[: min(20, len(seeds))]:
        for b in range(3):
            _, yv = run_prod(wf_cache[s], k, s * 10_000 + b * 17)
            vals.append(yv)
    return float(np.quantile(vals, YVAR_CAL_FRAC))


def run_arm(
    arm: ArmSpec,
    wf: list[fnp.ndarray],
    k: int,
    seed: int,
    *,
    truth_var: float,
    yvar_thr: float,
) -> np.ndarray:
    if arm.mode == "prod":
        return run_prod(wf, k, seed)[0]
    if arm.mode == "oracle_kshift_tv55":
        pf = 0.02 if truth_var > 0.55 else 0.10
        return run_split_main(wf, k, seed, pf)
    if arm.mode == "honest_kshift_yvar":
        k_probe = even_k(max(k // 50, 32))  # 2% probe
        rng = fnp.random.default_rng(seed)
        x_p = _sample_radial_antithetic(rng, k_probe, WIDTH)
        y_p = forward_final_y(wf, x_p)
        if batch_y_var(np.asarray(y_p)) > yvar_thr:
            return run_split_main(wf, k, seed + 1, 0.02)
        return run_prod(wf, k, seed + 2)[0]
    if arm.mode == "subbag5":
        return run_subbag5(wf, k, seed)
    if arm.mode == "winsor99":
        return run_winsor99(wf, k, seed)
    if arm.mode == "hybrid05_yvar":
        return run_hybrid05_yvar(wf, k, seed, yvar_thr)
    raise ValueError(arm.mode)


def build_arms() -> list[ArmSpec]:
    return [
        ArmSpec("prod", "prod"),
        ArmSpec("oracle_kshift_tv55", "oracle_kshift_tv55"),
        ArmSpec("honest_kshift_yvar", "honest_kshift_yvar"),
        ArmSpec("subbag5", "subbag5"),
        ArmSpec("winsor99", "winsor99"),
        ArmSpec("hybrid05_if_yvar", "hybrid05_yvar"),
    ]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--batches", type=int, default=20)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    seeds = list(range(3 if args.quick else args.seeds))
    batches = 3 if args.quick else args.batches
    k = _sample_count(BUDGET, WIDTH, DEPTH)
    flops = flops_for_k(k)
    arms = build_arms()

    print("=" * 88)
    print("Phase 3 — tail compression (oracle + honest deployable)")
    print("=" * 88)
    print(f"k={k}  util≈{flops / BUDGET:.4f}  seeds={len(seeds)}  batches={batches}")
    print(f"Pass bar: ≤{PASS_RATIO:.2f}× prod mean MSE\n")

    truths: dict[int, np.ndarray] = {}
    truth_vars: dict[int, float] = {}
    wf_cache: dict[int, list[fnp.ndarray]] = {}
    for s in seeds:
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = truth_final(w, s)
        truth_vars[s] = float(np.var(truths[s]))
        wf_cache[s] = to_fnp_weights(w)

    yvar_thr = calibrate_yvar_threshold(seeds, k, wf_cache)
    print(f"Calibrated y_var threshold (p{int(YVAR_CAL_FRAC*100)}): {yvar_thr:.4f}\n")

    mses: dict[str, list[float]] = {a.name: [] for a in arms}
    t0 = time.perf_counter()
    for s in seeds:
        wf = wf_cache[s]
        tr = truths[s]
        tv = truth_vars[s]
        for b in range(batches):
            batch_seed = s * 10_000 + b * 17
            for arm in arms:
                pred = run_arm(arm, wf, k, batch_seed, truth_var=tv, yvar_thr=yvar_thr)
                mses[arm.name].append(float(np.mean(np.asarray(pred - tr, dtype=np.float64) ** 2)))

    prod_mean = float(np.mean(mses["prod"]))
    print(f"{'arm':>24} {'MSE':>11} {'MSE/prod':>9} {'adj/prod':>9} {'wins':>8}")
    print("-" * 72)
    promote: list[str] = []
    for arm in arms:
        mse = float(np.mean(mses[arm.name]))
        ratio = mse / prod_mean if prod_mean else float("nan")
        adj_ratio = adj_proxy(mse, flops, RM_S) / adj_proxy(prod_mean, flops, RM_S)
        wins = 0
        if arm.name != "prod":
            for s in seeds:
                ps = float(np.mean(mses["prod"][s * batches : (s + 1) * batches]))
                ar = float(np.mean(mses[arm.name][s * batches : (s + 1) * batches]))
                if ar < ps * (1.0 - WIN_BAND):
                    wins += 1
        ws = f"{wins}/{len(seeds)}" if arm.name != "prod" else "—"
        print(f"{arm.name:>24} {mse:>11.3e} {ratio:>8.3f}x {adj_ratio:>8.3f}x {ws:>8}")
        if arm.name != "prod" and ratio <= PASS_RATIO:
            promote.append(arm.name)

    print(f"\nElapsed {time.perf_counter() - t0:.1f}s")
    print("\n" + "=" * 88)
    print("VERDICT (oracle must clear ≤0.95× before honest grader)")
    print("=" * 88)
    oracle = next(a for a in arms if a.name.startswith("oracle"))
    or_ratio = float(np.mean(mses[oracle.name])) / prod_mean
    if or_ratio <= PASS_RATIO:
        print(f"  Oracle PASS ({or_ratio:.3f}x) — honest arms eligible for grader")
        for name in promote:
            print(f"    → {name}")
    else:
        print(f"  Oracle FAIL ({or_ratio:.3f}x) — do not promote tail rules")
        if promote:
            print(f"  (Note: {promote} beat prod locally but oracle failed ceiling)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
