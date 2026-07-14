#!/usr/bin/env python3
"""Hard-only upshift gate: adj-policy with easy downshift + hard upshift.

Submit-exact fnp path (probe seed+999, main mlp.seed). Hold-out tercile cuts on
cal seeds 200..239; eval seeds 0..19.

Policy (entropy_rank @ L8 — higher e8 = easier):
  e8 > p67  → easy → frac=0.10
  p33 < e8 ≤ p67 → mid → frac=0.155 (prod)
  e8 ≤ p33  → hard → frac_hard (upshift only on bottom tercile)

Arms:
  prod_current          — ``estimator.py`` (leaderboard 2.774: easy downshift only)
  adj_only_holdout      — same logic, hold-out p67 replay
  tercile_hard018       — easy 0.10 / mid 0.155 / hard 0.18
  tercile_hard020       — easy 0.10 / mid 0.155 / hard 0.20
  tercile_hard022       — easy 0.10 / mid 0.155 / hard 0.22
  hard_only_020         — hard→0.20 only; mid+easy at 0.155 (no easy save)

Run:
  .venv/bin/python scripts/gate_hard_only_upshift.py
  .venv/bin/python scripts/gate_hard_only_upshift.py --quick
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import flopscope.numpy as fnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from gate_radial_strata import adj_proxy, truth_final  # noqa: E402
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
FRAC_EASY = 0.100
FRAC_MID = 0.155
FRAC_HARD_018 = 0.180
FRAC_HARD_020 = 0.200
FRAC_HARD_022 = 0.220
CAL_OFFSET = 200
PASS_RATIO = 0.97
RM_S = 0.0


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


prod_mod = _load_module("prod_est", ROOT / "estimator.py")


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def flops_for_k(k: int) -> int:
    return prod_mod._WHITEN_FIXED_FLOPS + prod_mod._cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def probe_flops() -> int:
    return prod_mod._probe_flops(WIDTH)


def fnp_weights(seed: int) -> list[fnp.ndarray]:
    return list(build_mlp(WIDTH, DEPTH, seed).weights)


def probe_entropy_l8(weights: list[fnp.ndarray], seed: int) -> float:
    rng = fnp.random.default_rng(seed + 999)
    return prod_mod._probe_entropy_l8(weights, rng, WIDTH)


def calibrate_tercile_cuts(
    cal_seeds: list[int],
    wf_cache: dict[int, list[fnp.ndarray]],
) -> tuple[float, float]:
    scores = [probe_entropy_l8(wf_cache[s], s) for s in cal_seeds]
    p33, p67 = np.percentile(scores, [33.33, 66.67])
    return float(p33), float(p67)


def bucket_from_e8(e8: float, p33: float, p67: float) -> str:
    if e8 > p67:
        return "easy"
    if e8 > p33:
        return "mid"
    return "hard"


@dataclass
class PolicySpec:
    name: str
    mode: str  # easy_only | tercile | hard_only
    frac_easy: float = FRAC_EASY
    frac_mid: float = FRAC_MID
    frac_hard: float = FRAC_HARD_020
    fixed_p67: bool = False  # use prod _ENT_P67 instead of hold-out p67


def build_arms() -> list[PolicySpec]:
    return [
        PolicySpec("prod_current", "easy_only", fixed_p67=True),
        PolicySpec("adj_only_holdout", "tercile", frac_hard=FRAC_MID),
        PolicySpec("tercile_hard018", "tercile", frac_hard=FRAC_HARD_018),
        PolicySpec("tercile_hard020", "tercile", frac_hard=FRAC_HARD_020),
        PolicySpec("tercile_hard022", "tercile", frac_hard=FRAC_HARD_022),
        PolicySpec("hard_only_020", "hard_only", frac_hard=FRAC_HARD_020),
    ]


def frac_for_policy(
    e8: float, p33: float, p67: float, arm: PolicySpec, *, p67_cut: float
) -> tuple[str, float]:
    cut = prod_mod._ENT_P67 if arm.fixed_p67 else p67_cut
    if arm.mode == "easy_only":
        if e8 > cut:
            return "easy", arm.frac_easy
        return "mid", arm.frac_mid
    if arm.mode == "hard_only":
        if e8 <= p33:
            return "hard", arm.frac_hard
        return "mid", FRAC_MID
    b = bucket_from_e8(e8, p33, p67_cut)
    if b == "easy":
        return b, arm.frac_easy
    if b == "mid":
        return b, arm.frac_mid
    return b, arm.frac_hard


def predict_policy(
    mlp_seed: int,
    weights: list[fnp.ndarray],
    *,
    p33: float,
    p67: float,
    arm: PolicySpec,
) -> tuple[np.ndarray, int, str, float]:
    reserved = probe_flops()
    e8 = probe_entropy_l8(weights, mlp_seed)
    bucket, frac = frac_for_policy(e8, p33, p67, arm, p67_cut=p67)
    k = prod_mod._sample_count(BUDGET, WIDTH, DEPTH, frac=frac, reserved=reserved)
    rng = fnp.random.default_rng(mlp_seed)
    x = prod_mod._sample_radial_antithetic(rng, k, WIDTH)
    h = prod_mod._whiten_fold(x, weights[0])
    for w in weights[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
    y = fnp.maximum(h @ weights[-1], 0.0)
    final_mean = prod_mod._weighted_mean_antithetic(y, prod_mod._radial_is_weights(x[: k // 2]))
    pred = np.asarray(final_mean, dtype=np.float64)
    return pred, reserved + flops_for_k(k), bucket, frac


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--eval-seeds", type=int, default=20)
    p.add_argument("--n-cal", type=int, default=40)
    p.add_argument("--cal-offset", type=int, default=CAL_OFFSET)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    n_eval = 5 if args.quick else args.eval_seeds
    eval_seeds = list(range(n_eval))
    cal_seeds = list(range(args.cal_offset, args.cal_offset + args.n_cal))
    arms = build_arms()

    print("=" * 96)
    print("Hard-only upshift gate (submit-exact + hold-out tercile cal)")
    print("=" * 96)
    print(f"eval={eval_seeds[0]}..{eval_seeds[-1]}  cal={cal_seeds[0]}..{cal_seeds[-1]}")
    print(f"PASS adj ≤ {PASS_RATIO}× prod_current\n")

    all_seeds = sorted(set(eval_seeds) | set(cal_seeds))
    truths: dict[int, np.ndarray] = {}
    wf_cache: dict[int, list[fnp.ndarray]] = {}
    for s in all_seeds:
        wf = fnp_weights(s)
        wf_cache[s] = wf
        truths[s] = truth_final([np.asarray(w, np.float64) for w in wf], s)

    p33, p67 = calibrate_tercile_cuts(cal_seeds, wf_cache)
    print(f"  hold-out tercile cuts: p33={p33:.4g}  p67={p67:.4g}  (prod _ENT_P67={prod_mod._ENT_P67})")
    print(
        f"  k@frac: easy={prod_mod._sample_count(BUDGET, WIDTH, DEPTH, frac=FRAC_EASY, reserved=probe_flops())}  "
        f"mid={prod_mod._sample_count(BUDGET, WIDTH, DEPTH, frac=FRAC_MID, reserved=probe_flops())}  "
        f"hard020={prod_mod._sample_count(BUDGET, WIDTH, DEPTH, frac=FRAC_HARD_020, reserved=probe_flops())}\n"
    )

    mses: dict[str, list[float]] = {a.name: [] for a in arms}
    adjs: dict[str, list[float]] = {a.name: [] for a in arms}
    buckets: dict[str, list[str]] = {a.name: [] for a in arms}
    utils: dict[str, list[float]] = {a.name: [] for a in arms}

    t0 = time.perf_counter()
    for s in eval_seeds:
        wf = wf_cache[s]
        tr = truths[s]
        for arm in arms:
            pred, flops, bucket, frac = predict_policy(
                s, wf, p33=p33, p67=p67, arm=arm
            )
            mse = float(np.mean((pred - tr) ** 2))
            mses[arm.name].append(mse)
            adjs[arm.name].append(adj_proxy(mse, flops, RM_S))
            buckets[arm.name].append(bucket)
            utils[arm.name].append(flops / BUDGET)

    prod_adj = float(np.mean(adjs["prod_current"]))
    prod_mse = float(np.mean(mses["prod_current"]))

    print(f"{'arm':>22} {'MSE':>11} {'MSE/p':>8} {'adj':>11} {'adj/p':>8} {'util%':>7}  e/m/h%")
    print("-" * 96)
    promote: list[str] = []
    for arm in arms:
        mse = float(np.mean(mses[arm.name]))
        adj = float(np.mean(adjs[arm.name]))
        util = 100.0 * float(np.mean(utils[arm.name]))
        bc = buckets[arm.name]
        n = max(len(bc), 1)
        ep = 100.0 * bc.count("easy") / n
        mp = 100.0 * bc.count("mid") / n
        hp = 100.0 * bc.count("hard") / n
        adj_r = adj / prod_adj
        tag = " *" if arm.name != "prod_current" and adj_r <= PASS_RATIO else ""
        print(
            f"{arm.name:>22} {mse:>11.3e} {mse/prod_mse:>7.3f}x {adj:>11.3e} {adj_r:>7.3f}x "
            f"{util:>6.1f}  {ep:.0f}/{mp:.0f}/{hp:.0f}{tag}"
        )
        if arm.name != "prod_current" and adj_r <= PASS_RATIO:
            promote.append(arm.name)

    # MSE by bucket under prod
    print("\n--- prod_current MSE by bucket (eval) ---")
    for label in ("easy", "mid", "hard"):
        idx = [i for i, b in enumerate(buckets["prod_current"]) if b == label]
        if not idx:
            print(f"  {label}: (empty)")
            continue
        vals = [mses["prod_current"][i] for i in idx]
        print(f"  {label}: n={len(idx)}  mean MSE={np.mean(vals):.3e}")

    print(f"\nElapsed {time.perf_counter() - t0:.1f}s")
    print("\n" + "=" * 96)
    print("VERDICT")
    print("=" * 96)
    if promote:
        best = min(
            ((a, float(np.mean(adjs[a])) / prod_adj) for a in promote),
            key=lambda t: t[1],
        )
        print(f"  PASS (≤{PASS_RATIO}×): {', '.join(promote)}")
        print(f"  Best: {best[0]} @ adj {best[1]:.3f}× prod")
        print("  → candidate for submit A/B if grader confirms (8× headroom on public)")
    else:
        print(f"  No arm clears ≤{PASS_RATIO}× — keep prod (easy downshift only)")
        ups = [
            (a.name, float(np.mean(adjs[a.name])) / prod_adj)
            for a in arms
            if a.name != "prod_current"
        ]
        if ups:
            name, ratio = min(ups, key=lambda t: t[1])
            print(f"  Closest: {name} @ adj {ratio:.3f}× prod")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
