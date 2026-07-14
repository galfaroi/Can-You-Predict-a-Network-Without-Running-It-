#!/usr/bin/env python3
"""Adaptive MC budget by empirical difficulty rank (easy / mid / hard).

Not a fine predictor — a cheap 3-bucket ranker + frac policy:

  pilot (k_pilot) → score (default: pilot_y_norm)
  score ≤ p33 → easy  → frac_easy  (more util savings, fewer samples)
  p33 < score ≤ p67 → mid → frac_mid (= prod 0.155)
  score > p67 → hard → frac_hard  (more samples)

Pilot FLOPs are charged against the same budget (honest util).

Arms:
  prod_fixed           — frac=0.155 always
  oracle_tv_tercile    — rank by truth_var (ceiling; no pilot tax)
  honest_ynorm_tercile — rank by pilot_y_norm + pilot tax
  honest_h30_tercile   — rank by pilot_h30_norm + pilot tax
  honest_ent_tercile   — rank by early entropy_rank@L8 (raw Gaussian probe)

Promotion: mean adj ≤ 0.97× prod @ 20×20.

Run:
  .venv/bin/python scripts/gate_adaptive_k_rank.py --quick
  .venv/bin/python scripts/gate_adaptive_k_rank.py --seeds 20 --batches 20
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
    _ARRAY_BYTES_LIMIT,
    _MAX_SAMPLES,
    _MIN_SAMPLES,
    _WHITEN_FIXED_FLOPS,
    _cov_einsum_flops,
    _radial_is_weights,
    _sample_radial_antithetic,
    _weighted_mean_antithetic,
    _whiten_fold,
)
from gate_l0_phase2 import forward_y_and_penultimate  # noqa: E402
from gate_radial_strata import adj_proxy, truth_final  # noqa: E402
from local_engine import build_mlp  # noqa: E402
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC  # noqa: E402
from study_difficulty_prediction import (  # noqa: E402
    activation_stats,
    forward_to_layers,
)

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
FRAC_PROD = 0.155
FRAC_EASY = 0.100
FRAC_MID = 0.155
FRAC_HARD = 0.200
# Adj-aware: never raise util on hard — only save FLOPs on easy
FRAC_HARD_ADJ = 0.155
PILOT_K = 256
PROBE_K = 256  # raw Gaussian for entropy rank
PASS_RATIO = 0.97
WIN_BAND = 0.03
RM_S = 0.0
CAL_OFFSET = 200  # calibrate thresholds on seeds CAL_OFFSET..CAL_OFFSET+n_cal-1
POLICY = "mse"  # mse: hard→0.20; adj: hard→0.155 (only downshift easy)


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def even_k(k: int) -> int:
    k = int(max(_MIN_SAMPLES, min(_MAX_SAMPLES, k)))
    return k - (k & 1)


def sample_count(frac: float, budget: int = BUDGET, *, reserved: int = 0) -> int:
    flop_budget = int(frac * budget) - reserved
    if flop_budget <= _WHITEN_FIXED_FLOPS:
        return _MIN_SAMPLES
    k = (flop_budget - _WHITEN_FIXED_FLOPS) // max(per_sample_flops(), 1)
    for _ in range(6):
        cov = _cov_einsum_flops(k, WIDTH)
        k_new = (flop_budget - _WHITEN_FIXED_FLOPS - cov) // max(per_sample_flops(), 1)
        k_new = even_k(k_new)
        if k_new == k:
            break
        k = k_new
    max_k_by_bytes = _ARRAY_BYTES_LIMIT // max(WIDTH * 8, 1)
    return even_k(min(k, max_k_by_bytes))


def flops_for_k(k: int) -> int:
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def to_fnp_weights(weights: list[np.ndarray]) -> list[fnp.ndarray]:
    return [fnp.asarray(w, dtype=fnp.float32) for w in weights]


def forward_final_y(wf: list[fnp.ndarray], x: fnp.ndarray) -> fnp.ndarray:
    h = _whiten_fold(x, wf[0])
    for w in wf[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
    return fnp.maximum(h @ wf[-1], 0.0)


def run_prod_at_k(wf: list[fnp.ndarray], k: int, seed: int) -> np.ndarray:
    rng = fnp.random.default_rng(seed)
    x = _sample_radial_antithetic(rng, k, WIDTH)
    y = forward_final_y(wf, x)
    w = _radial_is_weights(x[: k // 2])
    return np.asarray(_weighted_mean_antithetic(y, w), dtype=np.float64)


def pilot_scores(wf: list[fnp.ndarray], seed: int) -> dict[str, float]:
    k_p = even_k(PILOT_K)
    rng = fnp.random.default_rng(seed + 777)
    x = _sample_radial_antithetic(rng, k_p, WIDTH)
    y, h = forward_y_and_penultimate(wf, x)
    y_np = np.asarray(y, dtype=np.float64)
    h_np = np.asarray(h, dtype=np.float64)
    return {
        "y_norm": float(np.mean(np.linalg.norm(y_np, axis=1))),
        "h30_norm": float(np.mean(np.linalg.norm(h_np, axis=1))),
        "y_var": float(np.var(y_np)),
        "flops": flops_for_k(k_p),
    }


def entropy_l8_score(weights: list[np.ndarray], seed: int) -> tuple[float, int]:
    """Cheap raw-Gaussian probe → entropy_rank @ L8. Returns (score, flops)."""
    n = PROBE_K // 2
    rng = np.random.default_rng(seed + 999)
    u = rng.standard_normal((n, WIDTH)).astype(np.float64)
    x = np.vstack([u, -u])
    acts = forward_to_layers(weights, x, (8,))
    st = activation_stats(acts[8])
    # FLOPs: 9 layers of matmul (0..8) × k_probe
    flops = PROBE_K * 9 * (2 * WIDTH * WIDTH + WIDTH)
    return float(st["entropy_rank"]), flops


def tercile_bucket(score: float, p33: float, p67: float) -> str:
    if score <= p33:
        return "easy"
    if score <= p67:
        return "mid"
    return "hard"


def frac_for_bucket(bucket: str, *, policy: str = "mse") -> float:
    if policy == "adj":
        return {"easy": FRAC_EASY, "mid": FRAC_MID, "hard": FRAC_HARD_ADJ}[bucket]
    return {"easy": FRAC_EASY, "mid": FRAC_MID, "hard": FRAC_HARD}[bucket]


@dataclass
class ArmSpec:
    name: str
    mode: str  # prod | oracle_tv | y_norm | h30_norm | ent_l8
    policy: str = "mse"  # mse | adj


def build_arms() -> list[ArmSpec]:
    return [
        ArmSpec("prod_fixed", "prod"),
        ArmSpec("oracle_tv_mse", "oracle_tv", "mse"),
        ArmSpec("oracle_tv_adj", "oracle_tv", "adj"),
        ArmSpec("honest_ynorm_mse", "y_norm", "mse"),
        ArmSpec("honest_ynorm_adj", "y_norm", "adj"),
        ArmSpec("honest_h30_adj", "h30_norm", "adj"),
        ArmSpec("honest_ent_adj", "ent_l8", "adj"),
    ]


def calibrate_thresholds(
    cal_seeds: list[int],
    mode: str,
    wf_cache: dict[int, list[fnp.ndarray]],
    w_cache: dict[int, list[np.ndarray]],
    truths: dict[int, np.ndarray],
) -> tuple[float, float]:
    """Tercile cuts from one dedicated probe per MLP (seed+4242), not eval batches."""
    scores: list[float] = []
    for s in cal_seeds:
        if mode == "oracle_tv":
            scores.append(float(np.var(truths[s])))
        elif mode == "y_norm":
            scores.append(pilot_scores(wf_cache[s], s + 4242)["y_norm"])
        elif mode == "h30_norm":
            scores.append(pilot_scores(wf_cache[s], s + 4242)["h30_norm"])
        elif mode == "ent_l8":
            scores.append(entropy_l8_score(w_cache[s], s + 4242)[0])
        else:
            raise ValueError(mode)
    p33, p67 = np.percentile(scores, [33.33, 66.67])
    return float(p33), float(p67)


def run_arm(
    arm: ArmSpec,
    wf: list[fnp.ndarray],
    weights: list[np.ndarray],
    seed: int,
    *,
    truth: np.ndarray,
    thresholds: dict[str, tuple[float, float]],
) -> tuple[np.ndarray, int, str, float]:
    """Return (pred, flops_used, bucket, frac)."""
    if arm.mode == "prod":
        k = sample_count(FRAC_PROD)
        return run_prod_at_k(wf, k, seed), flops_for_k(k), "mid", FRAC_PROD

    if arm.mode == "oracle_tv":
        score = float(np.var(truth))
        p33, p67 = thresholds["oracle_tv"]
        bucket = tercile_bucket(score, p33, p67)
        frac = frac_for_bucket(bucket, policy=arm.policy)
        k = sample_count(frac)
        return run_prod_at_k(wf, k, seed), flops_for_k(k), bucket, frac

    if arm.mode in ("y_norm", "h30_norm"):
        ps = pilot_scores(wf, seed)
        score = ps["y_norm"] if arm.mode == "y_norm" else ps["h30_norm"]
        p33, p67 = thresholds[arm.mode]
        bucket = tercile_bucket(score, p33, p67)
        frac = frac_for_bucket(bucket, policy=arm.policy)
        reserved = int(ps["flops"])
        k = sample_count(frac, reserved=reserved)
        pred = run_prod_at_k(wf, k, seed + 1)
        total_flops = reserved + flops_for_k(k)
        return pred, total_flops, bucket, frac

    if arm.mode == "ent_l8":
        score, probe_flops = entropy_l8_score(weights, seed)
        p33, p67 = thresholds["ent_l8"]
        # study: higher e8 → lower MSE (easier); invert for hard=high-score bucketing
        score_inv = -score
        p33i, p67i = -p67, -p33
        bucket = tercile_bucket(score_inv, p33i, p67i)
        frac = frac_for_bucket(bucket, policy=arm.policy)
        k = sample_count(frac, reserved=probe_flops)
        pred = run_prod_at_k(wf, k, seed + 1)
        return pred, probe_flops + flops_for_k(k), bucket, frac

    raise ValueError(arm.mode)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--n-cal", type=int, default=30, help="calibration seeds for tercile cuts")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    n_eval = 5 if args.quick else args.seeds
    batches = 3 if args.quick else args.batches
    eval_seeds = list(range(n_eval))
    # Calibrate on the same MLP population as eval (dedicated pilot RNG), so
    # tercile cuts match the distribution we rank — no cross-seed shift.
    cal_seeds = list(eval_seeds)
    arms = build_arms()

    print("=" * 92)
    print("Adaptive K by empirical rank (easy / mid / hard)")
    print("=" * 92)
    print(
        f"frac mse-policy: easy={FRAC_EASY} mid={FRAC_MID} hard={FRAC_HARD}  |  "
        f"adj-policy: easy={FRAC_EASY} mid/hard={FRAC_HARD_ADJ}"
    )
    print(f"pilot_k={PILOT_K}  probe_k={PROBE_K}")
    print(f"eval seeds={eval_seeds[0]}..{eval_seeds[-1]}  cal={cal_seeds[0]}..{cal_seeds[-1]}  batches={batches}")
    print(
        f"k@frac: easy={sample_count(FRAC_EASY)}  mid={sample_count(FRAC_MID)}  "
        f"hard_mse={sample_count(FRAC_HARD)}  hard_adj={sample_count(FRAC_HARD_ADJ)}\n"
    )

    all_seeds = sorted(set(eval_seeds) | set(cal_seeds))
    truths: dict[int, np.ndarray] = {}
    wf_cache: dict[int, list[fnp.ndarray]] = {}
    w_cache: dict[int, list[np.ndarray]] = {}
    for s in all_seeds:
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        w_cache[s] = w
        truths[s] = truth_final(w, s)
        wf_cache[s] = to_fnp_weights(w)

    thresholds: dict[str, tuple[float, float]] = {}
    for mode in ("oracle_tv", "y_norm", "h30_norm", "ent_l8"):
        thresholds[mode] = calibrate_thresholds(cal_seeds, mode, wf_cache, w_cache, truths)
        p33, p67 = thresholds[mode]
        print(f"  cal {mode:>10}: p33={p33:.4g}  p67={p67:.4g}")
    print()

    mses: dict[str, list[float]] = {a.name: [] for a in arms}
    adjs: dict[str, list[float]] = {a.name: [] for a in arms}
    buckets: dict[str, list[str]] = {a.name: [] for a in arms}
    fracs: dict[str, list[float]] = {a.name: [] for a in arms}

    t0 = time.perf_counter()
    for s in eval_seeds:
        wf = wf_cache[s]
        w = w_cache[s]
        tr = truths[s]
        for b in range(batches):
            batch_seed = s * 10_000 + b * 17
            for arm in arms:
                pred, flops, bucket, frac = run_arm(
                    arm, wf, w, batch_seed, truth=tr, thresholds=thresholds
                )
                mse = float(np.mean((pred - tr) ** 2))
                mses[arm.name].append(mse)
                adjs[arm.name].append(adj_proxy(mse, flops, RM_S))
                buckets[arm.name].append(bucket)
                fracs[arm.name].append(frac)

    prod_mse = float(np.mean(mses["prod_fixed"]))
    prod_adj = float(np.mean(adjs["prod_fixed"]))

    print(f"{'arm':>26} {'MSE':>11} {'MSE/p':>8} {'adj':>11} {'adj/p':>8} {'wins':>7}  bucket%")
    print("-" * 100)
    promote: list[str] = []
    for arm in arms:
        mse = float(np.mean(mses[arm.name]))
        adj = float(np.mean(adjs[arm.name]))
        mse_r = mse / prod_mse
        adj_r = adj / prod_adj
        wins = 0
        if arm.name != "prod_fixed":
            for si in range(n_eval):
                ps = float(np.mean(mses["prod_fixed"][si * batches : (si + 1) * batches]))
                as_ = float(np.mean(adjs[arm.name][si * batches : (si + 1) * batches]))
                pp = float(np.mean(adjs["prod_fixed"][si * batches : (si + 1) * batches]))
                if as_ < pp * (1.0 - WIN_BAND):
                    wins += 1
        bc = buckets[arm.name]
        n = max(len(bc), 1)
        easy_pct = 100.0 * bc.count("easy") / n
        hard_pct = 100.0 * bc.count("hard") / n
        mid_pct = 100.0 * bc.count("mid") / n
        tag = " *" if arm.name != "prod_fixed" and adj_r <= PASS_RATIO else ""
        print(
            f"{arm.name:>26} {mse:>11.3e} {mse_r:>7.3f}x {adj:>11.3e} {adj_r:>7.3f}x "
            f"{wins:>3}/{n_eval}  e{easy_pct:.0f}/m{mid_pct:.0f}/h{hard_pct:.0f}{tag}"
        )
        if arm.name != "prod_fixed" and adj_r <= PASS_RATIO:
            promote.append(arm.name)

    # Per-bucket MSE under prod (diagnostic)
    print("\n--- Prod MSE by oracle truth_var tercile (eval seeds) ---")
    p33, p67 = thresholds["oracle_tv"]
    for label, lo, hi in (("easy", -np.inf, p33), ("mid", p33, p67), ("hard", p67, np.inf)):
        idx = [i for i, s in enumerate(eval_seeds) if lo < float(np.var(truths[s])) <= hi or (lo == -np.inf and float(np.var(truths[s])) <= hi)]
        # fix easy: score <= p33
        if label == "easy":
            idx = [i for i, s in enumerate(eval_seeds) if float(np.var(truths[s])) <= p33]
        elif label == "mid":
            idx = [i for i, s in enumerate(eval_seeds) if p33 < float(np.var(truths[s])) <= p67]
        else:
            idx = [i for i, s in enumerate(eval_seeds) if float(np.var(truths[s])) > p67]
        if not idx:
            print(f"  {label}: (empty)")
            continue
        vals = []
        for i in idx:
            vals.extend(mses["prod_fixed"][i * batches : (i + 1) * batches])
        print(f"  {label}: n_mlp={len(idx)}  mean MSE={np.mean(vals):.3e}")

    print(f"\nElapsed {time.perf_counter() - t0:.1f}s")
    print("\n" + "=" * 92)
    print("VERDICT")
    print("=" * 92)
    oracle_mse = float(np.mean(adjs["oracle_tv_mse"])) / prod_adj
    oracle_adj = float(np.mean(adjs["oracle_tv_adj"])) / prod_adj
    best_honest = min(
        (
            (a.name, float(np.mean(adjs[a.name])) / prod_adj)
            for a in arms
            if a.name.startswith("honest")
        ),
        key=lambda t: t[1],
    )
    print(f"  Oracle mse-policy (hard→0.20): adj {oracle_mse:.3f}× prod")
    print(f"  Oracle adj-policy (only downshift easy): adj {oracle_adj:.3f}× prod")
    print(f"  Best honest: {best_honest[0]} @ adj {best_honest[1]:.3f}× prod")
    if promote:
        for name in promote:
            print(f"  {name}: PASS ≤{PASS_RATIO}× — candidate for grader A/B")
    else:
        print(f"  No arm clears ≤{PASS_RATIO}× adj — adaptive-K rank CLOSED at these fracs")
        if min(oracle_mse, oracle_adj) > 0.97:
            print("  Note: even oracle fails → ranking+frac trade insufficient for adj")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
