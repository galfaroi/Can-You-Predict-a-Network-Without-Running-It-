#!/usr/bin/env python3
"""Adaptive-K audit gate: submit-exact replay, hold-out calibration, conservative policy.

Fixes vs ``gate_adaptive_k_rank.py``:
  - fnp probe + main MC (same as submit)
  - probe RNG = mlp.seed + 999; main RNG = mlp.seed (not batch_seed / seed+1)
  - hold-out calibration (default seeds 200..239), eval on 0..19
  - conservative top-percent easy-only policy (default top 15%, frac_easy=0.12)

Arms:
  prod_submit_exact       — production estimator.predict (frac=0.155)
  rejected_submit         — submit_adaptive_k/estimator.py (repro grader A/B)
  holdout_tercile_adj     — recal p67 on hold-out, frac 0.10 / 0.155
  holdout_top15_frac012   — e8 > p85 → frac=0.12 (conservative default)
  holdout_top10_frac012   — e8 > p90 → frac=0.12
  holdout_top15_frac013   — e8 > p85 → frac=0.13
  holdout_ynorm_top15     — pilot y_norm rank, p85 hold-out, frac=0.12

Run:
  .venv/bin/python scripts/gate_adaptive_k_audit.py
  .venv/bin/python scripts/gate_adaptive_k_audit.py --whest-mini
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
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

from gate_l0_phase2 import forward_y_and_penultimate  # noqa: E402
from gate_radial_strata import adj_proxy, truth_final  # noqa: E402
from local_engine import build_mlp  # noqa: E402
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC  # noqa: E402
from study_difficulty_prediction import activation_stats, forward_to_layers  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
FRAC_PROD = 0.155
FRAC_EASY_SUBMIT = 0.100
FRAC_EASY_CONS = 0.120
FRAC_EASY_MILD = 0.130
PROBE_K = 256
PILOT_K = 256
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
submit_mod = _load_module("submit_adaptive_k", ROOT / "submit_adaptive_k" / "estimator.py")


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def flops_for_k(k: int) -> int:
    return prod_mod._WHITEN_FIXED_FLOPS + prod_mod._cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def probe_flops() -> int:
    return submit_mod._probe_flops(WIDTH)


def fnp_weights(seed: int) -> list[fnp.ndarray]:
    return list(build_mlp(WIDTH, DEPTH, seed).weights)


def probe_entropy_l8(weights: list[fnp.ndarray], seed: int) -> float:
    rng = fnp.random.default_rng(seed + 999)
    return submit_mod._probe_entropy_l8(weights, rng, WIDTH)


def probe_y_norm(weights: list[fnp.ndarray], seed: int) -> tuple[float, int]:
    k = PILOT_K - (PILOT_K & 1)
    rng = fnp.random.default_rng(seed + 888)
    x = prod_mod._sample_radial_antithetic(rng, k, WIDTH)
    h = prod_mod._whiten_fold(x, weights[0])
    for w in weights[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
    y = fnp.maximum(h @ weights[-1], 0.0)
    y_np = np.asarray(y, dtype=np.float64)
    return float(np.mean(np.linalg.norm(y_np, axis=1))), flops_for_k(k)


def percentile_cut(scores: list[float], pct: float) -> float:
    return float(np.percentile(scores, pct))


@dataclass
class PolicySpec:
    name: str
    mode: str  # prod | submit | adaptive
    easy_top_pct: float = 15.0  # fraction of MLPs labeled easy (conservative)
    frac_easy: float = FRAC_EASY_CONS
    frac_default: float = FRAC_PROD
    ranker: str = "entropy"  # entropy | y_norm


def build_arms() -> list[PolicySpec]:
    return [
        PolicySpec("prod_submit_exact", "prod"),
        PolicySpec("rejected_submit", "submit"),
        PolicySpec(
            "holdout_tercile_adj",
            "adaptive",
            easy_top_pct=33.33,
            frac_easy=FRAC_EASY_SUBMIT,
            ranker="entropy",
        ),
        PolicySpec(
            "holdout_top15_frac012",
            "adaptive",
            easy_top_pct=15.0,
            frac_easy=FRAC_EASY_CONS,
            ranker="entropy",
        ),
        PolicySpec(
            "holdout_top10_frac012",
            "adaptive",
            easy_top_pct=10.0,
            frac_easy=FRAC_EASY_CONS,
            ranker="entropy",
        ),
        PolicySpec(
            "holdout_top15_frac013",
            "adaptive",
            easy_top_pct=15.0,
            frac_easy=FRAC_EASY_MILD,
            ranker="entropy",
        ),
        PolicySpec(
            "holdout_ynorm_top15",
            "adaptive",
            easy_top_pct=15.0,
            frac_easy=FRAC_EASY_CONS,
            ranker="y_norm",
        ),
    ]


def calibrate_cut(
    cal_seeds: list[int],
    wf_cache: dict[int, list[fnp.ndarray]],
    *,
    ranker: str,
    easy_top_pct: float,
) -> float:
    """``easy_top_pct`` = fraction of easiest MLPs (e.g. 15 → top 15% easy)."""
    scores: list[float] = []
    for s in cal_seeds:
        if ranker == "entropy":
            scores.append(probe_entropy_l8(wf_cache[s], s))
        elif ranker == "y_norm":
            scores.append(probe_y_norm(wf_cache[s], s)[0])
        else:
            raise ValueError(ranker)
    # entropy: higher → easier → cut at p(100 - easy_top_pct)
    # y_norm: lower → easier → cut at p(easy_top_pct)
    pct = (100.0 - easy_top_pct) if ranker == "entropy" else easy_top_pct
    return percentile_cut(scores, pct)


def is_easy(score: float, cut: float, *, ranker: str) -> bool:
    # Higher entropy_rank @ L8 → easier. Higher y_norm → harder in study — invert.
    if ranker == "entropy":
        return score > cut
    if ranker == "y_norm":
        return score <= cut
    raise ValueError(ranker)


def predict_adaptive(
    mlp_seed: int,
    weights: list[fnp.ndarray],
    *,
    cut: float,
    frac_easy: float,
    frac_default: float,
    ranker: str,
) -> tuple[np.ndarray, int, bool, float]:
    reserved = probe_flops() if ranker == "entropy" else probe_y_norm(weights, mlp_seed)[1]
    if ranker == "entropy":
        score = probe_entropy_l8(weights, mlp_seed)
    else:
        score, reserved = probe_y_norm(weights, mlp_seed)
    easy = is_easy(score, cut, ranker=ranker)
    frac = frac_easy if easy else frac_default
    k = submit_mod._sample_count(BUDGET, WIDTH, DEPTH, frac=frac, reserved=reserved)
    rng = fnp.random.default_rng(mlp_seed)
    x = prod_mod._sample_radial_antithetic(rng, k, WIDTH)
    h = prod_mod._whiten_fold(x, weights[0])
    for w in weights[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
    y = fnp.maximum(h @ weights[-1], 0.0)
    final_mean = prod_mod._weighted_mean_antithetic(y, prod_mod._radial_is_weights(x[: k // 2]))
    pred = np.asarray(final_mean, dtype=np.float64)
    total_flops = reserved + flops_for_k(k)
    return pred, total_flops, easy, frac


def predict_prod(mlp_seed: int, weights: list[fnp.ndarray]) -> tuple[np.ndarray, int]:
    mlp = build_mlp(WIDTH, DEPTH, mlp_seed)
    est = prod_mod.Estimator()
    out = est.predict(mlp, BUDGET)
    k = prod_mod._sample_count(BUDGET, WIDTH, DEPTH)
    return np.asarray(out[-1], dtype=np.float64), flops_for_k(k)


def predict_submit(mlp_seed: int) -> tuple[np.ndarray, int, bool, float]:
    mlp = build_mlp(WIDTH, DEPTH, mlp_seed)
    e8 = probe_entropy_l8(list(mlp.weights), mlp_seed)
    easy = e8 > submit_mod._ENT_P67
    frac = submit_mod._frac_from_entropy(e8)
    reserved = probe_flops()
    k = submit_mod._sample_count(BUDGET, WIDTH, DEPTH, frac=frac, reserved=reserved)
    out = submit_mod.Estimator().predict(mlp, BUDGET)
    return np.asarray(out[-1], dtype=np.float64), reserved + flops_for_k(k), easy, frac


def old_gate_ent_bucket(seed: int, weights_np: list[np.ndarray], p33: float, p67: float) -> str:
    """Buggy gate path: NumPy probe, seed+4242 cal / batch_seed eval — diagnostic only."""
    n = PROBE_K // 2
    rng = np.random.default_rng(seed + 4242)
    u = rng.standard_normal((n, WIDTH)).astype(np.float64)
    x = np.vstack([u, -u])
    acts = forward_to_layers(weights_np, x, (8,))
    e8 = float(activation_stats(acts[8])["entropy_rank"])
    score_inv = -e8
    p33i, p67i = -p67, -p33
    if score_inv <= p33i:
        return "easy"
    if score_inv <= p67i:
        return "mid"
    return "hard"


def run_whest_mini(arms: dict[str, Path]) -> None:
    whest = ROOT / ".venv" / "bin" / "whest"
    dataset = "hf://aicrowd/arc-whestbench-public-2026@v1-phase1"
    rows: list[dict] = []
    for name, path in arms.items():
        cmd = [
            str(whest),
            "run",
            "--estimator",
            str(path if path.is_file() else path.parent),
            "--dataset",
            dataset,
            "--split",
            "mini",
            "--runner",
            "subprocess",
            "--format",
            "json",
        ]
        print(f"\n[whest mini] {name} ...", flush=True)
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        raw = proc.stdout + proc.stderr
        if proc.returncode != 0:
            print(f"  ERROR: {raw[-1500:]}")
            continue
        dec = json.JSONDecoder()
        best = None
        for i, ch in enumerate(raw):
            if ch != "{":
                continue
            try:
                obj, _ = dec.raw_decode(raw, i)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "results" in obj:
                best = obj
        if best is None:
            print("  ERROR: no JSON in output")
            continue
        r = best["results"]
        adj = r["adjusted_final_layer_score"]
        rows.append({"arm": name, "adjusted": adj, "final_mse": r["final_layer_mse"]})
        print(f"  adj={adj:.6e}  raw_mse={r['final_layer_mse']:.6e}")
    if len(rows) >= 2:
        prod_adj = next(x["adjusted"] for x in rows if x["arm"] == "prod")
        print("\n=== whest mini vs prod ===")
        for row in rows:
            ratio = row["adjusted"] / prod_adj
            print(f"  {row['arm']:>22}  adj={row['adjusted']:.6e}  ratio={ratio:.4f}x")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-seeds", type=int, default=20)
    p.add_argument("--n-cal", type=int, default=40)
    p.add_argument("--cal-offset", type=int, default=CAL_OFFSET)
    p.add_argument("--whest-mini", action="store_true", help="also run whest run --split mini")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    eval_seeds = list(range(args.eval_seeds))
    cal_seeds = list(range(args.cal_offset, args.cal_offset + args.n_cal))
    arms = build_arms()

    print("=" * 96)
    print("Adaptive-K AUDIT gate (submit-exact + hold-out cal)")
    print("=" * 96)
    print(f"eval seeds={eval_seeds[0]}..{eval_seeds[-1]}  cal={cal_seeds[0]}..{cal_seeds[-1]}")
    print(f"PASS adj ≤ {PASS_RATIO}× prod_submit_exact\n")

    all_seeds = sorted(set(eval_seeds) | set(cal_seeds))
    truths: dict[int, np.ndarray] = {}
    wf_cache: dict[int, list[fnp.ndarray]] = {}
    w_np_cache: dict[int, list[np.ndarray]] = {}
    for s in all_seeds:
        wf = fnp_weights(s)
        wf_cache[s] = wf
        w_np = [np.asarray(w, dtype=np.float64) for w in wf]
        w_np_cache[s] = w_np
        truths[s] = truth_final(w_np, s)

    cuts: dict[str, float] = {}
    for arm in arms:
        if arm.mode != "adaptive":
            continue
        cuts[arm.name] = calibrate_cut(
            cal_seeds, wf_cache, ranker=arm.ranker, easy_top_pct=arm.easy_top_pct
        )
        print(
            f"  cal {arm.name:>22}: cut={cuts[arm.name]:.4g}  "
            f"top{arm.easy_top_pct:.0f}% easy  ranker={arm.ranker}"
        )

    # Gate vs submit bucket agreement (old gate cal on eval — leakage diagnostic)
    cal_ent = [probe_entropy_l8(wf_cache[s], s) for s in eval_seeds]
    p33_leak, p67_leak = np.percentile(cal_ent, [33.33, 66.67])
    agree = 0
    for s in eval_seeds:
        submit_easy = probe_entropy_l8(wf_cache[s], s) > submit_mod._ENT_P67
        old = old_gate_ent_bucket(s, w_np_cache[s], float(p33_leak), float(p67_leak))
        old_easy = old == "easy"
        if submit_easy == old_easy:
            agree += 1
    print(f"\n  old_gate vs submit bucket agreement (eval seeds, leaky cal): {agree}/{len(eval_seeds)}")

    mses: dict[str, list[float]] = {a.name: [] for a in arms}
    adjs: dict[str, list[float]] = {a.name: [] for a in arms}
    easy_flags: dict[str, list[bool]] = {a.name: [] for a in arms}
    fracs: dict[str, list[float]] = {a.name: [] for a in arms}

    t0 = time.perf_counter()
    per_seed: list[tuple[int, float, float, bool]] = []

    for s in eval_seeds:
        wf = wf_cache[s]
        tr = truths[s]
        prod_pred, prod_flops = predict_prod(s, wf)
        prod_mse = float(np.mean((prod_pred - tr) ** 2))
        mses["prod_submit_exact"].append(prod_mse)
        adjs["prod_submit_exact"].append(adj_proxy(prod_mse, prod_flops, RM_S))

        for arm in arms:
            if arm.name == "prod_submit_exact":
                continue
            if arm.mode == "submit":
                pred, flops, easy, frac = predict_submit(s)
            elif arm.mode == "adaptive":
                pred, flops, easy, frac = predict_adaptive(
                    s,
                    wf,
                    cut=cuts[arm.name],
                    frac_easy=arm.frac_easy,
                    frac_default=arm.frac_default,
                    ranker=arm.ranker,
                )
            else:
                raise ValueError(arm.mode)
            mse = float(np.mean((pred - tr) ** 2))
            mses[arm.name].append(mse)
            adjs[arm.name].append(adj_proxy(mse, flops, RM_S))
            easy_flags[arm.name].append(easy)
            fracs[arm.name].append(frac)
            if arm.name == "holdout_top15_frac012":
                per_seed.append((s, prod_mse, mse, easy))

    prod_mse_mean = float(np.mean(mses["prod_submit_exact"]))
    prod_adj_mean = float(np.mean(adjs["prod_submit_exact"]))

    print(f"\n{'arm':>26} {'MSE':>11} {'MSE/p':>8} {'adj':>11} {'adj/p':>8} {'easy%':>6}")
    print("-" * 88)
    promote: list[str] = []
    for arm in arms:
        mse = float(np.mean(mses[arm.name]))
        adj = float(np.mean(adjs[arm.name]))
        mse_r = mse / prod_mse_mean
        adj_r = adj / prod_adj_mean
        easy_pct = 100.0 * sum(easy_flags[arm.name]) / max(len(easy_flags[arm.name]), 1)
        tag = " *" if arm.name != "prod_submit_exact" and adj_r <= PASS_RATIO else ""
        if arm.mode == "adaptive" and easy_pct == 0.0:
            tag = " (no easy — inactive)"
        print(
            f"{arm.name:>26} {mse:>11.3e} {mse_r:>7.3f}x {adj:>11.3e} {adj_r:>7.3f}x "
            f"{easy_pct:>5.1f}{tag}"
        )
        if arm.name != "prod_submit_exact" and adj_r <= PASS_RATIO:
            if arm.mode == "adaptive" and easy_pct == 0.0:
                continue
            promote.append(arm.name)

    print("\n--- Per-seed: prod vs holdout_top15_frac012 ---")
    print(f"{'seed':>5} {'prod_mse':>11} {'cons_mse':>11} {'ratio':>7} {'easy':>5}")
    for s, pm, cm, easy in per_seed:
        ratio = cm / pm if pm > 0 else float("nan")
        flag = "Y" if easy else "N"
        warn = " !!" if easy and ratio > 1.5 else ""
        print(f"{s:>5} {pm:>11.3e} {cm:>11.3e} {ratio:>6.2f}x {flag:>5}{warn}")

    print(f"\nElapsed {time.perf_counter() - t0:.1f}s")
    print("\n" + "=" * 96)
    print("VERDICT")
    print("=" * 96)
    rej_adj = float(np.mean(adjs["rejected_submit"])) / prod_adj_mean
    cons_adj = float(np.mean(adjs["holdout_top15_frac012"])) / prod_adj_mean
    print(f"  rejected_submit replay: adj {rej_adj:.3f}× prod")
    print(f"  holdout_top15_frac012:  adj {cons_adj:.3f}× prod")
    if promote:
        print(f"  PASS (≤{PASS_RATIO}×): {', '.join(promote)}")
    else:
        print(f"  No arm clears ≤{PASS_RATIO}× — keep prod fixed; do not submit adaptive-K")

    if args.whest_mini:
        run_whest_mini(
            {
                "prod": ROOT / "estimator.py",
                "rejected_submit": ROOT / "submit_adaptive_k" / "estimator.py",
            }
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
