#!/usr/bin/env python3
"""Difficulty Prediction Study — cheap features vs prod final-layer MSE.

For each MLP (public split proxy or HF dataset):
  1. Run prod radial IS → mean MSE vs MC truth.
  2. Extract deployable + oracle feature groups.
  3. Ridge regression with leave-one-out CV → R² on log(MSE).

Goal: if deployable LOOCV R² ≥ 0.5, per-MLP budget/proposal adaptation is credible.

Feature groups:
  - weight_spectrum: per-layer cond, fro, smax (layers 0,8,16,31 + globals)
  - early_compression: stable_rank, entropy_rank, λ1/tr, λ3/tr @ L0,L2,L4,L8
    (small i.i.d. batch, no truth)
  - pilot_prod: cov_cond, batch_y_var, ||h_30|| from k_pilot antithetic batch
  - oracle: truth_var, truth_norm (cheating ceiling)

Also reports binary policy simulation: assign k×{0.8, 1.0, 1.2} by predicted tercile
vs oracle tercile (does not change total budget across MLPs — per-MLP trade only).

Run:
  .venv/bin/python scripts/study_difficulty_prediction.py --quick
  .venv/bin/python scripts/study_difficulty_prediction.py --seeds 50 --batches 8
  .venv/bin/python scripts/study_difficulty_prediction.py --dataset aicrowd/arc-whestbench-public-2026
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import flopscope.numpy as fnp
import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from estimator import (  # noqa: E402
    _WHITEN_FIXED_FLOPS,
    _cov_einsum_flops,
    _radial_is_weights,
    _sample_count,
    _sample_radial_antithetic,
    _weighted_mean_antithetic,
    _whiten_fold,
)
from gate_l0_phase2 import forward_y_and_penultimate  # noqa: E402
from gate_radial_strata import truth_final  # noqa: E402
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
N_TRUTH = 100_000
CHUNK = 20_000
PILOT_K = 512
COMPRESS_K = 512
COMPRESS_LAYERS = (0, 2, 4, 8)
WEIGHT_LAYERS = (0, 8, 16, 31)
RIDGE_ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
STRONG_R2 = 0.50
WEAK_R2 = 0.25


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def flops_for_k(k: int) -> int:
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def to_fnp_weights(weights: list[np.ndarray]) -> list[fnp.ndarray]:
    return [fnp.asarray(w, dtype=fnp.float32) for w in weights]


def stable_rank(cov: np.ndarray) -> float:
    tr = float(np.trace(cov))
    tr2 = float(np.trace(cov @ cov))
    return (tr * tr) / (tr2 + 1e-30)


def entropy_rank(cov: np.ndarray) -> float:
    vals = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    s = float(vals.sum())
    if s <= 0:
        return 0.0
    p = np.clip(vals / s, 1e-30, 1.0)
    return float(np.exp(-(p * np.log(p)).sum()))


def layer_spectrum(W: np.ndarray) -> dict[str, float]:
    s = np.linalg.svd(W, compute_uv=False)
    s = np.maximum(s, 1e-12)
    return {
        "fro": float(np.linalg.norm(W, ord="fro")),
        "cond": float(s[0] / s[-1]),
        "smax": float(s[0]),
        "smin": float(s[-1]),
        "smax_smin": float(s[0] / s[-1]),
    }


def activation_stats(h: np.ndarray) -> dict[str, float]:
    hc = h - h.mean(0, keepdims=True)
    cov = (hc.T @ hc) / float(h.shape[0])
    evals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))[::-1]
    tr = float(np.trace(cov)) + 1e-30
    return {
        "stable_rank": stable_rank(cov),
        "entropy_rank": entropy_rank(cov),
        "lam1_tr": float(evals[0] / tr) if evals.size else 0.0,
        "lam3_tr": float(evals[:3].sum() / tr) if evals.size else 0.0,
        "var_act": float(np.var(h)),
        "mean_abs": float(np.mean(np.abs(h))),
        "frac_active": float(np.mean(h > 0.0)),
    }


def forward_to_layers(
    weights: list[np.ndarray], x: np.ndarray, layer_idxs: tuple[int, ...]
) -> dict[int, np.ndarray]:
    want = set(layer_idxs)
    out: dict[int, np.ndarray] = {}
    h = np.maximum(x @ weights[0], 0.0)
    if 0 in want:
        out[0] = h.copy()
    for li in range(1, len(weights) - 1):
        h = np.maximum(h @ weights[li], 0.0)
        if li in want:
            out[li] = h.copy()
    h = np.maximum(h @ weights[-1], 0.0)
    if (len(weights) - 1) in want:
        out[len(weights) - 1] = h.copy()
    return out


def batch_cov_cond(u_half: np.ndarray) -> float:
    cov = (u_half.T @ u_half) / float(u_half.shape[0])
    e = np.linalg.eigvalsh(cov)
    e = np.maximum(e, 1e-12)
    return float(e[-1] / e[0])


def prod_mse(
    wf: list[fnp.ndarray],
    weights: list[np.ndarray],
    truth: np.ndarray,
    k: int,
    seed: int,
    batches: int,
) -> float:
    mses: list[float] = []
    for b in range(batches):
        rng = fnp.random.default_rng(seed * 10_000 + b * 17)
        x = _sample_radial_antithetic(rng, k, WIDTH)
        h = _whiten_fold(x, wf[0])
        for w in wf[1:-1]:
            h = fnp.maximum(h @ w, 0.0)
        y = fnp.maximum(h @ wf[-1], 0.0)
        w = _radial_is_weights(x[: k // 2])
        pred = np.asarray(_weighted_mean_antithetic(y, w), dtype=np.float64)
        mses.append(float(np.mean((pred - truth) ** 2)))
    return float(np.mean(mses))


def extract_features(
    weights: list[np.ndarray],
    wf: list[fnp.ndarray],
    truth: np.ndarray,
    seed: int,
) -> dict[str, float]:
    feats: dict[str, float] = {}

    # Oracle (cheating)
    feats["oracle_truth_var"] = float(np.var(truth))
    feats["oracle_truth_norm"] = float(np.linalg.norm(truth))
    feats["oracle_truth_mean_abs"] = float(np.mean(np.abs(truth)))

    # Weight spectrum
    spec_prod = 1.0
    fro_sum = 0.0
    for li, W in enumerate(weights):
        sp = layer_spectrum(W)
        fro_sum += sp["fro"]
        spec_prod *= sp["smax"]
        if li in WEIGHT_LAYERS:
            for k, v in sp.items():
                feats[f"w{li}_{k}"] = v
    feats["weight_fro_sum"] = fro_sum
    feats["weight_spec_prod"] = float(spec_prod)

    # Early compression (raw Gaussian, no whitening — cheap geometry probe)
    rng = np.random.default_rng(seed + 12345)
    n = COMPRESS_K // 2
    u = rng.standard_normal((n, WIDTH)).astype(np.float64)
    x = np.vstack([u, -u])
    acts = forward_to_layers(weights, x, COMPRESS_LAYERS)
    ranks: dict[int, float] = {}
    for li in COMPRESS_LAYERS:
        st = activation_stats(acts[li])
        ranks[li] = st["stable_rank"]
        for k, v in st.items():
            feats[f"actL{li}_{k}"] = v
    if 0 in ranks and 8 in ranks and ranks[0] > 0:
        feats["compress_ratio_L8_L0"] = ranks[8] / ranks[0]
    if 0 in ranks and 4 in ranks and ranks[0] > 0:
        feats["compress_ratio_L4_L0"] = ranks[4] / ranks[0]

    # Pilot on prod path (deployable)
    rng_p = fnp.random.default_rng(seed + 54321)
    k_p = PILOT_K - (PILOT_K & 1)
    x_p = _sample_radial_antithetic(rng_p, k_p, WIDTH)
    y_p, h_p = forward_y_and_penultimate(wf, x_p)
    y_np = np.asarray(y_p, dtype=np.float64)
    h_np = np.asarray(h_p, dtype=np.float64)
    u_p = np.asarray(x_p[: k_p // 2], dtype=np.float64)
    feats["pilot_cov_cond"] = batch_cov_cond(u_p)
    feats["pilot_y_var"] = float(np.var(y_np))
    feats["pilot_y_norm"] = float(np.mean(np.linalg.norm(y_np, axis=1)))
    feats["pilot_h30_norm"] = float(np.mean(np.linalg.norm(h_np, axis=1)))
    feats["pilot_h30_var"] = float(np.var(h_np))

    return feats


def load_mlps(args: argparse.Namespace) -> list[tuple[str, list[np.ndarray], int]]:
    if args.dataset:
        from whestbench.dataset import load_dataset

        ds = load_dataset(args.dataset, revision=args.revision, split=args.split)
        n = min(args.seeds, len(ds))
        out: list[tuple[str, list[np.ndarray], int]] = []
        for i in range(n):
            row = ds[i]
            name = row["mlp_name"]
            weights = [np.asarray(w, dtype=np.float64) for w in row["weights"]]
            seed = int(row["mlp_seed"])
            out.append((name, weights, seed))
        return out

    return [
        (f"build_mlp-{s}", [np.asarray(w, np.float64) for w in build_mlp(WIDTH, DEPTH, s).weights], s)
        for s in range(args.seeds)
    ]


def ridge_loocv_r2(X: np.ndarray, y: np.ndarray, alphas: tuple[float, ...]) -> tuple[float, float, np.ndarray]:
    """Leave-one-out CV R²; returns (best_r2, best_alpha, yhat_loo)."""
    n = X.shape[0]
    best_r2 = -np.inf
    best_alpha = alphas[0]
    best_yhat = np.zeros(n)

    X_mean = X.mean(0)
    X_std = X.std(0)
    X_std[X_std < 1e-12] = 1.0
    Xn = (X - X_mean) / X_std

    for alpha in alphas:
        yhat = np.zeros(n)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            Xi = Xn[mask]
            yi = y[mask]
            # intercept
            Xi1 = np.column_stack([Xi, np.ones(Xi.shape[0])])
            p = Xi1.shape[1]
            A = Xi1.T @ Xi1 + alpha * np.eye(p)
            A[-1, -1] -= alpha  # don't penalize intercept
            beta = np.linalg.solve(A, Xi1.T @ yi)
            x_test = np.concatenate([(Xn[i] - 0.0), [1.0]])
            yhat[i] = float(x_test @ beta)
        ss_res = float(np.sum((y - yhat) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        if r2 > best_r2:
            best_r2 = r2
            best_alpha = alpha
            best_yhat = yhat.copy()

    return best_r2, best_alpha, best_yhat


def univariate_r2(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) < 1e-30:
        return float("nan")
    r, _ = pearsonr(x, y)
    return float(r * r)


@dataclass
class StudyRow:
    label: str
    seed: int
    mse: float
    log_mse: float
    features: dict[str, float] = field(default_factory=dict)


def feature_groups(all_keys: list[str]) -> dict[str, list[str]]:
    groups = {
        "pilot_prod": [k for k in all_keys if k.startswith("pilot_")],
        "early_compression": [k for k in all_keys if k.startswith("actL") or k.startswith("compress_")],
        "weight_spectrum": [k for k in all_keys if k.startswith("w") or k.startswith("weight_")],
        "oracle": [k for k in all_keys if k.startswith("oracle_")],
    }
    groups["deployable_all"] = groups["pilot_prod"] + groups["early_compression"] + groups["weight_spectrum"]
    groups["all_including_oracle"] = groups["deployable_all"] + groups["oracle"]
    return groups


def simulate_k_policy(
    mses: np.ndarray,
    scores: np.ndarray,
    *,
    k_easy: float = 0.8,
    k_hard: float = 1.2,
) -> dict[str, float]:
    """Per-MLP policy: tercile scores → k multiplier. MSE scales ~1/k at fixed bias."""
    n = len(mses)
    p33, p67 = np.percentile(scores, [33.33, 66.67])
    mult = np.ones(n)
    mult[scores <= p33] = k_easy
    mult[scores > p67] = k_hard
    # MSE ∝ 1/k (first order)
    adj_mse = mses / mult
    return {
        "mean_mse_uniform": float(mses.mean()),
        "mean_mse_policy": float(adj_mse.mean()),
        "improvement_pct": float(100.0 * (1.0 - adj_mse.mean() / mses.mean())),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=50)
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--dataset", type=str, default="")
    p.add_argument("--revision", type=str, default="v1-phase1")
    p.add_argument("--split", type=str, default="mini")
    p.add_argument("--out", type=str, default="artifacts/difficulty_study.json")
    args = p.parse_args()

    if args.quick:
        args.seeds = 15
        args.batches = 4

    k = _sample_count(BUDGET, WIDTH, DEPTH)
    mlps = load_mlps(args)

    print("=" * 88)
    print("Difficulty Prediction Study")
    print("=" * 88)
    print(
        f"n_mlps={len(mlps)}  k={k}  batches={args.batches}  "
        f"dataset={args.dataset or 'build_mlp proxy'}\n"
    )

    rows: list[StudyRow] = []
    t0 = time.perf_counter()
    for i, (label, weights, seed) in enumerate(mlps):
        wf = to_fnp_weights(weights)
        truth = truth_final(weights, seed)
        mse = prod_mse(wf, weights, truth, k, seed, args.batches)
        feats = extract_features(weights, wf, truth, seed)
        rows.append(StudyRow(label=label, seed=seed, mse=mse, log_mse=float(np.log10(mse + 1e-30)), features=feats))
        if (i + 1) % 5 == 0 or i + 1 == len(mlps):
            print(f"  {i + 1}/{len(mlps)}  {label}  mse={mse:.3e}", flush=True)

    elapsed = time.perf_counter() - t0
    mses = np.array([r.mse for r in rows])
    y = np.array([r.log_mse for r in rows])
    all_keys = sorted(rows[0].features.keys())
    groups = feature_groups(all_keys)

    print(f"\nMSE range: {mses.min():.3e} .. {mses.max():.3e}  ({mses.max()/mses.min():.2f}×)")
    print(f"Elapsed {elapsed:.1f}s\n")

    # Univariate R²
    print("--- Top univariate R² (log MSE) ---")
    uni: list[tuple[str, float, float]] = []
    for key in all_keys:
        x = np.array([r.features[key] for r in rows])
        r2 = univariate_r2(x, y)
        if np.isfinite(r2):
            uni.append((key, r2, float(spearmanr(x, y)[0])))
    uni.sort(key=lambda t: -t[1])
    print(f"{'feature':>28} {'R²':>8} {'ρ_sp':>8}")
    for key, r2, sp in uni[:20]:
        tag = "★" if r2 >= STRONG_R2 else ("~" if r2 >= WEAK_R2 else " ")
        print(f"{key:>28} {r2:>8.3f} {sp:>+8.3f}  {tag}")

    # Multivariate LOOCV ridge by group
    print("\n--- Multivariate ridge LOOCV R² (log MSE) ---")
    ridge_results: dict[str, dict[str, float]] = {}
    best_deploy_r2 = -np.inf
    best_deploy_name = ""
    for gname, keys in groups.items():
        if not keys:
            continue
        X = np.column_stack([[r.features[k] for r in rows] for k in keys])
        r2, alpha, yhat = ridge_loocv_r2(X, y, RIDGE_ALPHAS)
        ridge_results[gname] = {"r2_loocv": r2, "alpha": alpha, "n_features": len(keys)}
        tag = ""
        if gname != "oracle" and "oracle" not in gname:
            if r2 > best_deploy_r2:
                best_deploy_r2 = r2
                best_deploy_name = gname
        if r2 >= STRONG_R2:
            tag = " ★ STRONG"
        elif r2 >= WEAK_R2:
            tag = " ~ weak"
        print(f"  {gname:>22}: R²={r2:>6.3f}  α={alpha:g}  d={len(keys)}{tag}")

    # Policy simulation with oracle vs best deployable predictor
    print("\n--- Per-MLP k-policy simulation (MSE ∝ 1/k, tercile split) ---")
    oracle_score = np.array([r.features["oracle_truth_var"] for r in rows])
    pol_oracle = simulate_k_policy(mses, oracle_score)
    print(
        f"  oracle truth_var:  uniform={pol_oracle['mean_mse_uniform']:.3e}  "
        f"policy={pol_oracle['mean_mse_policy']:.3e}  "
        f"Δ={pol_oracle['improvement_pct']:+.1f}%"
    )

    if best_deploy_name:
        dep_keys = groups[best_deploy_name]
        X = np.column_stack([[r.features[k] for r in rows] for k in dep_keys])
        _, _, yhat = ridge_loocv_r2(X, y, RIDGE_ALPHAS)
        pred_score = yhat  # higher log_mse → harder
        pol_pred = simulate_k_policy(mses, pred_score)
        print(
            f"  predicted ({best_deploy_name}):  "
            f"policy={pol_pred['mean_mse_policy']:.3e}  Δ={pol_pred['improvement_pct']:+.1f}%"
        )

    # Binary cond policy (user suggestion)
    cond = np.array([r.features["pilot_cov_cond"] for r in rows])
    p30, p70 = np.percentile(cond, [30, 70])
    mult = np.ones(len(rows))
    mult[cond < p30] = 0.8
    mult[cond > p70] = 1.2
    pol_bin = float(np.mean(mses / mult))
    print(
        f"  binary pilot_cov_cond:  policy={pol_bin:.3e}  "
        f"Δ={100*(1-pol_bin/mses.mean()):+.1f}%  (p30={p30:.1f}, p70={p70:.1f})"
    )

    print("\n" + "=" * 88)
    print("VERDICT")
    print("=" * 88)
    if best_deploy_r2 >= STRONG_R2:
        print(f"  STRONG — deployable LOOCV R²={best_deploy_r2:.3f} ({best_deploy_name}). Worth adaptive-K gate.")
    elif best_deploy_r2 >= WEAK_R2:
        print(
            f"  WEAK — deployable LOOCV R²={best_deploy_r2:.3f} ({best_deploy_name}). "
            f"Binary policy maybe; fine control unlikely."
        )
    else:
        print(
            f"  CLOSED — deployable LOOCV R²={best_deploy_r2:.3f} ({best_deploy_name}). "
            f"Leader likely uses something other than cheap difficulty routing."
        )

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "n_mlps": len(rows),
            "k": k,
            "batches": args.batches,
            "dataset": args.dataset or "build_mlp",
            "elapsed_s": elapsed,
        },
        "mse_stats": {
            "min": float(mses.min()),
            "max": float(mses.max()),
            "mean": float(mses.mean()),
            "ratio_max_min": float(mses.max() / mses.min()),
        },
        "top_univariate": [{"feature": k, "r2": r2, "spearman": sp} for k, r2, sp in uni[:30]],
        "ridge_loocv": ridge_results,
        "best_deployable": {"group": best_deploy_name, "r2": best_deploy_r2},
        "policy_sim": {
            "oracle_truth_var": pol_oracle,
            "binary_pilot_cov_cond_mean_mse": pol_bin,
        },
        "rows": [
            {"label": r.label, "seed": r.seed, "mse": r.mse, "features": r.features} for r in rows
        ],
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
