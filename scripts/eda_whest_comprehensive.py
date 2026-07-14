#!/usr/bin/env python3
"""Comprehensive EDA: per-MLP features vs prod radial-IS adj proxy.

Collects network geometry, batch observables, and error drivers across seeds;
writes ``artifacts/eda_whest_summary.json`` for canvas / report.

Run:
  .venv/bin/python scripts/eda_whest_comprehensive.py --seeds 100 --batches 8
  .venv/bin/python scripts/eda_whest_comprehensive.py --quick
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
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
from gate_radial_strata import truth_final  # noqa: E402
from local_engine import build_mlp  # noqa: E402
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
FRAC = 0.155
KNOWN_PUBLIC = {
    "joshua-roberts": 44423,
    "elizabeth-james": 48629,
    "michael-byrd": 85030,
    "sheila-palmer": 93874,
}


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def flops_for_k(k: int) -> int:
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def adj_proxy(mse: float, flops: int, rm_s: float = 0.0) -> float:
    return mse * max(0.1, (flops + _LAMBDA_FLOPS_PER_SEC * rm_s) / BUDGET)


def to_fnp_weights(weights: list[np.ndarray]) -> list[fnp.ndarray]:
    return [fnp.asarray(w, dtype=fnp.float32) for w in weights]


def forward_final_y(wf: list[fnp.ndarray], x: fnp.ndarray) -> fnp.ndarray:
    h = _whiten_fold(x, wf[0])
    for w in wf[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
    return fnp.maximum(h @ wf[-1], 0.0)


def weight_fro_norms(weights: list[np.ndarray]) -> list[float]:
    return [float(np.linalg.norm(w, ord="fro")) for w in weights]


def w0_spectral(w0: np.ndarray) -> tuple[float, float]:
    s = np.linalg.svd(w0, compute_uv=False)
    s = np.maximum(s, 1e-12)
    return float(s[0] / s[-1]), float(s[0])


def batch_cov_cond(u_half: np.ndarray) -> float:
    cov = (u_half.T @ u_half) / float(u_half.shape[0])
    e = np.linalg.eigvalsh(cov)
    e = np.maximum(e, 1e-12)
    return float(e[-1] / e[0])


def ess_ratio(w_half: np.ndarray) -> float:
    w_full = np.concatenate([w_half, w_half])
    s = float(w_full.sum())
    if s <= 0:
        return 0.0
    return (s * s) / float(np.sum(w_full * w_full)) / max(w_half.shape[0] * 2, 1)


@dataclass
class MlpRow:
    seed: int
    label: str
    adj: float
    mse: float
    truth_var: float
    truth_norm: float
    truth_mean_abs: float
    cov_cond: float
    ess_n: float
    batch_y_var: float
    w0_fro: float
    w0_cond: float
    w0_smax: float
    w_last_fro: float
    weight_fro_sum: float
    err_l2: float
    err_rel: float


def corr_pair(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    if np.std(x) < 1e-30 or np.std(y) < 1e-30:
        return {"pearson": float("nan"), "spearman": float("nan")}
    return {
        "pearson": float(pearsonr(x, y)[0]),
        "spearman": float(spearmanr(x, y)[0]),
    }


def diagnose_seed(
    seed: int,
    k: int,
    flops: int,
    rm_s: float,
    batches: int,
) -> MlpRow:
    weights = [np.asarray(w, np.float64) for w in build_mlp(WIDTH, DEPTH, seed).weights]
    wf = to_fnp_weights(weights)
    truth = truth_final(weights, seed)
    tv = float(np.var(truth))
    mses: list[float] = []
    conds: list[float] = []
    esses: list[float] = []
    yvars: list[float] = []
    preds: list[np.ndarray] = []
    for b in range(batches):
        rng = fnp.random.default_rng(seed * 10_000 + b * 17)
        x = _sample_radial_antithetic(rng, k, WIDTH)
        y = forward_final_y(wf, x)
        u = np.asarray(x[: k // 2], dtype=np.float64)
        w_half = np.asarray(_radial_is_weights(x[: k // 2]), dtype=np.float64)
        pred = np.asarray(_weighted_mean_antithetic(y, w_half), dtype=np.float64)
        preds.append(pred)
        mses.append(float(np.mean((pred - truth) ** 2)))
        conds.append(batch_cov_cond(u))
        esses.append(ess_ratio(w_half))
        yvars.append(float(np.var(np.asarray(y, dtype=np.float64))))
    mse = float(np.mean(mses))
    pred_mean = np.mean(preds, axis=0)
    err = pred_mean - truth
    fro_norms = weight_fro_norms(weights)
    w0c, w0s = w0_spectral(weights[0])
    label = next((n for n, s in KNOWN_PUBLIC.items() if s == seed), f"seed-{seed}")
    return MlpRow(
        seed=seed,
        label=label,
        adj=adj_proxy(mse, flops, rm_s),
        mse=mse,
        truth_var=tv,
        truth_norm=float(np.linalg.norm(truth)),
        truth_mean_abs=float(np.mean(np.abs(truth))),
        cov_cond=float(np.mean(conds)),
        ess_n=float(np.mean(esses)),
        batch_y_var=float(np.mean(yvars)),
        w0_fro=fro_norms[0],
        w0_cond=w0c,
        w0_smax=w0s,
        w_last_fro=fro_norms[-1],
        weight_fro_sum=float(sum(fro_norms)),
        err_l2=float(np.linalg.norm(err)),
        err_rel=float(np.linalg.norm(err) / (np.linalg.norm(truth) + 1e-12)),
    )


def tertile_stats(rows: list[MlpRow], key: str) -> dict:
    adjs = np.array([getattr(r, key) for r in rows])
    adj_target = np.array([r.adj for r in rows])
    p33, p67 = np.quantile(adj_target, [1 / 3, 2 / 3])
    head = [r for r in rows if r.adj <= p33]
    tail = [r for r in rows if r.adj >= p67]
    if not head or not tail:
        return {}
    h = float(np.mean([getattr(r, key) for r in head]))
    t = float(np.mean([getattr(r, key) for r in tail]))
    return {"head_mean": h, "tail_mean": t, "tail_over_head": t / h if h else float("nan")}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=100)
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--out", type=Path, default=ROOT / "artifacts" / "eda_whest_summary.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    n_seeds = 20 if args.quick else args.seeds
    batches = 3 if args.quick else args.batches
    seeds = list(range(n_seeds))
    k = _sample_count(BUDGET, WIDTH, DEPTH)
    flops = flops_for_k(k)

    t0 = time.perf_counter()
    _ = diagnose_seed(0, k, flops, 0.0, 1)
    rm_s = time.perf_counter() - t0

    print(f"EDA: {n_seeds} seeds × {batches} batches  k={k}  frac={FRAC}", flush=True)
    rows: list[MlpRow] = []
    for i, s in enumerate(seeds):
        rows.append(diagnose_seed(s, k, flops, rm_s, batches))
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{n_seeds} done", flush=True)

    adjs = np.array([r.adj for r in rows])
    mses = np.array([r.mse for r in rows])
    feature_keys = [
        "truth_var",
        "truth_norm",
        "truth_mean_abs",
        "cov_cond",
        "ess_n",
        "batch_y_var",
        "w0_fro",
        "w0_cond",
        "w0_smax",
        "w_last_fro",
        "weight_fro_sum",
        "err_l2",
        "err_rel",
    ]
    correlations = {
        k: corr_pair(np.array([getattr(r, k) for r in rows]), adjs) for k in feature_keys
    }
    tertiles = {k: tertile_stats(rows, k) for k in feature_keys}

    ranked = sorted(rows, key=lambda r: r.adj)
    worst10 = [asdict(r) for r in ranked[-10:]]
    best10 = [asdict(r) for r in ranked[:10]]
    known = [asdict(r) for r in rows if r.seed in KNOWN_PUBLIC.values()]

    # Leaderboard reference (2026-06-30)
    leaderboard = {
        "german_alfaro_adj": 2.794e-7,
        "german_alfaro_final_mse": 1.779e-6,
        "mliston_adj": 1.684e-7,
        "leaderboard_rank": 19,
    }

    closed_experiments = [
        {"phase": "1 frac=0.150", "local": "0.990×", "grader": "+10.0%", "status": "CLOSED"},
        {"phase": "2 L0 tilt/boundary", "local": "best 1.228×", "grader": "—", "status": "CLOSED"},
        {"phase": "3 tail k-shift", "local": "oracle 1.034×", "grader": "—", "status": "CLOSED"},
        {"phase": "C Neyman", "local": "oracle 1.467×", "grader": "—", "status": "CLOSED"},
        {"phase": "shrink_adapt", "local": "0.986×", "grader": "+9.0%", "status": "CLOSED"},
    ]

    summary = {
        "meta": {
            "n_seeds": n_seeds,
            "batches": batches,
            "k": k,
            "frac": FRAC,
            "util": flops / BUDGET,
            "prod_grader_adj": 2.794e-7,
        },
        "adj_distribution": {
            "mean": float(np.mean(adjs)),
            "p25": float(np.quantile(adjs, 0.25)),
            "p50": float(np.quantile(adjs, 0.50)),
            "p75": float(np.quantile(adjs, 0.75)),
            "p90": float(np.quantile(adjs, 0.90)),
            "worst": float(np.max(adjs)),
            "best": float(np.min(adjs)),
            "iqr": float(np.quantile(adjs, 0.75) - np.quantile(adjs, 0.25)),
        },
        "mse_distribution": {
            "mean": float(np.mean(mses)),
            "p25": float(np.quantile(mses, 0.25)),
            "p75": float(np.quantile(mses, 0.75)),
        },
        "correlations_with_adj": correlations,
        "tertile_head_tail": tertiles,
        "best10": best10,
        "worst10": worst10,
        "known_public_names": known,
        "leaderboard": leaderboard,
        "closed_experiments": closed_experiments,
        "all_rows": [asdict(r) for r in rows],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {args.out}")

    print("\nTop |Spearman| with adj:")
    ranked_corr = sorted(
        [(k, abs(v["spearman"])) for k, v in correlations.items() if not np.isnan(v["spearman"])],
        key=lambda t: -t[1],
    )
    for k, s in ranked_corr[:8]:
        print(f"  {k:18s}  ρ={correlations[k]['spearman']:+.3f}")

    print(f"\nAdj IQR={summary['adj_distribution']['iqr']:.3e}  "
          f"worst/best={summary['adj_distribution']['worst']/summary['adj_distribution']['best']:.1f}×")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
