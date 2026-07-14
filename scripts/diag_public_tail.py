"""Per-MLP tail diagnostics: adj proxy vs L0 IS / whitening geometry.

Maps histogram outliers to per-seed drivers (MSE, util proxy, ESS, cov cond,
tertile imbalance). Uses the HF public mini dataset when available; otherwise
falls back to build_mlp seeds 0..n-1 (same gate harness as gate_radial_strata).

Run:
  python scripts/diag_public_tail.py
  python scripts/diag_public_tail.py --dataset aicrowd/arc-whestbench-public-2026 --n-mlps 50
  python scripts/diag_public_tail.py --seeds 50 --frac 0.155 0.100
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import chi2, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from estimator import _WHITEN_FIXED_FLOPS, _cov_einsum_flops  # noqa: E402
from gate_radial_l0 import fold_w0_from_u, forward_from_x, sample_iid_antithetic  # noqa: E402
from gate_radial_strata import (  # noqa: E402
    chi2_cutpoints,
    radial_is_weights,
    sample_radial_antithetic_n,
    stratum_masks,
    weighted_mean_antithetic,
)
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC  # noqa: E402
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
BATCHES = 12
N_TRUTH = 60_000
CHUNK = 4096
N_STRATA = 3
KNOWN_PUBLIC = {
    "joshua-roberts": 44423,
    "elizabeth-james": 48629,
    "michael-byrd": 85030,
    "sheila-palmer": 93874,
}


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def sample_count(frac: float, budget: int = BUDGET) -> int:
    flop_budget = int(frac * budget)
    k = (flop_budget - _WHITEN_FIXED_FLOPS) // per_sample_flops()
    for _ in range(6):
        cov = _cov_einsum_flops(k, WIDTH)
        k_new = (flop_budget - _WHITEN_FIXED_FLOPS - cov) // per_sample_flops()
        k_new = int(max(32, min(1_000_000, k_new)))
        k_new -= k_new & 1
        if k_new == k:
            break
        k = k_new
    k = int(max(32, min(1_000_000, k)))
    return k - (k & 1)


def flops_for_k(k: int) -> int:
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def adj_proxy(mse: float, flops: int, rm_s: float = 0.0) -> float:
    util = (flops + _LAMBDA_FLOPS_PER_SEC * rm_s) / BUDGET
    return mse * max(0.1, util)


def truth_final(weights: list[np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 9000)
    acc = np.zeros(WIDTH, dtype=np.float64)
    done = 0
    while done < N_TRUTH:
        b = min(CHUNK, N_TRUTH - done)
        x = rng.standard_normal((b, WIDTH))
        h = np.maximum(x @ weights[0], 0.0)
        for wt in weights[1:-1]:
            h = np.maximum(h @ wt, 0.0)
        acc += np.maximum(h @ weights[-1], 0.0).sum(0)
        done += b
    return acc / N_TRUTH


def ess_ratio(w_half: np.ndarray) -> float:
    w_full = np.concatenate([w_half, w_half])
    s = float(w_full.sum())
    if s <= 0:
        return 0.0
    return (s * s) / float(np.sum(w_full * w_full)) / max(w_half.shape[0] * 2, 1)


def tertile_imbalance(u_half: np.ndarray) -> float:
    r2 = np.sum(u_half * u_half, axis=1)
    cuts = chi2_cutpoints(N_STRATA)
    counts = np.array([int(np.count_nonzero(m)) for m in stratum_masks(r2, cuts)], dtype=np.float64)
    target = u_half.shape[0] / N_STRATA
    return float(np.max(np.abs(counts - target)) / max(target, 1.0))


def batch_cov_cond(u_half: np.ndarray) -> float:
    cov = (u_half.T @ u_half) / float(u_half.shape[0])
    eigs = np.linalg.eigvalsh(cov)
    eigs = np.maximum(eigs, 1e-12)
    return float(eigs[-1] / eigs[0])


@dataclass
class MlpRow:
    label: str
    seed: int
    mse: float
    adj: float
    util: float
    ess_n: float
    w_max: float
    tert_imb: float
    cov_cond: float
    w0_fro: float
    truth_var: float


def load_mlps(args: argparse.Namespace) -> list[tuple[str, list[np.ndarray], int]]:
    if args.dataset:
        from whestbench.dataset import load_dataset

        ds = load_dataset(args.dataset, revision=args.revision, split=args.split)
        n = min(args.n_mlps, len(ds))
        out: list[tuple[str, list[np.ndarray], int]] = []
        for i in range(n):
            row = ds[i]
            name = row["mlp_name"]
            weights = [np.asarray(w, dtype=np.float64) for w in row["weights"]]
            seed = int(row["mlp_seed"])
            out.append((name, weights, seed))
        return out

    out = []
    for s in range(args.seeds):
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
        out.append((f"build_mlp-{s}", weights, s))
    return out


def diagnose_one(
    label: str,
    weights: list[np.ndarray],
    seed: int,
    k: int,
    flops: int,
    rm_s: float,
    batches: int,
) -> MlpRow:
    mses: list[float] = []
    ess_vals: list[float] = []
    wmax_vals: list[float] = []
    tert_vals: list[float] = []
    cond_vals: list[float] = []
    truth = truth_final(weights, seed)
    truth_var = float(np.var(truth))

    for b in range(batches):
        rng = np.random.default_rng(seed * 10_000 + b * 17)
        _, _, x_rad, u_rad = sample_radial_antithetic_n(rng, k, N_STRATA, alpha_iid=0.0)
        assert x_rad is not None and u_rad is not None
        w_half = radial_is_weights(u_rad, N_STRATA)
        w0_fold = fold_w0_from_u(u_rad, weights[0])
        y = forward_from_x(weights, x_rad, w0_fold)
        pred = weighted_mean_antithetic(y, w_half)
        mses.append(float(np.mean((pred - truth) ** 2)))
        ess_vals.append(ess_ratio(w_half))
        wmax_vals.append(float(w_half.max()))
        tert_vals.append(tertile_imbalance(u_rad))
        cond_vals.append(batch_cov_cond(u_rad))

    mse = float(np.mean(mses))
    util = (flops + _LAMBDA_FLOPS_PER_SEC * rm_s) / BUDGET
    return MlpRow(
        label=label,
        seed=seed,
        mse=mse,
        adj=adj_proxy(mse, flops, rm_s),
        util=util,
        ess_n=float(np.mean(ess_vals)),
        w_max=float(np.mean(wmax_vals)),
        tert_imb=float(np.mean(tert_vals)),
        cov_cond=float(np.mean(cond_vals)),
        w0_fro=float(np.linalg.norm(weights[0], ord="fro")),
        truth_var=truth_var,
    )


def corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if np.std(x) < 1e-30 or np.std(y) < 1e-30:
        return float("nan"), float("nan")
    return float(pearsonr(x, y)[0]), float(spearmanr(x, y)[0])


def print_block(title: str, rows: list[MlpRow], frac: float, k: int) -> None:
    adjs = np.array([r.adj for r in rows])
    p75 = float(np.percentile(adjs, 75))
    tail = [r for r in rows if r.adj >= p75]
    head = [r for r in rows if r.adj <= float(np.percentile(adjs, 25))]

    print("=" * 88)
    print(f"{title}  frac={frac:.3f}  k={k}  util≈{rows[0].util:.4f}  n={len(rows)}")
    print("=" * 88)
    print(
        f"adj mean={adjs.mean():.3e}  p25={np.percentile(adjs,25):.3e}  "
        f"p75={p75:.3e}  worst={adjs.max():.3e}  best={adjs.min():.3e}"
    )
    print(f"tail n={len(tail)} (adj≥p75)  head n={len(head)} (adj≤p25)\n")

    def mean_field(rs: list[MlpRow], attr: str) -> float:
        return float(np.mean([getattr(r, attr) for r in rs]))

    metrics = ["mse", "ess_n", "w_max", "tert_imb", "cov_cond", "w0_fro", "truth_var"]
    print(f"{'metric':>12} {'tail mean':>12} {'head mean':>12} {'tail/head':>10}")
    print("-" * 50)
    for m in metrics:
        t = mean_field(tail, m)
        h = mean_field(head, m)
        ratio = t / h if h else float("nan")
        print(f"{m:>12} {t:12.3e} {h:12.3e} {ratio:10.3f}x")

    print("\nCorrelations with adj (all MLPs):")
    for m in metrics:
        x = np.array([getattr(r, m) for r in rows])
        pr, sr = corr(adjs, x)
        print(f"  {m:>12}: pearson={pr:+.3f}  spearman={sr:+.3f}")

    worst = sorted(rows, key=lambda r: r.adj, reverse=True)[:8]
    best = sorted(rows, key=lambda r: r.adj)[:5]
    print("\nWorst 8 by adj:")
    print(f"{'label':>18} {'seed':>8} {'adj':>12} {'mse':>12} {'ess_n':>8} {'tert':>8} {'cond':>8}")
    for r in worst:
        print(
            f"{r.label:>18} {r.seed:8d} {r.adj:12.3e} {r.mse:12.3e} "
            f"{r.ess_n:8.3f} {r.tert_imb:8.3f} {r.cov_cond:8.1f}"
        )
    print("\nBest 5 by adj:")
    for r in best:
        print(
            f"{r.label:>18} {r.seed:8d} {r.adj:12.3e} {r.mse:12.3e} "
            f"{r.ess_n:8.3f} {r.tert_imb:8.3f} {r.cov_cond:8.1f}"
        )
    print()


def print_known_vs_median(rows: list[MlpRow], frac: float) -> None:
    """Compare dashboard-named seeds (build_mlp proxy) to cohort median."""
    by_seed = {r.seed: r for r in rows}
    named = [(n, s) for n, s in KNOWN_PUBLIC.items() if s in by_seed]
    if not named:
        return
    adjs = np.array([r.adj for r in rows])
    med = float(np.median(adjs))
    print("Known public names (build_mlp @ seed — weights may differ from HF public):")
    print(f"  cohort median adj={med:.3e}  n={len(rows)}  frac={frac:.3f}\n")
    print(f"{'name':>18} {'seed':>8} {'adj':>12} {'vs med':>8} {'truth_var':>12} {'cov_cond':>8}")
    for name, seed in sorted(named, key=lambda t: -by_seed[t[1]].adj):
        r = by_seed[seed]
        vs = r.adj / med if med else float("nan")
        print(
            f"{name:>18} {seed:8d} {r.adj:12.3e} {vs:8.2f}x "
            f"{r.truth_var:12.3e} {r.cov_cond:8.1f}"
        )
    print()


def main() -> None:
    p = argparse.ArgumentParser(description="Public-split tail diagnostics")
    p.add_argument("--dataset", type=str, default="", help="HF repo or local dataset dir")
    p.add_argument("--revision", type=str, default="v1-phase1")
    p.add_argument("--split", type=str, default="mini")
    p.add_argument("--n-mlps", type=int, default=50, help="first N rows when using dataset")
    p.add_argument("--seeds", type=int, default=50, help="build_mlp seeds 0..n-1 fallback")
    p.add_argument("--frac", type=float, nargs="+", default=[0.155, 0.100])
    p.add_argument("--batches", type=int, default=12)
    p.add_argument(
        "--known-only",
        action="store_true",
        help="Diagnose KNOWN_PUBLIC name→seed map only (build_mlp proxy weights).",
    )
    args = p.parse_args()
    batches = args.batches

    mlps = load_mlps(args)
    if args.known_only:
        mlps = []
        for name, seed in KNOWN_PUBLIC.items():
            mlp = build_mlp(WIDTH, DEPTH, seed)
            weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
            mlps.append((name, weights, seed))
    # Warmup for rm estimate
    k0 = sample_count(args.frac[0])
    t0 = time.perf_counter()
    for label, weights, seed in mlps[:3]:
        diagnose_one(label, weights, seed, k0, flops_for_k(k0), 0.0, batches)
    rm_per_mlp = (time.perf_counter() - t0) / 3.0

    for frac in args.frac:
        k = sample_count(frac)
        flops = flops_for_k(k)
        rows = [
            diagnose_one(label, weights, seed, k, flops, rm_per_mlp, batches)
            for label, weights, seed in mlps
        ]
        title = f"Dataset {args.dataset or 'build_mlp proxy'}"
        print_block(title, rows, frac, k)
        print_known_vs_median(rows, frac)

    if not args.dataset:
        print("Known public MLP name → estimator seed (from faker naming):")
        for name, s in KNOWN_PUBLIC.items():
            print(f"  {name}: {s}")
        print(
            "\nNote: build_mlp(seed) weights ≠ grader public weights for named MLPs.\n"
            "Re-run with --dataset aicrowd/arc-whestbench-public-2026 for exact names."
        )


if __name__ == "__main__":
    main()
