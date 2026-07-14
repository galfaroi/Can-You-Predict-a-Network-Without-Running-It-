"""PCA + 1D Gram-Charlier moment correction @ L31 (oracle gate first).

Post-forward estimator variant (does NOT modify ``estimator.py``):

  1. Same prod batch: radial IS + fold-whiten + antithetic (k samples total).
  2. Oracle (no split): PCA on batch h (post-ReLU) or z (pre-ReLU) → top-r Q.
  3. For each PC direction i: weighted moments of s_i = q_iᵀ z on main batch;
     Edgeworth/Gram-Charlier order 3–4 rectified-Gaussian closure for E[max(s,0)].
  4. Orthogonal complement: weighted mean(h) unchanged (production path).
  5. Reconstruct: μ̂ = Q a + (I − QQᵀ) μ̂_h.

Split variant (``--split``): pilot fraction fixes Q; main estimates moments only.

Validation mirrors ``diag_l31_pc_oracle.py`` rigor:
  ≥20 seeds, ≥15 paired batches/seed, same k as prod (pilot counted in budget).

Gate (oracle):
  - Promote only if mean MSE beats prod at FLOP parity AND wins on most seeds.
  - If oracle MSE gain <15–20% vs prod, CLOSED — skip honest split engineering.

Run:
  python scripts/exp_pca_moment_correction.py
  python scripts/exp_pca_moment_correction.py --quick
  python scripts/exp_pca_moment_correction.py --split --pilot-frac 0.10
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from estimator import _sample_count  # noqa: E402
from gate_radial_l0 import fold_w0_from_u  # noqa: E402
from qmc_helpers import _EIGH_FLOP_COEF, _LAMBDA_FLOPS_PER_SEC  # noqa: E402
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
N_STRATA = 3
RANKS = (3, 6)
PASS_RATIO = 0.85  # need ≥15% MSE win for oracle gate
WIN_BAND = 0.03
_CHI2_Q1 = float(chi2.ppf(1 / 3, WIDTH))
_CHI2_Q2 = float(chi2.ppf(2 / 3, WIDTH))

# Gram-Charlier grid (from diag_gc_estimator.py)
_XI = np.linspace(-14.0, 14.0, 6001)
_DXI = _XI[1] - _XI[0]
_PHI = np.exp(-0.5 * _XI * _XI) / math.sqrt(2.0 * math.pi)
_HE3 = _XI**3 - 3.0 * _XI
_HE4 = _XI**4 - 6.0 * _XI**2 + 3.0


class PcaSpace(str, Enum):
    H = "h"
    Z = "z"


@dataclass(frozen=True)
class Variant:
    name: str
    rank: int
    space: PcaSpace
    split: bool


def chi2_tertile_masks(r2: np.ndarray) -> list[np.ndarray]:
    return [r2 <= _CHI2_Q1, (r2 > _CHI2_Q1) & (r2 <= _CHI2_Q2), r2 > _CHI2_Q2]


def radial_is_weights(u: np.ndarray) -> np.ndarray:
    n = u.shape[0]
    r2 = np.sum(u * u, axis=1)
    w = np.zeros(n, dtype=np.float64)
    pi = 1.0 / N_STRATA
    for mask in chi2_tertile_masks(r2):
        nh = int(np.count_nonzero(mask))
        if nh > 0:
            w[mask] = pi * n / nh
    return w


def sample_radial_antithetic(rng: np.random.Generator, k: int) -> tuple[np.ndarray, np.ndarray]:
    n_pairs = k // 2
    base, rem = divmod(n_pairs, N_STRATA)
    blocks: list[np.ndarray] = []
    for s in range(N_STRATA):
        n_s = base + (1 if s < rem else 0)
        if n_s == 0:
            continue
        u_cdf = rng.uniform(s / N_STRATA, (s + 1) / N_STRATA, size=n_s)
        r2 = chi2.ppf(u_cdf, WIDTH)
        dirs = rng.standard_normal((n_s, WIDTH))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
        blocks.append(dirs * np.sqrt(r2)[:, None])
    u = np.vstack(blocks)
    rng.shuffle(u)
    x = np.vstack([u, -u])
    return x, u


def forward_l31_z_h(
    weights: list[np.ndarray],
    x: np.ndarray,
    w0_fold: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    h = np.maximum(x @ w0_fold, 0.0)
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    z = h @ weights[-1]
    h_out = np.maximum(z, 0.0)
    return z, h_out


def expand_weights(w_half: np.ndarray) -> np.ndarray:
    return np.concatenate([w_half, w_half])


def weighted_mean_rows(y: np.ndarray, w_half: np.ndarray) -> np.ndarray:
    w = expand_weights(w_half)
    return (y * w[:, None]).sum(0) / w.sum()


def weighted_moments_1d(s: np.ndarray, w_half: np.ndarray) -> tuple[float, float, float, float]:
    w = expand_weights(w_half)
    w = w / w.sum()
    mu = float(np.sum(w * s))
    d = s - mu
    var = float(np.sum(w * d * d))
    sd = math.sqrt(max(var, 1e-30))
    skew = float(np.sum(w * (d / sd) ** 3))
    exkurt = float(np.sum(w * (d / sd) ** 4) - 3.0)
    return mu, var, skew, exkurt


def relu_gc_scalar(mu: float, var: float, skew: float, exkurt: float) -> float:
    sigma = math.sqrt(max(var, 1e-30))
    alpha = mu / sigma
    corr = 1.0 + (skew / 6.0) * _HE3 + (exkurt / 24.0) * _HE4
    f = _PHI * corr
    relu = np.maximum(_XI + alpha, 0.0)
    return float(sigma * np.sum(relu * f) * _DXI)


def relu_gauss_scalar(mu: float, var: float) -> float:
    sigma = math.sqrt(max(var, 1e-30))
    alpha = mu / sigma
    pdf = math.exp(-0.5 * alpha * alpha) / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + math.erf(alpha / math.sqrt(2.0)))
    return mu * cdf + sigma * pdf


def weighted_pca_basis(
    data: np.ndarray,
    w_half: np.ndarray,
    rank: int,
) -> np.ndarray:
    w = expand_weights(w_half)
    w = w / w.sum()
    mu = (data * w[:, None]).sum(0)
    xc = data - mu
    cov = xc.T @ (w[:, None] * xc)
    _, evecs = np.linalg.eigh(cov)
    return evecs[:, ::-1][:, :rank]


def reconstruct_from_pc(
    Q: np.ndarray,
    a: np.ndarray,
    mean_h: np.ndarray,
) -> np.ndarray:
    """μ̂ = Q a + (I − QQᵀ) mean_h."""
    return Q @ a + mean_h - Q @ (Q.T @ mean_h)


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def flops_prod(k: int) -> int:
    from estimator import _WHITEN_FIXED_FLOPS, _cov_einsum_flops  # noqa: WPS433

    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def flops_pca_extra() -> int:
    return int(_EIGH_FLOP_COEF * WIDTH**3)


def flops_split(k_pilot: int, k_main: int) -> int:
    from estimator import _WHITEN_FIXED_FLOPS, _cov_einsum_flops  # noqa: WPS433

    # Pilot: full forward + cov for whiten; main: forward only (same fold from pilot u)
    return (
        _WHITEN_FIXED_FLOPS
        + _cov_einsum_flops(k_pilot, WIDTH)
        + k_pilot * per_sample_flops()
        + k_main * per_sample_flops()
        + flops_pca_extra()
    )


def adj_proxy(mse: float, flops: int, rm_s: float = 0.0) -> float:
    util = (flops + _LAMBDA_FLOPS_PER_SEC * rm_s) / BUDGET
    return mse * max(0.1, util)


def truth_final(weights: list[np.ndarray], seed: int, n_truth: int, chunk: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 9000)
    acc = np.zeros(WIDTH, dtype=np.float64)
    done = 0
    while done < n_truth:
        b = min(chunk, n_truth - done)
        x = rng.standard_normal((b, WIDTH))
        h = np.maximum(x @ weights[0], 0.0)
        for wt in weights[1:-1]:
            h = np.maximum(h @ wt, 0.0)
        acc += np.maximum(h @ weights[-1], 0.0).sum(0)
        done += b
    return acc / n_truth


def estimate_prod(weights: list[np.ndarray], k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    _, h = forward_l31_z_h(weights, x, w0_fold)
    return weighted_mean_rows(h, radial_is_weights(u))


def estimate_pca_mc_project(
    weights: list[np.ndarray],
    k: int,
    seed: int,
    *,
    rank: int,
    space: PcaSpace,
) -> np.ndarray:
    """Sanity: a_i = q_iᵀ μ̂_h ⇒ reconstruct == prod (orthogonal exactness)."""
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    z, h = forward_l31_z_h(weights, x, w0_fold)
    w_half = radial_is_weights(u)
    pca_data = h if space is PcaSpace.H else z
    Q = weighted_pca_basis(pca_data, w_half, rank)
    mean_h = weighted_mean_rows(h, w_half)
    return reconstruct_from_pc(Q, Q.T @ mean_h, mean_h)


def estimate_pca_gc(
    weights: list[np.ndarray],
    k: int,
    seed: int,
    *,
    rank: int,
    space: PcaSpace,
    split: bool,
    pilot_frac: float,
    use_gc: bool = True,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    z, h = forward_l31_z_h(weights, x, w0_fold)
    w_half = radial_is_weights(u)

    if split:
        n = u.shape[0]
        n_pilot = max(32, int(n * pilot_frac))
        n_pilot = min(n_pilot, n - 32)
        pilot_idx = np.arange(n_pilot)
        main_idx = np.arange(n_pilot, n)
        pilot_full = np.concatenate([pilot_idx, pilot_idx + n])
        main_full = np.concatenate([main_idx, main_idx + n])

        pca_data = h[pilot_full] if space is PcaSpace.H else z[pilot_full]
        w_pilot = w_half[pilot_idx]
        Q = weighted_pca_basis(pca_data, w_pilot, rank)

        z_main = z[main_full]
        h_main = h[main_full]
        w_main = w_half[main_idx]
        mean_h = weighted_mean_rows(h_main, w_main)
    else:
        pca_data = h if space is PcaSpace.H else z
        Q = weighted_pca_basis(pca_data, w_half, rank)
        z_main = z
        h_main = h
        w_main = w_half
        mean_h = weighted_mean_rows(h_main, w_main)

    a = np.empty(rank, dtype=np.float64)
    for i in range(rank):
        s = z_main @ Q[:, i]
        mu, var, skew, exkurt = weighted_moments_1d(s, w_main)
        if use_gc:
            a[i] = relu_gc_scalar(mu, var, skew, exkurt)
        else:
            a[i] = relu_gauss_scalar(mu, var)

    return reconstruct_from_pc(Q, a, mean_h)


def split_k_pair(k_total: int, pilot_frac: float) -> tuple[int, int]:
    """Even k_pilot + k_main = k_total within FLOP budget of prod @ k_total."""
    from estimator import _BUDGET_FRACTION, _WHITEN_FIXED_FLOPS, _cov_einsum_flops  # noqa: WPS433

    flop_budget = int(_BUDGET_FRACTION * BUDGET)
    ps = per_sample_flops()
    n_pairs = k_total // 2
    n_pilot_pairs = max(16, int(n_pairs * pilot_frac))
    n_pilot_pairs = min(n_pilot_pairs, n_pairs - 16)
    k_pilot = 2 * n_pilot_pairs
    k_main = k_total - k_pilot
    # Verify FLOP budget: adjust main down if pilot cov pushes over
    while flops_split(k_pilot, k_main) > flops_prod(k_total) and k_main > 32:
        k_main -= 2
    while flops_split(k_pilot, k_main) > flops_prod(k_total) and k_pilot > 32:
        k_pilot -= 2
        k_main = k_total - k_pilot
    return k_pilot, k_main


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--split", action="store_true", help="honest pilot/main split")
    p.add_argument("--pilot-frac", type=float, default=0.10)
    p.add_argument(
        "--quick",
        action="store_true",
        help="8 seeds, 12 batches, n_truth=60k",
    )
    return p.parse_args()


def variants_for(split: bool) -> list[Variant]:
    out: list[Variant] = [Variant("prod", 0, PcaSpace.H, split)]
    if not split:
        out.append(Variant("mc_project_h_r3", 3, PcaSpace.H, False))
    for r in RANKS:
        for sp in PcaSpace:
            tag = f"gc_oracle_{sp.value}_r{r}"
            if split:
                tag = f"gc_split_{sp.value}_r{r}"
            out.append(Variant(tag, r, sp, split))
    return out


def print_per_seed_summary(ratios: np.ndarray, seeds: list[int], cand: str, ref: str) -> None:
    wins = int(np.sum(ratios < 1.0 - WIN_BAND))
    losses = int(np.sum(ratios > 1.0 + WIN_BAND))
    ties = len(seeds) - wins - losses
    print(f"--- Per-seed {cand} / {ref} ---")
    print(
        f"  n={len(seeds)}  median={np.median(ratios):.3f}x  "
        f"p25={np.percentile(ratios, 25):.3f}x  p75={np.percentile(ratios, 75):.3f}x  "
        f"min={ratios.min():.3f}x  max={ratios.max():.3f}x"
    )
    print(f"  clear wins (<{1 - WIN_BAND:.2f}x): {wins}  ties: {ties}  clear losses: {losses}")


def main() -> None:
    args = parse_args()
    if args.quick:
        args.seeds = min(args.seeds, 8)
        args.batches = min(args.batches, 12)
        n_truth, chunk = 60_000, 4096
    else:
        n_truth, chunk = 100_000, 4096

    k = _sample_count(BUDGET, WIDTH, DEPTH)
    seeds = list(range(args.seed_offset, args.seed_offset + args.seeds))
    arms = variants_for(args.split)
    f_prod = flops_prod(k)
    f_gc = f_prod + flops_pca_extra()

    mode = "split" if args.split else "oracle"
    print("=" * 88)
    print(f"L31 PCA + Gram-Charlier moment correction ({mode})")
    print("=" * 88)
    print(
        f"k={k}  F_prod={f_prod / BUDGET:.4f}  F_gc≈{f_gc / BUDGET:.4f}  "
        f"seeds={len(seeds)}  batches={args.batches}  n_truth={n_truth}"
    )
    if args.split:
        k_p, k_m = split_k_pair(k, args.pilot_frac)
        print(
            f"  split: pilot_frac={args.pilot_frac} → k_pilot={k_p} k_main={k_m} "
            f"(F_split={flops_split(k_p, k_m) / BUDGET:.4f})"
        )
    print()

    truths: dict[int, tuple[list[np.ndarray], np.ndarray]] = {}
    for s in seeds:
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = (w, truth_final(w, s, n_truth, chunk))

    mses: dict[str, list[float]] = {v.name: [] for v in arms}
    per_seed: dict[str, list[float]] = {v.name: [] for v in arms if v.name != "prod"}

    t0 = time.perf_counter()
    n_calls = len(seeds) * args.batches * len(arms)
    for si, s in enumerate(seeds):
        print(f"seed {s} ({si + 1}/{len(seeds)})...", flush=True)
        w, tr = truths[s]
        seed_mse: dict[str, list[float]] = {v.name: [] for v in arms}
        for b in range(args.batches):
            batch_seed = s * 10_000 + b * 17
            mu_prod = estimate_prod(w, k, batch_seed)
            m_prod = float(np.mean((mu_prod - tr) ** 2))
            mses["prod"].append(m_prod)
            seed_mse["prod"].append(m_prod)

            for v in arms:
                if v.name == "prod":
                    continue
                if v.name == "mc_project_h_r3":
                    mu = estimate_pca_mc_project(
                        w, k, batch_seed, rank=v.rank, space=v.space
                    )
                    max_delta = float(np.max(np.abs(mu - mu_prod)))
                    if max_delta > 1e-5 * max(float(np.max(np.abs(mu_prod))), 1.0):
                        raise RuntimeError(
                            f"mc_project != prod max_delta={max_delta:.3e} seed={s} batch={b}"
                        )
                else:
                    mu = estimate_pca_gc(
                    w,
                    k,
                    batch_seed,
                    rank=v.rank,
                    space=v.space,
                        split=v.split,
                        pilot_frac=args.pilot_frac,
                    )
                m = float(np.mean((mu - tr) ** 2))
                mses[v.name].append(m)
                seed_mse[v.name].append(m)

        r_prod = float(np.mean(seed_mse["prod"]))
        for v in arms:
            if v.name == "prod":
                continue
            per_seed[v.name].append(float(np.mean(seed_mse[v.name])) / r_prod if r_prod else float("nan"))

    elapsed = time.perf_counter() - t0
    rm_per_call = elapsed / max(n_calls, 1)

    ref = "prod"
    ref_mse = float(np.mean(mses[ref]))
    ref_adj = adj_proxy(ref_mse, f_prod, rm_per_call)

    print("\n" + "=" * 88)
    print("Aggregate (mean over all seed×batch runs)")
    print("=" * 88)
    print(f"{'method':>22} {'mean MSE':>12} {'vs prod':>9} {'worst seed':>11} {'adj*':>12} {'adj/prod':>9}")
    print("-" * 88)

    rows: list[tuple[str, float, float, float, float]] = []
    for v in arms:
        mu = float(np.mean(mses[v.name]))
        ratio = mu / ref_mse
        flops = f_gc if v.name != "prod" else f_prod
        adj = adj_proxy(mu, flops, rm_per_call)
        worst = float(np.max(per_seed[v.name])) if v.name in per_seed else ratio
        rows.append((v.name, mu, ratio, adj / ref_adj, worst))
        print(
            f"{v.name:>22} {mu:12.3e} {ratio:9.3f}x {worst:11.3f}x "
            f"{adj:12.3e} {adj / ref_adj:9.3f}x"
        )
    print("* adj_proxy: analytic F; PCA eigh charged for GC arms only.\n")

    for v in arms:
        if v.name == "prod":
            continue
        print_per_seed_summary(np.array(per_seed[v.name]), seeds, v.name, ref)
        print()

    print("=" * 88)
    print("VERDICT")
    print("=" * 88)
    best_oracle = min(
        (
            (name, ratio, adj_r)
            for name, _, ratio, adj_r, _ in rows
            if name.startswith("gc_oracle") or name.startswith("gc_split")
        ),
        key=lambda t: t[1],
    )
    name, ratio, adj_r = best_oracle
    mse_improve = (1.0 - ratio) * 100.0
    if ratio <= PASS_RATIO and adj_r <= PASS_RATIO:
        print(
            f"  OPEN — best oracle {name}: MSE {ratio:.3f}x ({mse_improve:.1f}% win), "
            f"adj {adj_r:.3f}x. Worth honest split implementation."
        )
    elif ratio <= PASS_RATIO:
        print(
            f"  MARGINAL — {name} MSE {ratio:.3f}x ({mse_improve:.1f}% win) but "
            f"adj {adj_r:.3f}x fails FLOP parity."
        )
    else:
        print(
            f"  CLOSED — best oracle {name}: MSE {ratio:.3f}x "
            f"({mse_improve:.1f}% change; need ≥15% win). "
            "Do not invest in split engineering."
        )


if __name__ == "__main__":
    main()
