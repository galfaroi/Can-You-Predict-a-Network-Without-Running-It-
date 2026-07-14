"""Single-step Rao–Blackwell @ penultimate hidden (L30) vs radial_is_3.

Forward: prod radial IS + fold-whiten (same as ``estimator.py``).
Post-process on batch pairs ``(h_30, y)``:

  radial_is_3     — weighted mean of raw ``y`` (baseline)
  rb_l30_linear   — LS ``y ~ h_30`` (bias + linear), weighted mean of ``ŷ``
  rb_l30_rank3    — LS ``y ~ top-3 PCA(h_30)`` in batch, weighted mean of ``ŷ``

``h_30`` = activations after ``weights[1]..weights[30]`` (before final layer).

Optional ``--pilot-frac F``: fit regression on first F of half-batch only, apply to all.

Run: python scripts/gate_rao_blackwell_l30.py --seeds 50
"""

from __future__ import annotations

import argparse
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
from gate_radial_l0 import fold_w0_from_u, sample_radial_antithetic  # noqa: E402
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC  # noqa: E402
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
BATCHES = 12
N_TRUTH = 60_000
CHUNK = 4096
N_STRATA = 3
PASS_RATIO = 0.97
WIN_BAND = 0.03
_CHI2_Q1 = float(chi2.ppf(1 / 3, WIDTH))
_CHI2_Q2 = float(chi2.ppf(2 / 3, WIDTH))


class RBMode(str, Enum):
    BASELINE = "baseline"
    LINEAR = "linear"
    RANK3 = "rank3"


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


def forward_h30_y(
    weights: list[np.ndarray],
    x: np.ndarray,
    w0_fold: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    h = np.maximum(x @ w0_fold, 0.0)
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    z = h @ weights[-1]
    y = np.maximum(z, 0.0)
    return h, y


def weighted_lstsq_predict(
    h: np.ndarray,
    y: np.ndarray,
    w_half: np.ndarray,
    *,
    rank: int | None,
    pilot_frac: float,
) -> np.ndarray:
    """In-sample or pilot-fit LS; returns per-row ``ŷ`` (same shape as ``y``)."""
    n = h.shape[0] // 2
    w_full = np.concatenate([w_half, w_half])
    sw = np.sqrt(np.maximum(w_full, 1e-12))

    if pilot_frac > 0.0:
        n_pilot = max(8, int(n * pilot_frac))
        n_pilot = min(n_pilot, n - 4)
        fit_idx = np.arange(n_pilot)
        fit_idx = np.concatenate([fit_idx, fit_idx + n])
    else:
        fit_idx = np.arange(h.shape[0])

    h_fit = h[fit_idx]
    y_fit = y[fit_idx]
    sw_fit = sw[fit_idx]

    if rank is not None:
        h_center = h_fit - h_fit.mean(0, keepdims=True)
        _, _, vt = np.linalg.svd(h_center, full_matrices=False)
        basis = vt[:rank].T
        z_fit = h_center @ basis
        z_all = (h - h_fit.mean(0)) @ basis
        design_fit = np.hstack([z_fit, np.ones((z_fit.shape[0], 1))])
        design_all = np.hstack([z_all, np.ones((z_all.shape[0], 1))])
    else:
        design_fit = np.hstack([h_fit, np.ones((h_fit.shape[0], 1))])
        design_all = np.hstack([h, np.ones((h.shape[0], 1))])

    design_w = design_fit * sw_fit[:, None]
    y_w = y_fit * sw_fit[:, None]
    coef, _, _, _ = np.linalg.lstsq(design_w, y_w, rcond=None)
    return design_all @ coef


def weighted_mean_antithetic(y: np.ndarray, w_half: np.ndarray) -> np.ndarray:
    w_full = np.concatenate([w_half, w_half])
    return (y * w_full[:, None]).sum(0) / w_full.sum()


def flops_for_k(k: int) -> int:
    from estimator import _WHITEN_FIXED_FLOPS, _cov_einsum_flops  # noqa: E402

    per_sample = DEPTH * (2 * WIDTH * WIDTH + WIDTH)
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * per_sample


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


@dataclass
class RunStats:
    pred: np.ndarray


def estimate(
    weights: list[np.ndarray],
    k: int,
    seed: int,
    mode: RBMode,
    pilot_frac: float,
) -> RunStats:
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    h30, y = forward_h30_y(weights, x, w0_fold)
    w_half = radial_is_weights(u)

    if mode is RBMode.BASELINE:
        return RunStats(weighted_mean_antithetic(y, w_half))

    rank = 3 if mode is RBMode.RANK3 else None
    y_hat = weighted_lstsq_predict(h30, y, w_half, rank=rank, pilot_frac=pilot_frac)
    return RunStats(weighted_mean_antithetic(y_hat, w_half))


def print_per_seed_summary(
    ratios: np.ndarray,
    seeds: list[int],
    ref_name: str,
    cand_name: str,
) -> None:
    wins = int(np.sum(ratios < 1.0 - WIN_BAND))
    losses = int(np.sum(ratios > 1.0 + WIN_BAND))
    ties = len(seeds) - wins - losses
    print(f"--- Per-seed {cand_name} / {ref_name} ---")
    print(
        f"  n={len(seeds)}  median={np.median(ratios):.3f}x  "
        f"p25={np.percentile(ratios, 25):.3f}x  p75={np.percentile(ratios, 75):.3f}x  "
        f"min={ratios.min():.3f}x  max={ratios.max():.3f}x"
    )
    print(f"  clear wins (<{1 - WIN_BAND:.2f}x): {wins}  ties: {ties}  clear losses: {losses}")
    best_s = int(seeds[int(np.argmin(ratios))])
    worst_s = int(seeds[int(np.argmax(ratios))])
    print(f"  best seed: {best_s} ({ratios.min():.3f}x)  worst: {worst_s} ({ratios.max():.3f}x)\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rao–Blackwell L30 gate vs radial_is_3")
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument(
        "--pilot-frac",
        type=float,
        default=0.0,
        help="fit LS on first fraction of half-batch only (0 = in-sample)",
    )
    args = parser.parse_args()
    seeds = list(range(args.seeds))

    k = _sample_count(BUDGET, WIDTH, DEPTH)
    f_k = flops_for_k(k)

    arms: list[tuple[str, RBMode]] = [
        ("radial_is_3", RBMode.BASELINE),
        ("rb_l30_linear", RBMode.LINEAR),
        ("rb_l30_rank3", RBMode.RANK3),
    ]

    print("=" * 78)
    print("Rao–Blackwell @ penultimate hidden (L30) vs radial_is_3")
    print("=" * 78)
    print(
        f"k={k}  F/B={f_k / BUDGET:.4f}  seeds={len(seeds)}  batches={BATCHES}  "
        f"pilot_frac={args.pilot_frac}"
    )
    print()

    truths: dict[int, tuple[list[np.ndarray], np.ndarray]] = {}
    for s in seeds:
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = (w, truth_final(w, s))

    mses: dict[str, list[float]] = {name: [] for name, _ in arms}
    per_seed: dict[str, list[float]] = {name: [] for name, _ in arms if name != "radial_is_3"}

    t0 = time.perf_counter()
    for s in seeds:
        w, tr = truths[s]
        seed_mse: dict[str, list[float]] = {name: [] for name, _ in arms}
        for b in range(BATCHES):
            batch_seed = s * 10_000 + b * 17
            for name, mode in arms:
                pred = estimate(w, k, batch_seed, mode, args.pilot_frac).pred
                mse = float(np.mean((pred - tr) ** 2))
                mses[name].append(mse)
                seed_mse[name].append(mse)
        r3 = float(np.mean(seed_mse["radial_is_3"]))
        for name in per_seed:
            per_seed[name].append(float(np.mean(seed_mse[name])) / r3 if r3 else float("nan"))
    elapsed = time.perf_counter() - t0
    rm_per_call = elapsed / (len(seeds) * BATCHES * len(arms))

    ref = "radial_is_3"
    ref_mse = float(np.mean(mses[ref]))
    ref_adj = adj_proxy(ref_mse, f_k, rm_per_call)

    print(f"{'method':>16} {'MSE':>12} {'vs is_3':>9} {'adj*':>12} {'adj/is_3':>9}")
    print("-" * 68)
    rows: list[tuple[str, float, float, float]] = []
    for name, _ in arms:
        mu = float(np.mean(mses[name]))
        adj = adj_proxy(mu, f_k, rm_per_call)
        ratio = mu / ref_mse
        rows.append((name, mu, ratio, adj / ref_adj))
        print(
            f"{name:>16} {mu:12.3e} {ratio:9.3f}x {adj:12.3e} {adj / ref_adj:9.3f}x"
        )
    print("* adj_proxy: same analytic F (LS post-process not charged).\n")

    for name in per_seed:
        print_per_seed_summary(np.array(per_seed[name]), seeds, ref, name)

    print("=" * 78)
    print("VERDICT")
    print("=" * 78)
    for name, _, ratio, adj_r in rows:
        if name == ref:
            continue
        if adj_r < PASS_RATIO:
            tag = "PASS"
        elif adj_r > 1.0 / PASS_RATIO:
            tag = "CLOSED"
        else:
            tag = "MARGINAL"
        print(f"  {tag} — {name}: adj {adj_r:.3f}x vs radial_is_3 (MSE {ratio:.3f}x)")


if __name__ == "__main__":
    main()
