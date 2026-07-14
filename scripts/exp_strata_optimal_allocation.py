"""Neyman optimal stratum allocation for L0 radial IS (Mejora 1 gate).

Honest pilot @ fixed total forward budget K_TOTAL=9600:
  - Pilot K_PILOT=1000: balanced radial tertiles → estimate σ_h per stratum.
  - Main K_MAIN=8600: sample with pair counts n_h ∝ p_h σ_h (Neyman).
  - Main fold-whitens from its own u_half; pilot never enters the aggregate.

Compare vs production radial IS @ K_TOTAL=9600 (all samples balanced, no pilot).

Reuses ``estimator.py``: ``_sample_radial_antithetic``, ``_tertile_masks``,
``_radial_is_weights``, ``_weighted_mean_antithetic``, ``_whiten_fold``.

Run:
  python scripts/exp_strata_optimal_allocation.py
  python scripts/exp_strata_optimal_allocation.py --quick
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
sys.path.insert(0, str(ROOT))

from estimator import (  # noqa: E402
    _N_STRATA,
    _batch_gram,
    _chi2_ppf,
    _radial_is_weights,
    _sample_radial_antithetic,
    _tertile_masks,
    _weighted_mean_antithetic,
    _whiten_fold,
)
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
K_TOTAL = 9600
K_PILOT = 1000
K_MAIN = K_TOTAL - K_PILOT
N_TRUTH = 100_000
CHUNK = 20_000
STRAT_PI = np.array([1.0 / 3.0] * _N_STRATA, dtype=np.float64)
PASS_MSE_RATIO = 0.98  # ≥2% MSE win
WIN_BAND = 0.03
MIN_PAIRS = 2  # force ≥2 pairs per stratum when feasible


def even_k(k: int) -> int:
    k = int(k)
    return k - (k & 1)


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


def to_fnp_weights(weights: list[np.ndarray]) -> list[fnp.ndarray]:
    return [fnp.asarray(w, dtype=fnp.float32) for w in weights]


def forward_final_y(
    wf: list[fnp.ndarray],
    x: fnp.ndarray,
) -> fnp.ndarray:
    h = _whiten_fold(x, wf[0])
    for w in wf[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
    return fnp.maximum(h @ wf[-1], 0.0)


def w0_folded_from_u_half(u_half: fnp.ndarray, w0: fnp.ndarray) -> fnp.ndarray:
    """Fold-Cholesky whitening from ``u_half`` only (no pilot in Σ̂)."""
    cov = _batch_gram(u_half)
    jitter = fnp.eye(w0.shape[0], dtype=fnp.float32) * fnp.float32(1e-6)
    L = fnp.linalg.cholesky(cov + jitter)
    return fnp.linalg.solve(L.T, w0)


def forward_final_y_folded(
    wf: list[fnp.ndarray],
    x: fnp.ndarray,
    w0_folded: fnp.ndarray,
) -> fnp.ndarray:
    h = fnp.maximum(x @ w0_folded, 0.0)
    for w in wf[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
    return fnp.maximum(h @ wf[-1], 0.0)


def pair_scalar_mean_y(y: fnp.ndarray) -> np.ndarray:
    """Scalar f(y) per antithetic pair: mean of 256 final ReLU coords."""
    n = y.shape[0] // 2
    return np.asarray(fnp.mean(y[:n] + y[n:], axis=1), dtype=np.float64)


def _sample_radial_stratified(
    rng: fnp.random.Generator,
    pair_counts: np.ndarray,
    width: int,
) -> fnp.ndarray:
    """Radial antithetic batch with ``pair_counts[h]`` pairs in stratum h."""
    inv = fnp.float32(1.0 / fnp.float32(_N_STRATA))
    blocks: list[fnp.ndarray] = []
    for s, n_s in enumerate(pair_counts):
        n_s = int(n_s)
        if n_s <= 0:
            continue
        lo = fnp.float32(s) * inv
        hi = fnp.float32(s + 1) * inv
        u_cdf = rng.uniform(lo, hi, size=n_s).astype(fnp.float32)
        r2 = _chi2_ppf(u_cdf, width)
        dirs = rng.standard_normal((n_s, width), dtype=fnp.float32)
        norms = fnp.sqrt(fnp.sum(dirs * dirs, axis=1, keepdims=True) + fnp.float32(1e-12))
        blocks.append(dirs / norms * fnp.sqrt(r2)[:, None])
    u = fnp.concatenate(blocks, axis=0)
    u = u[rng.permutation(int(u.shape[0]))]
    return fnp.concatenate([u, -u], axis=0)


def pilot_sigmas(y: fnp.ndarray, u_half: fnp.ndarray) -> np.ndarray:
    """σ_h = std(scalar f(y)) within tertile h of u_half (production masks)."""
    r2 = fnp.sum(u_half * u_half, axis=1)
    scalars = pair_scalar_mean_y(y)
    masks = _tertile_masks(r2)
    sigmas = np.zeros(_N_STRATA, dtype=np.float64)
    for h, mask in enumerate(masks):
        m = np.asarray(mask, dtype=bool)
        vals = scalars[m]
        if vals.size >= 2:
            sigmas[h] = float(np.std(vals, ddof=1))
        elif vals.size == 1:
            sigmas[h] = float(np.abs(vals[0]))
        else:
            sigmas[h] = 0.0
    return np.maximum(sigmas, 1e-12)


def neyman_pair_counts(sigmas: np.ndarray, n_pairs: int) -> np.ndarray:
    """Neyman: n_h pairs ∝ p_h σ_h, sum = n_pairs, each ≥ MIN_PAIRS when feasible."""
    w = STRAT_PI * np.maximum(sigmas, 1e-12)
    w /= w.sum()
    raw = w * n_pairs
    counts = np.floor(raw).astype(int)
    remainder = n_pairs - int(counts.sum())
    frac = raw - counts
    for _ in range(max(0, remainder)):
        j = int(np.argmax(frac))
        counts[j] += 1
        frac[j] = -1.0
    # Minimum pairs per stratum
    if n_pairs >= _N_STRATA * MIN_PAIRS:
        for _ in range(_N_STRATA * n_pairs):
            if counts.min() >= MIN_PAIRS:
                break
            donor = int(np.argmax(counts))
            if counts[donor] <= MIN_PAIRS:
                break
            recv = int(np.argmin(counts))
            if counts[recv] >= MIN_PAIRS:
                break
            counts[donor] -= 1
            counts[recv] += 1
    assert int(counts.sum()) == n_pairs, (counts, n_pairs)
    return counts


def ess_from_weights(w_half: fnp.ndarray) -> float:
    w = np.asarray(w_half, dtype=np.float64)
    s = float(w.sum())
    if s <= 0:
        return 0.0
    return (s * s) / float(np.sum(w * w))


@dataclass
class RunStats:
    pred: np.ndarray
    ess: float
    sigmas: np.ndarray | None = None
    pair_counts: np.ndarray | None = None


def estimate_prod_balanced(wf: list[fnp.ndarray], seed: int) -> RunStats:
    rng = fnp.random.default_rng(seed)
    x = _sample_radial_antithetic(rng, K_TOTAL, WIDTH)
    y = forward_final_y(wf, x)
    u_half = x[: K_TOTAL // 2]
    w_half = _radial_is_weights(u_half)
    pred = np.asarray(_weighted_mean_antithetic(y, w_half), dtype=np.float64)
    return RunStats(pred, ess_from_weights(w_half))


def estimate_pilot_only(wf: list[fnp.ndarray], seed: int) -> RunStats:
    """Prod path @ K_PILOT only — same pipeline, smaller batch / noisier Σ̂."""
    rng = fnp.random.default_rng(seed)
    x = _sample_radial_antithetic(rng, K_PILOT, WIDTH)
    y = forward_final_y(wf, x)
    u_half = x[: K_PILOT // 2]
    w_half = _radial_is_weights(u_half)
    pred = np.asarray(_weighted_mean_antithetic(y, w_half), dtype=np.float64)
    return RunStats(pred, ess_from_weights(w_half))


def estimate_split_balanced(wf: list[fnp.ndarray], seed: int) -> RunStats:
    """Honest split: discard balanced pilot, main @ K_MAIN (no Neyman reallocation)."""
    rng = fnp.random.default_rng(seed)
    _ = _sample_radial_antithetic(rng, K_PILOT, WIDTH)  # pilot tax, not in aggregate
    x_m = _sample_radial_antithetic(rng, K_MAIN, WIDTH)
    y_m = forward_final_y(wf, x_m)
    u_half = x_m[: K_MAIN // 2]
    w_half = _radial_is_weights(u_half)
    pred = np.asarray(_weighted_mean_antithetic(y_m, w_half), dtype=np.float64)
    return RunStats(pred, ess_from_weights(w_half))


def estimate_neyman(wf: list[fnp.ndarray], seed: int) -> RunStats:
    rng = fnp.random.default_rng(seed)

    # --- pilot: balanced K_PILOT, not in aggregate ---
    x_p = _sample_radial_antithetic(rng, K_PILOT, WIDTH)
    y_p = forward_final_y(wf, x_p)
    u_p = x_p[: K_PILOT // 2]
    sigmas = pilot_sigmas(y_p, u_p)

    # --- main: Neyman allocation on K_MAIN ---
    n_pairs = K_MAIN // 2
    counts = neyman_pair_counts(sigmas, n_pairs)
    x_m = _sample_radial_stratified(rng, counts, WIDTH)
    y_m = forward_final_y(wf, x_m)
    u_half = x_m[: K_MAIN // 2]
    w_half = _radial_is_weights(u_half)
    pred = np.asarray(_weighted_mean_antithetic(y_m, w_half), dtype=np.float64)
    return RunStats(pred, ess_from_weights(w_half), sigmas=sigmas, pair_counts=counts)


def estimate_split_fullbatch_whiten(wf: list[fnp.ndarray], seed: int) -> RunStats:
    """Σ̂ from pilot+main u_half (4800 pairs, prod-like); aggregate main @ K_MAIN only."""
    rng = fnp.random.default_rng(seed)
    x_p = _sample_radial_antithetic(rng, K_PILOT, WIDTH)
    x_m = _sample_radial_antithetic(rng, K_MAIN, WIDTH)
    u_half = fnp.concatenate([x_p[: K_PILOT // 2], x_m[: K_MAIN // 2]], axis=0)
    w0_f = w0_folded_from_u_half(u_half, wf[0])
    y_m = forward_final_y_folded(wf, x_m, w0_f)
    u_m = x_m[: K_MAIN // 2]
    w_half = _radial_is_weights(u_m)
    pred = np.asarray(_weighted_mean_antithetic(y_m, w_half), dtype=np.float64)
    return RunStats(pred, ess_from_weights(w_half))


def estimate_neyman_main_whiten(wf: list[fnp.ndarray], seed: int) -> RunStats:
    """σ_h: pilot y under Σ̂(main); aggregate: Neyman main with its own Σ̂ (rest of k)."""
    rng = fnp.random.default_rng(seed)
    x_p = _sample_radial_antithetic(rng, K_PILOT, WIDTH)
    u_p = x_p[: K_PILOT // 2]

    # Pass A: balanced main → Σ̂ from rest of k only → σ_h on pilot (no pilot in Gram)
    x_m_bal = _sample_radial_antithetic(rng, K_MAIN, WIDTH)
    u_bal = x_m_bal[: K_MAIN // 2]
    w0_bal = w0_folded_from_u_half(u_bal, wf[0])
    y_p = forward_final_y_folded(wf, x_p, w0_bal)
    sigmas = pilot_sigmas(y_p, u_p)
    counts = neyman_pair_counts(sigmas, K_MAIN // 2)

    # Pass B: Neyman main → fresh Σ̂ from rest of k → aggregate
    x_m = _sample_radial_stratified(rng, counts, WIDTH)
    u_m = x_m[: K_MAIN // 2]
    w0_m = w0_folded_from_u_half(u_m, wf[0])
    y_m = forward_final_y_folded(wf, x_m, w0_m)
    w_half = _radial_is_weights(u_m)
    pred = np.asarray(_weighted_mean_antithetic(y_m, w_half), dtype=np.float64)
    return RunStats(pred, ess_from_weights(w_half), sigmas=sigmas, pair_counts=counts)


def estimate_neyman_fullbatch_whiten(wf: list[fnp.ndarray], seed: int) -> RunStats:
    """σ_h under Σ̂(pilot+main u); Neyman main aggregate with same full-batch Σ̂."""
    rng = fnp.random.default_rng(seed)
    x_p = _sample_radial_antithetic(rng, K_PILOT, WIDTH)
    u_p = x_p[: K_PILOT // 2]
    x_m_bal = _sample_radial_antithetic(rng, K_MAIN, WIDTH)
    u_bal = x_m_bal[: K_MAIN // 2]
    u_full = fnp.concatenate([u_p, u_bal], axis=0)
    w0_full = w0_folded_from_u_half(u_full, wf[0])
    y_p = forward_final_y_folded(wf, x_p, w0_full)
    sigmas = pilot_sigmas(y_p, u_p)
    counts = neyman_pair_counts(sigmas, K_MAIN // 2)

    x_m = _sample_radial_stratified(rng, counts, WIDTH)
    u_m = x_m[: K_MAIN // 2]
    u_full2 = fnp.concatenate([u_p, u_m], axis=0)
    w0_full2 = w0_folded_from_u_half(u_full2, wf[0])
    y_m = forward_final_y_folded(wf, x_m, w0_full2)
    w_half = _radial_is_weights(u_m)
    pred = np.asarray(_weighted_mean_antithetic(y_m, w_half), dtype=np.float64)
    return RunStats(pred, ess_from_weights(w_half), sigmas=sigmas, pair_counts=counts)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="2 seeds, 2 batches")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--batches", type=int, default=20)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        seeds = list(range(2))
        batches = 2
    else:
        seeds = list(range(args.seeds))
        batches = args.batches

    print("=" * 78)
    print("Mejora 1 — Neyman stratum allocation (L0 radial IS)")
    print("=" * 78)
    print(
        f"K_TOTAL={K_TOTAL}  K_PILOT={K_PILOT}  K_MAIN={K_MAIN}  "
        f"σ scalar = mean(final ReLU coords, antithetic pair)"
    )
    print(f"seeds={len(seeds)}  batches={batches}  n_truth={N_TRUTH}\n")

    truths: dict[int, np.ndarray] = {}
    wf_cache: dict[int, list[fnp.ndarray]] = {}
    for s in seeds:
        w = [np.asarray(x, dtype=np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = truth_final(w, s)
        wf_cache[s] = to_fnp_weights(w)

    mse_prod: list[float] = []
    mse_pilot: list[float] = []
    mse_split: list[float] = []
    mse_split_fb: list[float] = []
    mse_neyman: list[float] = []
    mse_neyman_mw: list[float] = []
    mse_neyman_fb: list[float] = []
    ess_neyman: list[float] = []
    ess_split: list[float] = []
    sigma_accum = np.zeros(_N_STRATA, dtype=np.float64)
    per_seed_ratio: list[float] = []

    t0 = time.perf_counter()
    for s in seeds:
        wf = wf_cache[s]
        tr = truths[s]
        sp: list[float] = []
        sn: list[float] = []
        batch_sigmas: list[np.ndarray] = []
        for b in range(batches):
            batch_seed = s * 10_000 + b * 17
            st_p = estimate_prod_balanced(wf, batch_seed)
            st_pi = estimate_pilot_only(wf, batch_seed)
            st_s = estimate_split_balanced(wf, batch_seed)
            st_sfb = estimate_split_fullbatch_whiten(wf, batch_seed)
            st_n = estimate_neyman(wf, batch_seed)
            st_nmw = estimate_neyman_main_whiten(wf, batch_seed)
            st_nfb = estimate_neyman_fullbatch_whiten(wf, batch_seed)
            mp = float(np.mean((st_p.pred - tr) ** 2))
            mpi = float(np.mean((st_pi.pred - tr) ** 2))
            ms = float(np.mean((st_s.pred - tr) ** 2))
            msfb = float(np.mean((st_sfb.pred - tr) ** 2))
            mn = float(np.mean((st_n.pred - tr) ** 2))
            mnmw = float(np.mean((st_nmw.pred - tr) ** 2))
            mnfb = float(np.mean((st_nfb.pred - tr) ** 2))
            mse_prod.append(mp)
            mse_pilot.append(mpi)
            mse_split.append(ms)
            mse_split_fb.append(msfb)
            mse_neyman.append(mn)
            mse_neyman_mw.append(mnmw)
            mse_neyman_fb.append(mnfb)
            ess_neyman.append(st_n.ess)
            ess_split.append(st_s.ess)
            sp.append(mp)
            sn.append(mn)
            if st_n.sigmas is not None:
                batch_sigmas.append(st_n.sigmas)
        rp = float(np.mean(sp))
        rn = float(np.mean(sn))
        per_seed_ratio.append(rn / rp if rp else float("nan"))
        if batch_sigmas:
            sigma_accum += np.mean(batch_sigmas, axis=0)

    elapsed = time.perf_counter() - t0

    ref_mse = float(np.mean(mse_prod))
    pilot_mse = float(np.mean(mse_pilot))
    split_mse = float(np.mean(mse_split))
    split_fb_mse = float(np.mean(mse_split_fb))
    ney_mse = float(np.mean(mse_neyman))
    ney_mw_mse = float(np.mean(mse_neyman_mw))
    ney_fb_mse = float(np.mean(mse_neyman_fb))
    ratio = ney_mse / ref_mse
    pilot_ratio = pilot_mse / ref_mse
    split_ratio = split_mse / ref_mse
    split_fb_ratio = split_fb_mse / ref_mse
    ney_mw_ratio = ney_mw_mse / ref_mse
    ney_fb_ratio = ney_fb_mse / ref_mse
    worst_prod = float(np.max(mse_prod))
    worst_pilot = float(np.max(mse_pilot))
    worst_split = float(np.max(mse_split))
    worst_split_fb = float(np.max(mse_split_fb))
    worst_neyman = float(np.max(mse_neyman))
    worst_neyman_mw = float(np.max(mse_neyman_mw))
    worst_neyman_fb = float(np.max(mse_neyman_fb))
    ess_mean = float(np.mean(ess_neyman))
    ess_min = float(np.min(ess_neyman))
    ess_split_mean = float(np.mean(ess_split))
    sigma_mean = sigma_accum / max(len(seeds), 1)

    ratios = np.array(per_seed_ratio, dtype=np.float64)
    wins = int(np.sum(ratios < 1.0 - WIN_BAND))
    losses = int(np.sum(ratios > 1.0 + WIN_BAND))
    ties = len(seeds) - wins - losses
    win_frac = wins / max(len(seeds), 1)

    print(f"{'method':>22} {'mean MSE':>12} {'worst MSE':>12} {'vs prod':>9}")
    print("-" * 60)
    print(f"{'prod_balanced':>22} {ref_mse:12.3e} {worst_prod:12.3e} {'1.000x':>9}")
    print(f"{'pilot_only':>22} {pilot_mse:12.3e} {worst_pilot:12.3e} {pilot_ratio:9.3f}x")
    print(f"{'split_balanced':>22} {split_mse:12.3e} {worst_split:12.3e} {split_ratio:9.3f}x")
    print(
        f"{'split_fullbatch_w':>22} {split_fb_mse:12.3e} {worst_split_fb:12.3e} "
        f"{split_fb_ratio:9.3f}x"
    )
    print(f"{'neyman_pilot_w':>22} {ney_mse:12.3e} {worst_neyman:12.3e} {ratio:9.3f}x")
    print(
        f"{'neyman_main_w':>22} {ney_mw_mse:12.3e} {worst_neyman_mw:12.3e} "
        f"{ney_mw_ratio:9.3f}x"
    )
    print(
        f"{'neyman_fullbatch_w':>22} {ney_fb_mse:12.3e} {worst_neyman_fb:12.3e} "
        f"{ney_fb_ratio:9.3f}x"
    )
    print(f"\nESS (split main): mean={ess_split_mean:.1f}")
    print(f"ESS (neyman main): mean={ess_mean:.1f}  min={ess_min:.1f}")
    print(
        f"Pilot σ_h (mean over seeds, h=1..3): "
        f"[{sigma_mean[0]:.4f}, {sigma_mean[1]:.4f}, {sigma_mean[2]:.4f}]"
    )
    print(f"Elapsed: {elapsed:.1f}s\n")

    print("--- Whitening decomposition (vs prod) ---")
    print(
        f"  split_balanced: Σ̂ solo main ({K_MAIN//2} pares) → {split_ratio:.3f}x"
    )
    print(
        f"  split_fullbatch_w: Σ̂ pilot+main ({K_TOTAL//2} pares, prod-like), "
        f"media solo main → {split_fb_ratio:.3f}x"
    )
    print(
        f"  neyman_pilot_w: σ_h con Σ̂_piloto (actual) → {ratio:.3f}x "
        f"({ratio/split_ratio:.3f}× vs split_balanced)"
    )
    print(
        f"  neyman_main_w: σ_h con Σ̂(main); aggregate Σ̂(main Neyman) → "
        f"{ney_mw_ratio:.3f}x ({ney_mw_ratio/split_ratio:.3f}× vs split_balanced)"
    )
    print(
        f"  neyman_fullbatch_w: σ_h + aggregate con Σ̂(pilot+main u) → "
        f"{ney_fb_ratio:.3f}x"
    )

    print("\n--- Per-seed neyman / prod ---")
    print(
        f"  median={np.median(ratios):.3f}x  p25={np.percentile(ratios, 25):.3f}x  "
        f"p75={np.percentile(ratios, 75):.3f}x  min={ratios.min():.3f}x  max={ratios.max():.3f}x"
    )
    print(f"  wins (≥3% better): {wins}  ties: {ties}  losses: {losses}  ({100*win_frac:.0f}% win rate)")

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    mse_ok = ratio <= PASS_MSE_RATIO
    seed_ok = win_frac >= 0.60
    if mse_ok and seed_ok:
        print(
            f"  PASS — mean MSE {ratio:.3f}x ({(1-ratio)*100:.1f}% better), "
            f"wins {wins}/{len(seeds)} ({100*win_frac:.0f}%). Next: fnp prod + grader A/B."
        )
    elif ratio < 1.0:
        print(
            f"  MARGINAL — mean MSE {ratio:.3f}x but wins {wins}/{len(seeds)} "
            f"({100*win_frac:.0f}%; need ≥60%). Do not promote."
        )
    else:
        print(
            f"  CLOSED — neyman_split MSE {ratio:.3f}x vs prod "
            f"(worst {worst_neyman:.3e}). Document in EXPERIMENTS.md."
        )


if __name__ == "__main__":
    main()
