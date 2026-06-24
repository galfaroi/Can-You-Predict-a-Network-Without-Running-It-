"""Stratified MC by input / internal norm — gate (forward unchanged).

Tests whether stratification by batch norms reduces final-layer MSE without
modifying activations (no BN/dropout in the forward). All paths use the same
prod whitening + ReLU matmuls; only sampling or aggregation differs.

Methods @ fixed k (same FLOPs as prod):
  prod        — i.i.d. antithetic Gaussian + fold Cholesky (baseline)
  post_l0     — post-stratified mean by ||u||² tertiles (χ²_w cutpoints, unbiased)
  radial_l0   — stratified radial ||u||² sampling + π_h-weighted stratum means
  split_l12   — pilot k/4 sets ||h₁₂||² tertile cuts; estimate on remaining 3k/4

Run: python scripts/gate_strat_norm.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from estimator import _sample_count  # noqa: E402
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
SEEDS = list(range(10))
BATCHES = 12
N_TRUTH = 60_000
CHUNK = 4096
N_STRATA = 3
STRAT_PI = np.array([1 / 3, 1 / 3, 1 / 3])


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


def whiten_fold(x: np.ndarray, w0: np.ndarray) -> np.ndarray:
    n = x.shape[0] // 2
    u = x[:n]
    cov = (u.T @ u) / float(n)
    w = cov.shape[0]
    L = np.linalg.cholesky(cov + np.eye(w, dtype=np.float64) * 1e-6)
    w0f = np.linalg.solve(L.T, w0)
    return np.maximum(x @ w0f, 0.0)


def forward_y_h12(
    weights: list[np.ndarray], x: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-sample final ReLU outputs and ||h12||² for the u half-indices."""
    h = whiten_fold(x, weights[0])
    for li, w in enumerate(weights[1:-1], start=1):
        h = np.maximum(h @ w, 0.0)
        if li == 12:
            h12 = h.copy()
    z = h @ weights[-1]
    y = np.maximum(z, 0.0)
    n = x.shape[0] // 2
    r12 = np.sum(np.asarray(h12[:n], dtype=np.float64) ** 2, axis=1)
    return y, r12, x[:n]


def sample_iid_antithetic(rng: np.random.Generator, k: int) -> np.ndarray:
    u = rng.standard_normal((k // 2, WIDTH))
    return np.vstack([u, -u])


def sample_radial_stratified(rng: np.random.Generator, k: int) -> np.ndarray:
    """Equal count per ||u||² tertile; directions uniform on S^{w-1}."""
    n_pairs = k // 2
    base, rem = divmod(n_pairs, N_STRATA)
    counts = [base + (1 if s < rem else 0) for s in range(N_STRATA)]
    blocks: list[np.ndarray] = []
    for s, n_s in enumerate(counts):
        if n_s == 0:
            continue
        u_cdf = rng.uniform(s / N_STRATA, (s + 1) / N_STRATA, size=n_s)
        r2 = chi2.ppf(u_cdf, WIDTH)
        dirs = rng.standard_normal((n_s, WIDTH))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
        blocks.append(dirs * np.sqrt(r2)[:, None])
    u = np.vstack(blocks)
    rng.shuffle(u)
    return np.vstack([u, -u])


def chi2_tertile_masks(r2: np.ndarray) -> list[np.ndarray]:
    q1 = chi2.ppf(1 / 3, WIDTH)
    q2 = chi2.ppf(2 / 3, WIDTH)
    return [r2 <= q1, (r2 > q1) & (r2 <= q2), r2 > q2]


def aggregate_prod(y: np.ndarray) -> np.ndarray:
    return y.mean(0)


def aggregate_post_l0(y: np.ndarray, u: np.ndarray) -> np.ndarray:
    r2 = np.sum(u * u, axis=1)
    n = u.shape[0]
    out = np.zeros(WIDTH, dtype=np.float64)
    for pi, mask in zip(STRAT_PI, chi2_tertile_masks(r2)):
        if not np.any(mask):
            continue
        idx = np.concatenate([np.where(mask)[0], np.where(mask)[0] + n])
        out += pi * y[idx].mean(0)
    return out


def aggregate_radial(y: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Same as post_l0 when sampling is stratified radial (π_h known)."""
    return aggregate_post_l0(y, u)


def aggregate_split_l12(y: np.ndarray, r12: np.ndarray, *, pilot_frac: float = 0.25) -> np.ndarray:
    n = r12.shape[0]
    n_pilot = max(N_STRATA, int(n * pilot_frac))
    n_pilot = min(n_pilot, n - N_STRATA)
    pilot_r = r12[:n_pilot]
    t1, t2 = np.quantile(pilot_r, [1 / 3, 2 / 3])
    est_idx = np.arange(n_pilot, n)
    est_r = r12[est_idx]
    masks = [est_r <= t1, (est_r > t1) & (est_r <= t2), est_r > t2]
    out = np.zeros(WIDTH, dtype=np.float64)
    for mask in masks:
        if not np.any(mask):
            continue
        u_idx = est_idx[mask]
        vals = np.vstack([y[u_idx], y[u_idx + n]])
        out += (len(u_idx) / len(est_idx)) * vals.mean(0)
    return out


def run_method(
    name: str,
    weights: list[np.ndarray],
    k: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if name == "prod":
        x = sample_iid_antithetic(rng, k)
    elif name == "radial_l0":
        x = sample_radial_stratified(rng, k)
    else:
        x = sample_iid_antithetic(rng, k)

    y, r12, u = forward_y_h12(weights, x)
    if name == "prod":
        return aggregate_prod(y)
    if name == "post_l0":
        return aggregate_post_l0(y, u)
    if name == "radial_l0":
        return aggregate_radial(y, u)
    if name == "split_l12":
        return aggregate_split_l12(y, r12)
    raise ValueError(name)


def main() -> None:
    k = _sample_count(BUDGET, WIDTH, DEPTH)
    methods = ("prod", "post_l0", "radial_l0", "split_l12")

    print("=" * 72)
    print("Stratified norm gate (forward unchanged, fixed k)")
    print("=" * 72)
    print(f"k={k}  seeds={len(SEEDS)}  batches={BATCHES}\n")

    truths: dict[int, tuple[list[np.ndarray], np.ndarray]] = {}
    for s in SEEDS:
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = (w, truth_final(w, s))

    mses: dict[str, list[float]] = {m: [] for m in methods}
    for s in SEEDS:
        w, tr = truths[s]
        for b in range(BATCHES):
            seed = s * 10_000 + b * 17
            for m in methods:
                pred = run_method(m, w, k, seed)
                mses[m].append(float(np.mean((pred - tr) ** 2)))

    print(f"{'method':>12} {'mean MSE':>12} {'vs prod':>10} {'std MSE':>12}")
    print("-" * 50)
    prod_mean = float(np.mean(mses["prod"]))
    for m in methods:
        arr = np.array(mses[m])
        mu = float(arr.mean())
        print(f"{m:>12} {mu:>12.3e} {mu / prod_mean:>10.3f}x {arr.std():>12.3e}")

    print("\n--- Pairwise MSE ratio (method / prod) per seed ---")
    for s in SEEDS:
        idx = slice(s * BATCHES, (s + 1) * BATCHES)
        pm = float(np.mean(mses["prod"][idx]))
        parts = [f"prod={pm:.2e}"]
        for m in methods[1:]:
            mm = float(np.mean(mses[m][idx]))
            parts.append(f"{m}={mm/pm:.3f}x")
        print(f"  seed {s:2d}: " + "  ".join(parts))

    best = min(methods, key=lambda m: float(np.mean(mses[m])))
    best_mean = float(np.mean(mses[best]))
    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    if best != "prod" and best_mean < 0.97 * prod_mean:
        print(f"  MARGINAL PASS — {best} MSE {best_mean/prod_mean:.3f}x vs prod @ same k; grader A/B only if adj holds.")
    else:
        print(
            f"  CLOSED — norm stratification (L0/L12) does not beat prod @ fixed k "
            f"(best={best} {best_mean/prod_mean:.3f}x). BN/dropout-style paths not viable."
        )


if __name__ == "__main__":
    main()
