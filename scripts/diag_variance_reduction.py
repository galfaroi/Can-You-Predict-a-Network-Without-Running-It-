"""Per-sample variance-reduction ladder for the final-layer-mean estimator.

We estimate m_i = E_{x~N(0,I)}[ReLU(z_L)_i]. The grader's effective score is
final_layer_mse x compute, and the leader appears to have ~34% lower per-sample
variance. This harness measures, at fixed sample count k, the estimator MSE
(= variance, estimators are ~unbiased) of progressively richer samplers:

  plain            iid N(0,I)
  anti             antithetic pairs (u, -u)
  whiten           empirical 1st/2nd-moment match of the input batch to N(0,I)
  whiten+anti      production sampler
  orth+whiten+anti orthogonal-Gaussian blocks (Stiefel) then whiten+anti

Output: MSE per config + reduction factor vs plain and vs production. A config
that explains the leader's edge would show ~1.5x lower variance than production
(1/0.66 = 1.5x more efficient for 34% variance reduction).

Run: python scripts/diag_variance_reduction.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
SEEDS = [0, 1, 2]
K = 1024            # samples per batch
B = 160             # independent batches per config per seed
TRUTH_N = 400_000
CHUNK = 40_000


def _whiten(X: np.ndarray) -> np.ndarray:
    """Center and whiten so the empirical mean=0 and cov=I exactly."""
    Xc = X - X.mean(0, keepdims=True)
    C = (Xc.T @ Xc) / Xc.shape[0]
    w, V = np.linalg.eigh(C)
    inv_sqrt = (V / np.sqrt(np.maximum(w, 1e-12))) @ V.T
    return Xc @ inv_sqrt


def _orth_gaussian(rng: np.random.Generator, k: int, d: int) -> np.ndarray:
    """Orthogonal-Gaussian sample: blocks of d orthonormal rows scaled to keep
    marginal N(0,I) (rows are mutually orthogonal directions, chi-scaled radii)."""
    out = np.empty((k, d), dtype=np.float64)
    done = 0
    while done < k:
        b = min(d, k - done)
        G = rng.standard_normal((d, d))
        Q, _ = np.linalg.qr(G)            # rows orthonormal
        radii = np.sqrt(rng.chisquare(d, size=d))  # chi_d radius keeps N(0,I) marginal
        block = (Q * radii[:, None])[:b]
        out[done:done + b] = block
        done += b
    return out


def gen_plain(rng, k):
    return rng.standard_normal((k, WIDTH))


def gen_anti(rng, k):
    h = k // 2
    u = rng.standard_normal((h, WIDTH))
    return np.vstack([u, -u])


def gen_whiten(rng, k):
    return _whiten(rng.standard_normal((k, WIDTH)))


def gen_whiten_anti(rng, k):
    h = k // 2
    u = rng.standard_normal((h, WIDTH))
    return _whiten(np.vstack([u, -u]))


def gen_orth_whiten_anti(rng, k):
    h = k // 2
    u = _orth_gaussian(rng, h, WIDTH)
    return _whiten(np.vstack([u, -u]))


CONFIGS = {
    "plain": gen_plain,
    "anti": gen_anti,
    "whiten": gen_whiten,
    "whiten+anti": gen_whiten_anti,
    "orth+whiten+anti": gen_orth_whiten_anti,
}


def _forward_mean(weights, X):
    h = X.astype(np.float32)
    for w in weights[:-1]:
        h = np.maximum(h @ w, 0.0)
    z = h @ weights[-1]
    return np.maximum(z, 0.0).mean(0).astype(np.float64)


def _truth(weights, seed):
    rng = np.random.default_rng(seed + 555)
    acc = np.zeros(WIDTH)
    done = 0
    while done < TRUTH_N:
        b = min(CHUNK, TRUTH_N - done)
        h = rng.standard_normal((b, WIDTH)).astype(np.float32)
        for w in weights[:-1]:
            h = np.maximum(h @ w, 0.0)
        acc += np.maximum(h @ weights[-1], 0.0).sum(0)
        done += b
    return acc / TRUTH_N


def main():
    print(f"Variance-reduction ladder | k={K}, batches={B}, seeds={SEEDS}, depth={DEPTH}")
    mse = {name: [] for name in CONFIGS}

    for s in SEEDS:
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, dtype=np.float32) for w in mlp.weights]
        truth = _truth(weights, s)
        rng = np.random.default_rng(s + 1000)
        for name, gen in CONFIGS.items():
            err2 = 0.0
            for _ in range(B):
                X = gen(rng, K)
                est = _forward_mean(weights, X)
                err2 += float(np.mean((est - truth) ** 2))
            mse[name].append(err2 / B)
        print(f"seed {s} done")

    base = np.mean(mse["plain"])
    prod = np.mean(mse["whiten+anti"])
    print("\n" + "=" * 70)
    print(f"{'config':>18} {'MSE':>12} {'xPlain(reduc)':>14} {'xProd':>10}")
    print("-" * 70)
    for name in CONFIGS:
        m = np.mean(mse[name])
        print(f"{name:>18} {m:>12.3e} {base/m:>13.2f}x {prod/m:>9.2f}x")
    print("\nA config beating production by ~1.5x would explain the leader's 34% edge.")


if __name__ == "__main__":
    main()
