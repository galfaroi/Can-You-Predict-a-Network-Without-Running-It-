"""Latin Hypercube Sampling vs production (fold-whiten + antithetic Gaussian).

Compares final-layer mean MSE at fixed k across samplers:

  prod           Gaussian [u;-u] + fold-whiten @ W0 (current production)
  lhs_only       LHS draws only — no antithetic, no whitening
  lhs_anti       LHS [u;-u] — no whitening
  lhs_prod       LHS [u;-u] + fold-whiten (production pipeline, LHS sampler)
  gaussian_iid   Plain iid Gaussian — no anti, no whiten (reference)

LHS uses the same fnp implementation as estimator.py (_lhs_normal).

Run: python scripts/diag_lhs_vs_prod.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import flopscope as flops
import flopscope.numpy as fnp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
SEEDS = list(range(15))
K = 4096
B = 24
N_TRUTH = 80_000
CHUNK = 4096
BUDGET = int(272e9)
FRAC = 0.155


def prod_k(budget: int = BUDGET) -> int:
    """Match estimator.py _sample_count at width=256, depth=32."""
    w, d = WIDTH, DEPTH
    per_sample = d * (2 * w * w + w) + w * w
    eigh = 151_000_000
    fixed = eigh + 2 * (2 * w**3)
    k = (int(FRAC * budget) - fixed) // max(per_sample, 1)
    max_k = (100 * 1024 * 1024) // (w * 8)
    k = min(k, max_k)
    k = int(max(32, min(1_000_000, k)))
    return k - (k & 1)


def lhs_normal_fnp(rng: fnp.random.Generator, n: int, width: int) -> np.ndarray:
    """Identical to estimator._lhs_normal (grader-safe fnp path)."""
    base = fnp.arange(n).astype(fnp.float32)[:, None]
    cuts = (base + rng.random((n, width)).astype(fnp.float32)) / float(n)
    order = fnp.argsort(rng.random((n, width)).astype(fnp.float32), axis=0)
    cuts = fnp.take_along_axis(cuts, order, axis=0)
    cuts = fnp.clip(cuts, 1e-6, 1.0 - 1e-6)
    return np.asarray(flops.stats.norm.ppf(cuts), dtype=np.float64)


def gaussian_half(rng: np.random.Generator, m: int) -> np.ndarray:
    return rng.standard_normal((m, WIDTH))


def lhs_half(rng_fnp: fnp.random.Generator, m: int) -> np.ndarray:
    return lhs_normal_fnp(rng_fnp, m, WIDTH)


def whiten_fold(x: np.ndarray, w0: np.ndarray) -> np.ndarray:
    n = x.shape[0] // 2
    u = x[:n]
    cov = (u.T @ u) / float(n)
    w, v = np.linalg.eigh(cov)
    inv = (v / np.sqrt(np.maximum(w, 1e-12))) @ v.T
    return np.maximum(x @ (inv @ w0), 0.0)


def forward_plain(x: np.ndarray, weights: list[np.ndarray]) -> np.ndarray:
    h = np.maximum(x @ weights[0], 0.0)
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    z = h @ weights[-1]
    return np.maximum(z, 0.0)


def forward_fold(x: np.ndarray, weights: list[np.ndarray]) -> np.ndarray:
    h = whiten_fold(x, weights[0])
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    z = h @ weights[-1]
    return np.maximum(z, 0.0)


def sample_batch(name: str, k: int, rng_np: np.random.Generator, rng_fnp: fnp.random.Generator) -> np.ndarray:
    if name in ("prod", "lhs_prod"):
        m = k // 2
        if name == "prod":
            u = gaussian_half(rng_np, m)
        else:
            u = lhs_half(rng_fnp, m)
        return np.vstack([u, -u])
    if name == "lhs_anti":
        m = k // 2
        u = lhs_half(rng_fnp, m)
        return np.vstack([u, -u])
    if name == "lhs_only":
        return lhs_half(rng_fnp, k)
    if name == "gaussian_iid":
        return gaussian_half(rng_np, k)
    raise ValueError(name)


def estimate(name: str, weights: list[np.ndarray], x: np.ndarray) -> np.ndarray:
    if name in ("prod", "lhs_prod"):
        return forward_fold(x, weights).mean(0)
    return forward_plain(x, weights).mean(0)


def truth_mean(weights: list[np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 9000)
    acc = np.zeros(WIDTH, dtype=np.float64)
    done = 0
    while done < N_TRUTH:
        b = min(CHUNK, N_TRUTH - done)
        x = rng.standard_normal((b, WIDTH))
        acc += forward_plain(x, weights).sum(0)
        done += b
    return acc / N_TRUTH


def run_config(name: str, weights, truth, seed: int, k: int) -> float:
    mses = []
    tag = hash(name) % 997
    for b in range(B):
        rng_np = np.random.default_rng(seed * 10_000 + b * 17 + tag)
        rng_fnp = fnp.random.default_rng(seed * 10_000 + b * 17 + tag + 1)
        x = sample_batch(name, k, rng_np, rng_fnp)
        est = estimate(name, weights, x)
        mses.append(float(np.mean((est - truth) ** 2)))
    return float(np.mean(mses))


def main() -> None:
    k_prod = prod_k()
    configs = ["prod", "lhs_only", "lhs_anti", "lhs_prod", "gaussian_iid"]
    totals = {c: [] for c in configs}
    totals_k9826: dict[str, list[float]] = {c: [] for c in ("prod", "lhs_only", "lhs_prod")}

    print("=" * 70)
    print(f"LHS vs production | seeds={len(SEEDS)} batches={B}")
    print(f"Diagnostic k={K}  |  production budget k≈{k_prod} (frac={FRAC})")
    print("=" * 70)

    for s in SEEDS:
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
        truth = truth_mean(weights, s)
        row = {}
        for c in configs:
            row[c] = run_config(c, weights, truth, s, K)
            totals[c].append(row[c])
        base = row["prod"]
        print(
            f"seed {s:2d}  "
            + "  ".join(f"{c}={row[c]/base:.3f}x" for c in configs if c != "prod")
        )

    prod_mean = float(np.mean(totals["prod"]))
    print("\n" + "-" * 70)
    print(f"Mean MSE @ k={K} (vs prod={prod_mean:.3e})")
    print(f"{'config':>14} {'mean MSE':>12} {'vs prod':>10}")
    for c in configs:
        m = float(np.mean(totals[c]))
        print(f"{c:>14} {m:>12.3e} {m/prod_mean:>9.3f}x")

    # Subset at production k (fewer seeds — expensive)
    print(f"\n--- subset @ k={k_prod} (seeds 0..4) ---")
    for s in SEEDS[:5]:
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
        truth = truth_mean(weights, s)
        for c in ("prod", "lhs_only", "lhs_prod"):
            totals_k9826[c].append(run_config(c, weights, truth, s, k_prod))

    base9826 = float(np.mean(totals_k9826["prod"]))
    for c in ("prod", "lhs_only", "lhs_prod"):
        m = float(np.mean(totals_k9826[c]))
        print(f"  {c:>12}: {m:.3e}  ({m/base9826:.3f}x vs prod)")

    lhs_only_r = float(np.mean(totals["lhs_only"])) / prod_mean
    lhs_prod_r = float(np.mean(totals["lhs_prod"])) / prod_mean
    print("\nVerdict:")
    if lhs_only_r < 0.97:
        print("  LHS-only beats production at fixed k — surprising; grader A/B warranted.")
    elif lhs_prod_r < 0.97:
        print("  LHS + fold-whiten beats Gaussian prod — try _SAMPLER='lhs' on grader.")
    else:
        print(
            "  LHS-only and LHS-prod do NOT beat production. "
            "Whitening supersedes QMC stratification; keep Gaussian sampler."
        )


if __name__ == "__main__":
    main()
