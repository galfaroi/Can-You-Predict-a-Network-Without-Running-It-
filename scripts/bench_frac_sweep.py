"""Fine _BUDGET_FRACTION sweep with paired adjusted-score proxy.

Sweeps frac in [0.14, 0.22], runs production numpy path at each implied k,
reports mean final-layer MSE and adjusted proxy:

  util_F = (k * per_sample + fixed) / B
  util   = util_F + RM_OVER_B   (residual from graded runs)
  adj    = mse * max(0.1, util)

Run: python scripts/bench_frac_sweep.py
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
B = int(2.72e11)
PER_SAMPLE = DEPTH * (2 * WIDTH * WIDTH + WIDTH) + WIDTH * WIDTH
FIXED = 151_000_000 + 2 * (2 * WIDTH**3)
RM_OVER_B = 0.0078  # graded residual: util ~ F/B + 0.0078 at frac=0.155
FRACS = [round(0.140 + i * 0.005, 3) for i in range(17)]  # 0.140 .. 0.220
SEEDS = list(range(10))
BATCHES = 20
N_TRUTH = 60_000
ARRAY_CAP = 100 * 1024 * 1024 // (WIDTH * 8)


def k_from_frac(frac: float) -> int:
    k = (int(frac * B) - FIXED) // PER_SAMPLE
    k = min(k, ARRAY_CAP)
    k = int(max(32, min(1_000_000, k)))
    return k - (k & 1)


def whiten_fold(x: np.ndarray, w0: np.ndarray) -> np.ndarray:
    n = x.shape[0] // 2
    u = x[:n]
    cov = (u.T @ u) / float(n)
    w, v = np.linalg.eigh(cov)
    inv = (v / np.sqrt(np.maximum(w, 1e-6))) @ v.T
    return np.maximum(x @ (inv @ w0), 0.0)


def prod_forward(weights: list[np.ndarray], k: int, rng: np.random.Generator) -> np.ndarray:
    u = rng.standard_normal((k // 2, WIDTH), dtype=np.float32).astype(np.float64)
    x = np.vstack([u, -u])
    h = whiten_fold(x, weights[0])
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    return np.maximum(h @ weights[-1], 0.0).mean(0)


def truth(weights: list[np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 5000)
    acc = np.zeros(WIDTH)
    done = 0
    while done < N_TRUTH:
        b = min(4096, N_TRUTH - done)
        h = rng.standard_normal((b, WIDTH)).astype(np.float32)
        for w in weights[:-1]:
            h = np.maximum(h @ w, 0.0)
        acc += np.maximum(h @ weights[-1], 0.0).sum(0)
        done += b
    return acc / N_TRUTH


def main() -> None:
    print(f"Fine frac sweep | seeds={len(SEEDS)} batches={BATCHES} B={B:.2e}")
    print(f"RM/B proxy={RM_OVER_B}  fracs={FRACS[0]:.3f}..{FRACS[-1]:.3f}\n")
    print(f"{'frac':>6} {'k':>6} {'util_F':>7} {'util':>7} {'mse':>11} {'adj_proxy':>12}")
    print("-" * 58)

    truths = {}
    for s in SEEDS:
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = (w, truth(w, s))
    print("truths cached", flush=True)

    best = (1e9, 0.0)
    for frac in FRACS:
        k = k_from_frac(frac)
        util_f = (k * PER_SAMPLE + FIXED) / B
        util = util_f + RM_OVER_B
        mses = []
        for s in SEEDS:
            w, tr = truths[s]
            for b in range(BATCHES):
                est = prod_forward(w, k, np.random.default_rng(s * 999 + b))
                mses.append(float(np.mean((est - tr) ** 2)))
        mse = float(np.mean(mses))
        adj = mse * max(0.1, util)
        mark = ""
        if adj < best[0]:
            best = (adj, frac)
            mark = " *"
        print(f"{frac:>6.3f} {k:>6} {util_f:>7.4f} {util:>7.4f} {mse:>11.3e} {adj:>12.3e}{mark}")

    print(f"\nBest local adj_proxy: frac={best[1]:.3f}  adj={best[0]:.3e}")
    print(f"Current production frac=0.155 -> adj={best[0]:.3e} (compare above row)")


if __name__ == "__main__":
    main()
