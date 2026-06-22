"""Matrix compression feasibility: weight low-rank + batch rank structure.

User idea: compress matrices to save FLOPs / improve sampling budget.
This measures:
  1) Effective rank of each layer weight W_l (256x256)
  2) Forward MSE if we replace W_l with rank-r SVD truncation (BIASED)
  3) Whether any r < 256 gives acceptable bias for more samples tradeoff

Run: python scripts/diag_matrix_compression.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
SEEDS = [0, 1, 2, 3, 4]
K = 9826
RANKS = [4, 8, 16, 32, 64, 128]
N_TRUTH = 80_000


def eff_rank_from_singulars(s: np.ndarray) -> float:
    p = (s**2) / (s**2).sum()
    p = np.clip(p, 1e-30, 1.0)
    return float(np.exp(-(p * np.log(p)).sum()))


def truncate_weights(weights: list[np.ndarray], r: int) -> list[np.ndarray]:
    out = []
    for w in weights:
        u, s, vt = np.linalg.svd(w, full_matrices=False)
        rr = min(r, len(s))
        w_r = (u[:, :rr] * s[:rr]) @ vt[:rr, :]
        out.append(w_r.astype(np.float32))
    return out


def forward(weights, x):
    h = x
    for w in weights[:-1]:
        h = np.maximum(h @ w, 0.0)
    return np.maximum(h @ weights[-1], 0.0)


def truth_mean(weights, seed):
    rng = np.random.default_rng(seed + 9000)
    acc = np.zeros(WIDTH)
    done = 0
    while done < N_TRUTH:
        b = min(4096, N_TRUTH - done)
        x = rng.standard_normal((b, WIDTH)).astype(np.float32)
        acc += forward(weights, x).sum(0)
        done += b
    return acc / N_TRUTH


def main():
    print("=== Weight matrix effective rank (per layer, mean over seeds) ===\n")
    layer_er = np.zeros(DEPTH)
    layer_r95 = np.zeros(DEPTH)
    for s in SEEDS:
        mlp = build_mlp(WIDTH, DEPTH, s)
        for i, w in enumerate(mlp.weights):
            svals = np.linalg.svd(np.asarray(w, np.float64), compute_uv=False)
            layer_er[i] += eff_rank_from_singulars(svals)
            c = np.cumsum(svals**2) / (svals**2).sum()
            layer_r95[i] += int(np.searchsorted(c, 0.95) + 1)
    layer_er /= len(SEEDS)
    layer_r95 /= len(SEEDS)
    for i in range(DEPTH):
        print(f"  L{i:02d}: eff_rank={layer_er[i]:5.1f}  r95={layer_r95[i]:5.1f}")

    print(f"\n  mean eff_rank={layer_er.mean():.1f}  (256 = full rank)")

    print("\n=== Low-rank weight compression: forward MSE (biased) @ k={K} ===")
    print(f"{'rank r':>6} {'FLOPs/layer ratio':>18} {'mean MSE vs truth':>18} {'vs full net':>12}")
    print("-" * 60)

    full_mses = []
    for s in SEEDS:
        w = [np.asarray(x, np.float32) for x in build_mlp(WIDTH, DEPTH, s).weights]
        tr = truth_mean(w, s)
        rng = np.random.default_rng(s + 100)
        x = rng.standard_normal((K, WIDTH)).astype(np.float32)
        est = forward(w, x).mean(0)
        full_mses.append(float(np.mean((est - tr) ** 2)))
    full_mse = float(np.mean(full_mses))

    per_layer_full = 2 * WIDTH * WIDTH  # (k,256)@(256,256)
    for r in RANKS:
        mses = []
        for s in SEEDS:
            w = [np.asarray(x, np.float32) for x in build_mlp(WIDTH, DEPTH, s).weights]
            w_r = truncate_weights(w, r)
            tr = truth_mean(w, s)  # truth still from FULL weights
            rng = np.random.default_rng(s + 100)
            x = rng.standard_normal((K, WIDTH)).astype(np.float32)
            est = forward(w_r, x).mean(0)
            mses.append(float(np.mean((est - tr) ** 2)))
        mse = float(np.mean(mses))
        flop_ratio = (2 * WIDTH * r) / per_layer_full
        print(f"{r:>6} {flop_ratio:>17.3f} {mse:>18.3e} {mse/full_mse:>11.1f}x")

    print(f"\n  full network MC MSE ref={full_mse:.3e}")
    print("\nIf ratio >> 1, compression bias dominates any FLOP savings.")
    print("Target MSE scale ~1e-6 (grader); bias >> 1e-3 kills score.")


if __name__ == "__main__":
    main()
