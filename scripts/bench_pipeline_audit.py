"""Pipeline audit: per-sample variance (V = mse*k) at fixed k=9827.

Compares production path vs ablations to find variance inflation sources:
  prod_fold       fold-whiten + antithetic (production)
  whiten_full     whiten full batch cov (not half-cov) + anti
  whiten_nofold   whiten then W0 separately + anti
  anti_only       antithetic, no whiten
  iid             plain iid Gaussian

Run: python scripts/bench_pipeline_audit.py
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
K = 9826
SEEDS = list(range(10))
BATCHES = 20
N_TRUTH = 60_000


def whiten(x: np.ndarray, half: bool = False) -> np.ndarray:
    if half:
        n = x.shape[0] // 2
        u = x[:n]
        cov = (u.T @ u) / float(n)
        xc = x  # mean already 0 for exact antithetic
    else:
        xc = x - x.mean(0, keepdims=True)
        cov = (xc.T @ xc) / x.shape[0]
    w, v = np.linalg.eigh(cov)
    inv = (v / np.sqrt(np.maximum(w, 1e-6))) @ v.T
    return xc @ inv


def whiten_fold(x: np.ndarray, w0: np.ndarray) -> np.ndarray:
    n = x.shape[0] // 2
    cov = (x[:n].T @ x[:n]) / float(n)
    w, v = np.linalg.eigh(cov)
    inv = (v / np.sqrt(np.maximum(w, 1e-6))) @ v.T
    return np.maximum(x @ (inv @ w0), 0.0)


def forward_final(weights, x):
    h = x
    for w in weights[:-1]:
        h = np.maximum(h @ w, 0.0)
    return np.maximum(h @ weights[-1], 0.0).mean(0)


def sample(mode: str, k: int, rng: np.random.Generator, w0=None):
    if mode == "iid":
        return rng.standard_normal((k, WIDTH)).astype(np.float64)
    u = rng.standard_normal((k // 2, WIDTH)).astype(np.float64)
    x = np.vstack([u, -u])
    if mode == "anti_only":
        return x
    if mode == "whiten_nofold":
        return whiten(x, half=False)
    if mode == "whiten_full":
        return whiten(x, half=False)
    if mode == "whiten_half":
        return whiten(x, half=True)
    if mode == "prod_fold":
        assert w0 is not None
        return whiten_fold(x, w0)  # returns h after layer0, not x
    raise ValueError(mode)


def run_mode(mode: str, weights, k, rng):
    w0 = np.asarray(weights[0], np.float64)
    if mode == "prod_fold":
        u = rng.standard_normal((k // 2, WIDTH)).astype(np.float64)
        x = np.vstack([u, -u])
        h = whiten_fold(x, w0)
        for w in weights[1:-1]:
            h = np.maximum(h @ w, 0.0)
        return np.maximum(h @ weights[-1], 0.0).mean(0)
    x = sample(mode, k, rng)
    if mode == "whiten_nofold":
        h = np.maximum(x @ w0, 0.0)
        for w in weights[1:-1]:
            h = np.maximum(h @ w, 0.0)
        return np.maximum(h @ weights[-1], 0.0).mean(0)
    return forward_final(weights, x)


def truth(weights, seed):
    rng = np.random.default_rng(seed + 8000)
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


def main():
    modes = ["iid", "anti_only", "whiten_half", "whiten_full", "whiten_nofold", "prod_fold"]
    totals = {m: [] for m in modes}
    print(f"Pipeline audit at k={K} | seeds={len(SEEDS)} batches={BATCHES}\n")

    truths = {}
    for s in SEEDS:
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = (w, truth(w, s))
        print(f"truth seed {s} done", flush=True)

    for m in modes:
        for s in SEEDS:
            w, tr = truths[s]
            ms = []
            for b in range(BATCHES):
                est = run_mode(m, w, K, np.random.default_rng(s * 777 + b))
                ms.append(float(np.mean((est - tr) ** 2)))
            totals[m].append(float(np.mean(ms)))
        print(f"mode {m} done", flush=True)

    base = np.mean(totals["prod_fold"])
    print(f"{'mode':>14} {'mse':>11} {'V=mse*k':>11} {'vs prod':>9}")
    print("-" * 50)
    for m in modes:
        mse = np.mean(totals[m])
        v = mse * K
        print(f"{m:>14} {mse:>11.3e} {v:>11.4f} {mse/base:>8.3f}x")

    print("\nInterpretation: lower V at same k = lower per-sample variance.")
    print("If prod_fold is not best, fold/half-cov path may inflate variance.")


if __name__ == "__main__":
    main()
