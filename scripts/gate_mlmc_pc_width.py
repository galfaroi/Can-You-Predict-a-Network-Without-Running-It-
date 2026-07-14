"""MLMC by activation width (batch PC subspace) vs production radial IS.

Coarse continuation at hidden pivot m:
  h_m  ->  h_proj = mu + P_k(h_m - mu)   (top-k batch PCs)
  g    = ReLU(h_proj @ W_last)
  f    = ReLU(h_m @ W_last)   [full suffix from cached h_m]
  Y    = g + B * (f - g) / p   (shared B per antithetic pair)

Sweeps n_pc, pivot, p, cov shrinkage. Uses prod radial IS + fold-whiten + weighted mean.

Run:
  python scripts/gate_mlmc_pc_width.py --quick
  python scripts/gate_mlmc_pc_width.py
  python scripts/gate_mlmc_pc_width.py --sweep
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from gate_layer_particles import (  # noqa: E402
    forward_to_hidden,
    radial_is_weights,
    weighted_mean_antithetic,
)
from gate_radial_l0 import fold_w0_from_u, sample_radial_antithetic  # noqa: E402
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
K_TOTAL = 9600
N_TRUTH = 100_000
CHUNK = 20_000
PASS_RATIO = 0.97
WIN_BAND = 0.03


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


def project_batch_pc(h: np.ndarray, n_pc: int, shrink: float) -> np.ndarray:
    """Linear batch PC projection; shrink blends cov toward I before eigh."""
    n_pc = min(n_pc, h.shape[0] - 1, h.shape[1])
    mu = h.mean(0)
    hc = h - mu
    cov = (hc.T @ hc) / float(h.shape[0])
    if shrink > 0.0:
        cov = (1.0 - shrink) * cov + shrink * np.eye(WIDTH, dtype=np.float64)
    _, evecs = np.linalg.eigh(cov)
    q = evecs[:, -n_pc:]
    return mu + (hc @ q) @ q.T


def mlmc_from_hm(
    h_m: np.ndarray,
    w_last: np.ndarray,
    rng: np.random.Generator,
    *,
    n_pc: int,
    p: float,
    shrink: float,
) -> np.ndarray:
    """Per-sample MLMC outputs from cached h_m (n, width)."""
    f = np.maximum(h_m @ w_last, 0.0).astype(np.float64)
    if p >= 1.0 - 1e-12 or n_pc >= WIDTH:
        return f.astype(np.float32)
    h_proj = project_batch_pc(h_m.astype(np.float64), n_pc, shrink)
    g = np.maximum(h_proj @ w_last, 0.0)
    n_pairs = h_m.shape[0] // 2
    b = (rng.random(n_pairs) < p).astype(np.float64)
    corr = np.concatenate([b, b]) / max(p, 1e-12)
    y = g + corr[:, None] * (f - g)
    return y.astype(np.float32)


def estimate_prod(weights: list[np.ndarray], k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    h = forward_to_hidden(weights, x, w0_fold, DEPTH - 2)
    y = np.maximum(h @ weights[-1], 0.0)
    return weighted_mean_antithetic(y, radial_is_weights(u))


def estimate_pc_mlmc(
    weights: list[np.ndarray],
    k: int,
    seed: int,
    *,
    pivot: int,
    n_pc: int,
    p: float,
    shrink: float,
    pilot_pairs: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    h_m = forward_to_hidden(weights, x, w0_fold, pivot)
    w_last = weights[-1]

    if pilot_pairs > 0:
        n_pairs = u.shape[0]
        n_p = min(pilot_pairs, n_pairs // 4)
        idx = rng.choice(n_pairs, size=n_p, replace=False)
        mask = np.zeros(n_pairs, dtype=bool)
        mask[idx] = True
        full_idx = np.concatenate([mask, mask])
        h_pilot = h_m[full_idx]
        q_basis = _pc_basis(h_pilot.astype(np.float64), n_pc, shrink)
        y = _mlmc_with_basis(h_m, w_last, rng, q_basis, p)
    else:
        y = mlmc_from_hm(h_m, w_last, rng, n_pc=n_pc, p=p, shrink=shrink)
    return weighted_mean_antithetic(y, radial_is_weights(u))


def _pc_basis(h: np.ndarray, n_pc: int, shrink: float) -> np.ndarray:
    n_pc = min(n_pc, h.shape[0] - 1, h.shape[1])
    mu = h.mean(0)
    hc = h - mu
    cov = (hc.T @ hc) / float(h.shape[0])
    if shrink > 0.0:
        cov = (1.0 - shrink) * cov + shrink * np.eye(WIDTH, dtype=np.float64)
    _, evecs = np.linalg.eigh(cov)
    return evecs[:, -n_pc:]


def _project_with_basis(h: np.ndarray, q: np.ndarray) -> np.ndarray:
    mu = h.mean(0)
    hc = h - mu
    return mu + (hc @ q) @ q.T


def _mlmc_with_basis(
    h_m: np.ndarray,
    w_last: np.ndarray,
    rng: np.random.Generator,
    q: np.ndarray,
    p: float,
) -> np.ndarray:
    f = np.maximum(h_m @ w_last, 0.0).astype(np.float64)
    if p >= 1.0 - 1e-12:
        return f.astype(np.float32)
    h_proj = _project_with_basis(h_m.astype(np.float64), q)
    g = np.maximum(h_proj @ w_last, 0.0)
    n_pairs = h_m.shape[0] // 2
    b = (rng.random(n_pairs) < p).astype(np.float64)
    corr = np.concatenate([b, b]) / max(p, 1e-12)
    y = g + corr[:, None] * (f - g)
    return y.astype(np.float32)


@dataclass
class ArmAgg:
    name: str
    mse: list[float] = field(default_factory=list)
    per_seed: list[float] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--sweep", action="store_true", help="Full grid over n_pc, pivot, p, shrink")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--batches", type=int, default=20)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        seeds = list(range(4))
        batches = 4
    else:
        seeds = list(range(args.seeds))
        batches = args.batches

    if args.sweep:
        configs = [
            (m, k, pv, sh, 0)
            for m, k, pv, sh in product(
                [30],
                [6, 17, 32, 64, 96],
                [0.5, 0.75, 0.9, 0.95, 1.0],
                [0.0, 0.01],
            )
        ]
    else:
        configs = [
            (30, 64, 1.0, 0.0, 0),
            (30, 64, 0.95, 0.0, 0),
            (30, 64, 0.90, 0.0, 0),
            (30, 64, 0.75, 0.0, 0),
            (30, 64, 0.50, 0.0, 0),
            (30, 17, 0.90, 0.0, 0),
            (30, 6, 0.90, 0.0, 0),
            (30, 64, 0.90, 0.01, 0),
            (30, 64, 0.90, 0.0, 512),
            (30, 17, 0.90, 0.0, 512),
        ]

    arms: dict[str, tuple] = {}
    for spec in configs:
        if len(spec) == 5:
            pivot, n_pc, p, shrink, pilot = spec
        else:
            pivot, n_pc, p, shrink = spec
            pilot = 0
        key = f"pc{pivot}_k{n_pc}_p{int(round(p*100)):02d}_s{int(shrink*1000):03d}"
        if pilot:
            key += f"_pil{pilot}"
        arms[key] = (pivot, n_pc, p, shrink, pilot)

    print("=" * 78)
    print("MLMC by activation PC width vs production radial IS")
    print("=" * 78)
    print(f"k={K_TOTAL}  seeds={len(seeds)}  batches={batches}  arms={len(arms)+1}")
    print()

    truths: dict[int, np.ndarray] = {}
    w_cache: dict[int, list[np.ndarray]] = {}
    for s in seeds:
        w = [np.asarray(x, dtype=np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        w_cache[s] = w
        truths[s] = truth_final(w, s)

    prod_mse: list[float] = []
    per_seed_prod: dict[int, float] = {}
    aggs = {k: ArmAgg(k) for k in arms}

    t0 = time.perf_counter()
    for s in seeds:
        w = w_cache[s]
        tr = truths[s]
        sp: list[float] = []
        for batch in range(batches):
            seed = s * 10_000 + batch * 17
            pp = estimate_prod(w, K_TOTAL, seed)
            mp = float(np.mean((pp - tr) ** 2))
            prod_mse.append(mp)
            sp.append(mp)
            for name, spec in arms.items():
                pivot, n_pc, p, shrink, pilot = spec
                pred = estimate_pc_mlmc(
                    w,
                    K_TOTAL,
                    seed,
                    pivot=pivot,
                    n_pc=n_pc,
                    p=p,
                    shrink=shrink,
                    pilot_pairs=pilot,
                )
                mt = float(np.mean((pred - tr) ** 2))
                aggs[name].mse.append(mt)
        per_seed_prod[s] = float(np.mean(sp))

    for name, ag in aggs.items():
        for si, s in enumerate(seeds):
            idx = slice(si * batches, (si + 1) * batches)
            rp = per_seed_prod[s]
            rt = float(np.mean(ag.mse[idx]))
            ag.per_seed.append(rt / rp if rp else float("nan"))

    elapsed = time.perf_counter() - t0
    ref = float(np.mean(prod_mse))

    rows: list[tuple[str, float, float, int, int, tuple]] = []
    for name, ag in aggs.items():
        mu = float(np.mean(ag.mse))
        rs = np.array(ag.per_seed, dtype=np.float64)
        wins = int(np.sum(rs < 1.0 - WIN_BAND))
        losses = int(np.sum(rs > 1.0 + WIN_BAND))
        rows.append((name, mu, mu / ref, wins, losses, arms[name]))

    rows.sort(key=lambda r: r[1])

    print(f"{'arm':>28} {'MSE':>12} {'vs prod':>9} {'wins':>6}")
    print("-" * 60)
    print(f"{'prod_radial':>28} {ref:12.3e} {'1.000x':>9}")
    for name, mu, ratio, wins, _loss, spec in rows[:20]:
        pivot, n_pc, p, shrink, pilot = spec
        print(
            f"{name:>28} {mu:12.3e} {ratio:9.3f}x {wins:>3}/{len(seeds)}"
        )
    if len(rows) > 20:
        print(f"  ... {len(rows)-20} more arms")
    print(f"\nElapsed: {elapsed:.1f}s")

    best = rows[0]
    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    pivot, n_pc, p, shrink, pilot = best[5]
    print(f"  Best: pivot={pivot} n_pc={n_pc} p={p} shrink={shrink} pilot={pilot}")
    print(f"  MSE {best[2]:.4f}x  wins {best[3]}/{len(seeds)}")
    if best[2] <= PASS_RATIO:
        print("  PASS — promote candidate to fnp estimator + grader A/B")
    elif best[2] <= 1.01:
        print("  MARGINAL — within 1% MSE; try pilot-split PC basis or lazy suffix eval")
    else:
        print("  CLOSED at current grid — no arm beats prod by promotion gate")


if __name__ == "__main__":
    main()
