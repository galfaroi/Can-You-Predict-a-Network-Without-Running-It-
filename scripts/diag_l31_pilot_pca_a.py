"""Experiment A — L31 pilot PCA diagnostic (measurement only, no estimator change).

Reports per-MLP:
  - entropy-rank / top-r variance share of Σ_L31 from pilot samples
  - fraction of ||μ_hat − μ||² in top-r subspace (production path error decomposition)

Does NOT change the estimator. Safe vs Experiment B (no ReLU(linear_combo) bug).

Run:
  python scripts/diag_l31_pilot_pca_a.py --quick
  python scripts/diag_l31_pilot_pca_a.py --seeds 20 --pilot 400
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from gate_neyman_experiment_c import forward_final_y, to_fnp_weights  # noqa: E402
from gate_radial_strata import truth_final  # noqa: E402
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
RANKS = (1, 3, 6, 10)


def entropy_rank(eigs: np.ndarray) -> float:
    p = eigs / eigs.sum()
    p = p[p > 1e-30]
    return float(np.exp(-np.sum(p * np.log(p))))


def forward_l31_weights(weights: list[np.ndarray], x: np.ndarray) -> np.ndarray:
    h = np.maximum(x @ weights[0], 0.0)
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    return np.maximum(h @ weights[-1], 0.0)


def pilot_h_l31(weights: list[np.ndarray], rng: np.random.Generator, n: int) -> np.ndarray:
    x = rng.standard_normal((n, WIDTH))
    return forward_l31_weights(weights, x)


def prod_estimate_l31(
    weights: list[np.ndarray],
    k: int,
    seed: int,
) -> np.ndarray:
    import flopscope.numpy as fnp

    from estimator import (  # noqa: E402
        _radial_is_weights,
        _sample_radial_antithetic,
        _weighted_mean_antithetic,
    )

    wf = to_fnp_weights(weights)
    rng = fnp.random.default_rng(seed)
    x_rad = _sample_radial_antithetic(rng, k, WIDTH)
    y = forward_final_y(wf, x_rad)
    u_rad = x_rad[: k // 2]
    w = _radial_is_weights(u_rad)
    return np.asarray(_weighted_mean_antithetic(y, w), dtype=np.float64)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--pilot", type=int, default=400, help="pilot samples for Σ_L31")
    p.add_argument("--batches", type=int, default=12)
    p.add_argument("--k", type=int, default=9942)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seeds = list(range(3 if args.quick else args.seeds))
    batches = 3 if args.quick else args.batches

    print("=" * 72)
    print(f"Experiment A — L31 pilot PCA diagnostic  pilot={args.pilot}  seeds={len(seeds)}")
    print("=" * 72)

    var_share = {r: [] for r in RANKS}
    mse_frac = {r: [] for r in RANKS}
    eff_ranks: list[float] = []

    for s in seeds:
        w = [np.asarray(x, dtype=np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truth = truth_final(w, s)
        rng = np.random.default_rng(s + 12345)
        h = pilot_h_l31(w, rng, args.pilot)
        mu_pilot = h.mean(0)
        cov = np.cov(h.T)
        eigs, evecs = np.linalg.eigh(cov)
        idx = np.argsort(eigs)[::-1]
        eigs, evecs = eigs[idx], evecs[:, idx]
        eff_ranks.append(entropy_rank(np.maximum(eigs, 0)))
        total_var = float(eigs.sum()) + 1e-30

        batch_errs: list[np.ndarray] = []
        for b in range(batches):
            pred = prod_estimate_l31(w, args.k, s * 10_000 + b * 17)
            batch_errs.append(pred - truth)
        err = np.mean(batch_errs, axis=0)
        err_norm2 = float(np.dot(err, err)) + 1e-30

        for r in RANKS:
            Q = evecs[:, :r]
            var_share[r].append(float(eigs[:r].sum() / total_var))
            proj = Q @ (Q.T @ err)
            mse_frac[r].append(float(np.dot(proj, proj) / err_norm2))

    print(f"mean entropy-rank @ L31: {np.mean(eff_ranks):.2f}  (stable rank ~2.5 ref)\n")
    print(f"{'rank':>6} {'var share':>12} {'MSE in top-r':>14}")
    print("-" * 36)
    for r in RANKS:
        print(
            f"{r:6d} {np.mean(var_share[r]):11.1%} {np.mean(mse_frac[r]):13.1%}"
        )
    print(
        "\nNote: high var share + high MSE fraction motivates subspace-aware methods,\n"
        "but Experiment B showed PC projection before ReLU is invalid — any fix must\n"
        "use qᵀμ̂_h (post-ReLU), which collapses to prod mc_project."
    )


if __name__ == "__main__":
    main()
