"""Debug radial_l0 vs prod regression on whest-local MLPs.

Replicates ``make_contest`` MLP generation (seed=42, n=10) and decomposes:
  - sampling only (radial vs iid, no whiten)
  - whitening interaction (batch cov eigen-spectrum)
  - aggregation (post_l0 on iid vs radial draw)
  - fnp vs numpy parity

Run: python scripts/diag_radial_debug.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import flopscope.numpy as fnp
import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from estimator import Estimator as ProdEst, _sample_count  # noqa: E402
from gate_radial_l0 import (  # noqa: E402
    aggregate_stratified,
    sample_iid_antithetic,
    sample_radial_antithetic,
)
from gate_strat_norm import aggregate_prod, whiten_fold  # noqa: E402
from whestbench.scoring import ContestSpec, make_contest  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
K = _sample_count(BUDGET, WIDTH, DEPTH)
N_TRUTH = 500_000
CHUNK = 4096
FOCUS = (1, 3, 8)  # radial win / mixed / bad from seed-42 run


def load_radial():
    path = ROOT / "estimator_radial_l0.py"
    spec = importlib.util.spec_from_file_location("estimator_radial_l0", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod.Estimator()


def whest_mlps(seed: int = 42, n: int = 10) -> list:
    spec = ContestSpec(
        width=WIDTH,
        depth=DEPTH,
        n_mlps=n,
        flop_budget=BUDGET,
        ground_truth_samples=N_TRUTH,
        seed=seed,
    )
    return make_contest(spec).mlps


def truth_from_mlp(mlp, seed_offset: int = 9000) -> np.ndarray:
    weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
    rng = np.random.default_rng(int(mlp.seed) + seed_offset)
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


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def batch_cov_eigs(u: np.ndarray) -> np.ndarray:
    cov = (u.T @ u) / float(u.shape[0])
    return np.linalg.eigvalsh(cov)


def forward_final(weights: list[np.ndarray], x: np.ndarray) -> np.ndarray:
    h = whiten_fold(x, weights[0])
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    z = h @ weights[-1]
    return np.maximum(z, 0.0)


def forward_no_whiten(weights: list[np.ndarray], x: np.ndarray) -> np.ndarray:
    h = np.maximum(x @ weights[0], 0.0)
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    z = h @ weights[-1]
    return np.maximum(z, 0.0)


def run_numpy_variants(weights, mlp_seed: int, truth: np.ndarray) -> dict[str, float]:
    rng_iid = np.random.default_rng(mlp_seed)
    x_iid, u_iid = sample_iid_antithetic(rng_iid, K)
    rng_rad = np.random.default_rng(mlp_seed)
    x_rad, u_rad = sample_radial_antithetic(rng_rad, K)

    y_iid_w = forward_final(weights, x_iid)
    y_rad_w = forward_final(weights, x_rad)
    y_rad_nw = forward_no_whiten(weights, x_rad)

    return {
        "prod": mse(aggregate_prod(y_iid_w), truth),
        "radial_same_k": mse(aggregate_stratified(y_rad_w, u_rad), truth),
        "iid_post_l0": mse(aggregate_stratified(y_iid_w, u_iid), truth),
        "radial_plain": mse(y_rad_w.mean(0), truth),
        "radial_no_whiten": mse(y_rad_nw.mean(0), truth),
        "iid_plain": mse(y_iid_w.mean(0), truth),
    }


def fnp_predict(est, mlp) -> np.ndarray:
    out = est.predict(mlp, BUDGET)
    return np.asarray(out[-1], dtype=np.float64)


def main() -> None:
    prod = ProdEst()
    radial = load_radial()
    mlps = whest_mlps(42, 10)
    k = K
    print(f"K={k}  truth_n={N_TRUTH}  whest seed=42\n")
    print(f"{'idx':>3} {'prod':>10} {'rad_np':>10} {'rad_fnp':>10} {'ratio':>8}  note")
    print("-" * 60)

    for i, mlp in enumerate(mlps):
        weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
        truth = truth_from_mlp(mlp)
        mlp_seed = int(mlp.seed)

        np_v = run_numpy_variants(weights, mlp_seed, truth)
        prod_fnp = mse(fnp_predict(prod, mlp), truth)
        rad_fnp = mse(fnp_predict(radial, mlp), truth)

        ratio = rad_fnp / prod_fnp if prod_fnp else float("nan")
        mark = ""
        if i in FOCUS:
            mark = " <-- focus"
        print(
            f"{i:3d} {prod_fnp:10.3e} {np_v['radial_same_k']:10.3e} "
            f"{rad_fnp:10.3e} {ratio:8.3f}x{mark}"
        )

    print("\n=== Decomposition on focus MLPs (numpy) ===")
    for i in FOCUS:
        mlp = mlps[i]
        weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
        truth = truth_from_mlp(mlp)
        v = run_numpy_variants(weights, int(mlp.seed), truth)
        rng = np.random.default_rng(int(mlp.seed))
        _, u_iid = sample_iid_antithetic(rng, K)
        rng = np.random.default_rng(int(mlp.seed))
        _, u_rad = sample_radial_antithetic(rng, K)
        e_iid = batch_cov_eigs(u_iid)
        e_rad = batch_cov_eigs(u_rad)
        print(f"\nMLP {i} seed={mlp.seed}")
        for name, val in v.items():
            print(f"  {name:18s} MSE={val:.3e}  vs prod {val/v['prod']:.3f}x")
        print(
            f"  cov eigs: iid tr={e_iid.sum():.1f} rad tr={e_rad.sum():.1f} "
            f"| cond iid={e_iid.max()/max(e_iid.min(),1e-9):.1f} "
            f"rad={e_rad.max()/max(e_rad.min(),1e-9):.1f}"
        )
        r2_iid = np.sum(u_iid * u_iid, axis=1)
        r2_rad = np.sum(u_rad * u_rad, axis=1)
        q1, q2 = chi2.ppf(1 / 3, WIDTH), chi2.ppf(2 / 3, WIDTH)
        for name, r2 in [("iid", r2_iid), ("rad", r2_rad)]:
            c = [np.mean(r2 <= q1), np.mean((r2 > q1) & (r2 <= q2)), np.mean(r2 > q2)]
            print(f"  tertile frac {name}: {c[0]:.3f} {c[1]:.3f} {c[2]:.3f} (target 0.333 each)")

    print("\n=== Summary ===")
    print("If radial_plain < prod but radial_same_k > prod → aggregation/strata hurt.")
    print("If radial_no_whiten beats radial_same_k → whitening + radial clash.")
    print("If rad_np ≈ rad_fnp → implementation parity OK; else fnp bug.")


if __name__ == "__main__":
    main()
