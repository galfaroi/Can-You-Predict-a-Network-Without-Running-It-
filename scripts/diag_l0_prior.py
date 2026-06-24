"""Gate: L0 analytical prior + MC for L1..L-1 vs production whitened MC.

Tests whether cov/mean propagation through **layer 0 only** helps MC at depth 32.

Hermite / K=3 at L0 is **not** implemented here on purpose:
  - K=1 (mean prop) and K=2 (cov prop) ReLU steps use the closed-form
    E[ReLU(N(μ,σ²))] and gain covariance — the per-neuron limit of Hermite
    truncation (see examples/02, 03).
  - Full Hermite + diagram summation at L0 is only needed for **joint** third-order
    cumulants (K=3); the paper runs that at every layer. A fair K=3 L0 gate would
    require mlp_cumulant_propagation (vendor), not duplicated here.

Configs:
  prod              whitened antithetic MC (matches estimator path)
  l0_mean_diag      h0 ~ diag(mean-prop L0), MC forward
  l0_cov_gauss      h0 ~ N(μ,Σ) from cov-prop L0 (K=2 closure), MC forward
  cv_meanprop       prod MC + CV with g = full mean-prop final (E[g] known)

Run: python scripts/diag_l0_prior.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import flopscope as flops
import flopscope.numpy as fnp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from estimator import _sample_count, _whiten_fold  # noqa: E402
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
K = _sample_count(BUDGET, WIDTH, DEPTH)
SEEDS = list(range(12))
B = 16
N_TRUTH = 80_000


def load_mean_estimator():
    p = ROOT / "examples" / "02_mean_propagation.py"
    spec = importlib.util.spec_from_file_location("mean", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Estimator()


def cov_prop_l0(weights: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One cov-prop step: x~N(0,I) → ReLU(x W0). Returns (mean_h0, cov_h0, mu_pre stats)."""
    w0 = fnp.asarray(weights[0], dtype=fnp.float32)
    width = w0.shape[0]
    mu = fnp.zeros(width)
    cov = fnp.eye(width)
    mu_pre = w0.T @ mu
    cov_pre = fnp.einsum("ij,ia,jb->ab", cov, w0, w0)
    var_pre = fnp.maximum(fnp.diag(cov_pre), 1e-12)
    sigma_pre = fnp.sqrt(var_pre)
    alpha = mu_pre / sigma_pre
    phi = flops.stats.norm.pdf(alpha)
    Phi = flops.stats.norm.cdf(alpha)
    mu_h = mu_pre * Phi + sigma_pre * phi
    ez2 = (mu_pre * mu_pre + var_pre) * Phi + mu_pre * sigma_pre * phi
    var_post = fnp.maximum(ez2 - mu_h * mu_h, 0.0)
    gain = fnp.where(sigma_pre > 1e-12, Phi, fnp.float32(0.0))
    cov_h = fnp.multiply(fnp.outer(gain, gain), cov_pre)
    fnp.fill_diagonal(cov_h, var_post)
    return (
        np.asarray(mu_h, dtype=np.float64),
        np.asarray(cov_h, dtype=np.float64),
        np.asarray(mu_pre, dtype=np.float64),
    )


def mean_prop_l0(weights: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Diagonal mean-prop L0: per-neuron mean and std."""
    return mean_prop_l0_no_scipy(weights)


def mean_prop_l0_no_scipy(weights: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    w0 = np.asarray(weights[0], dtype=np.float64)
    width = w0.shape[0]
    mu = np.zeros(width)
    var = np.ones(width)
    mu_pre = w0.T @ mu
    var_pre = np.maximum((w0 * w0).T @ var, 1e-12)
    sigma_pre = np.sqrt(var_pre)
    al = fnp.asarray(mu_pre / sigma_pre, fnp.float32)
    phi = np.asarray(flops.stats.norm.pdf(al), float)
    Phi = np.asarray(flops.stats.norm.cdf(al), float)
    mu_h = mu_pre * Phi + sigma_pre * phi
    ez2 = (mu_pre**2 + var_pre) * Phi + mu_pre * sigma_pre * phi
    std_h = np.sqrt(np.maximum(ez2 - mu_h**2, 0.0))
    return mu_h, std_h


def forward_from_h0(h0: np.ndarray, weights: list[np.ndarray]) -> np.ndarray:
    h = h0
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    z = h @ weights[-1]
    return np.maximum(z, 0.0)


def prod_batch(weights: list[np.ndarray], k: int, rng_fnp: fnp.random.Generator) -> np.ndarray:
    m = k // 2
    u = rng_fnp.standard_normal((m, WIDTH), dtype=fnp.float32)
    x = fnp.concatenate([u, -u], axis=0)
    h = np.asarray(_whiten_fold(x, fnp.asarray(weights[0], fnp.float32)), float)
    return forward_from_h0(h, weights)


def l0_cov_batch(
    weights: list[np.ndarray], k: int, rng_np: np.random.Generator
) -> np.ndarray:
    mu_h, cov_h, _ = cov_prop_l0(weights)
    # Gaussian closure sample at L0 (K=2, not Hermite K=3)
    h0 = rng_np.multivariate_normal(mu_h, cov_h, size=k)
    h0 = np.maximum(h0, 0.0)  # clip negative — ad hoc, still biased
    return forward_from_h0(h0, weights)


def l0_mean_batch(
    weights: list[np.ndarray], k: int, rng_np: np.random.Generator
) -> np.ndarray:
    mu_h, std_h = mean_prop_l0_no_scipy(weights)
    h0 = mu_h + std_h * rng_np.standard_normal((k, WIDTH))
    h0 = np.maximum(h0, 0.0)
    return forward_from_h0(h0, weights)


def truth_final(weights: list[np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 7000)
    acc = np.zeros(WIDTH)
    done = 0
    while done < N_TRUTH:
        b = min(4096, N_TRUTH - done)
        x = rng.standard_normal((b, WIDTH))
        h = np.maximum(x @ weights[0], 0.0)
        for w in weights[1:-1]:
            h = np.maximum(h @ w, 0.0)
        acc += np.maximum(h @ weights[-1], 0.0).sum(0)
        done += b
    return acc / N_TRUTH


def main() -> None:
    mean_est = load_mean_estimator()
    print("=" * 72)
    print(f"L0 prior gate  k={K}  {len(SEEDS)} seeds × {B} batches")
    print("Hermite: NOT used — K=1/K=2 closed-form ReLU at L0 (see module docstring)")
    print("=" * 72)

    configs = ["prod", "l0_cov_gauss", "l0_mean_diag", "cv_meanprop"]
    totals = {c: [] for c in configs}

    for s in SEEDS:
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, float) for w in mlp.weights]
        truth = truth_final(weights, s)
        mp_final = np.asarray(mean_est.predict(mlp, BUDGET)[-1], float)

        mses = {c: [] for c in configs}
        for b in range(B):
            tag = b * 19 + s
            rng_fnp = fnp.random.default_rng(tag)
            rng_np = np.random.default_rng(tag + 3)
            prod_z = prod_batch(weights, K, rng_fnp)
            mses["prod"].append(float(np.mean((prod_z.mean(0) - truth) ** 2)))
            mses["l0_cov_gauss"].append(
                float(np.mean((l0_cov_batch(weights, K, rng_np).mean(0) - truth) ** 2))
            )
            mses["l0_mean_diag"].append(
                float(np.mean((l0_mean_batch(weights, K, rng_np).mean(0) - truth) ** 2))
            )
            mc_mean = prod_z.mean(0)
            # Blend toward full mean-prop final (oracle β from vector correlation)
            cg = mp_final - mp_final.mean()
            b_hat = float(np.dot(mc_mean - mc_mean.mean(), cg) / (np.dot(cg, cg) + 1e-30))
            cv = (1 - b_hat) * mc_mean + b_hat * mp_final
            mses["cv_meanprop"].append(float(np.mean((cv - truth) ** 2)))

        for c in configs:
            totals[c].append(float(np.mean(mses[c])))
        base = totals["prod"][-1]
        print(
            f"seed {s:2d}  "
            + "  ".join(f"{c}={totals[c][-1]/base:.2f}x" for c in configs if c != "prod")
        )

    print("\n" + "-" * 72)
    base_m = float(np.mean(totals["prod"]))
    print(f"{'config':<18} {'MSE':>12} {'vs prod':>10}")
    for c in configs:
        m = float(np.mean(totals[c]))
        print(f"{c:<18} {m:12.3e} {m/base_m:10.3f}x")

    # L0-only analytical accuracy
    print("\n--- L0 analytical vs MC truth (one layer, no whitening) ---")
    l0_mses = []
    for s in SEEDS[:5]:
        weights = [np.asarray(w, float) for w in build_mlp(WIDTH, DEPTH, s).weights]
        rng = np.random.default_rng(s)
        x = rng.standard_normal((N_TRUTH // 10, WIDTH))
        h0_true = np.maximum(x @ weights[0], 0.0).mean(0)
        mu_c, _, _ = cov_prop_l0(weights)
        mu_m, _ = mean_prop_l0_no_scipy(weights)
        l0_mses.append(("cov", float(np.mean((mu_c - h0_true) ** 2))))
        l0_mses.append(("mean", float(np.mean((mu_m - h0_true) ** 2))))
    print(f"  L0 mean MSE cov-prop: {np.mean([v for k,v in l0_mses if k=='cov']):.3e}")
    print(f"  L0 mean MSE mean-prop: {np.mean([v for k,v in l0_mses if k=='mean']):.3e}")

    print("\nVERDICT:")
    best = min((float(np.mean(totals[c])), c) for c in configs if c != "prod")
    if best[0] < 0.95 * base_m:
        print(f"  {best[1]} beats prod — revisit L0 prior")
    else:
        print("  L0 prior (K=1/K=2, no Hermite) does NOT beat prod — CLOSED")
        print("  Hermite/K=3 at L0 alone unlikely to help if K=2 Gaussian h0 fails")


if __name__ == "__main__":
    main()
