"""Finite-width / analytical-ceiling diagnostic.

Measures, at the SCORED final layer, how much head-room an analytical
(Gaussian-closure) estimator could ever have — independent of how we propagate
moments. We feed the *true* per-neuron final pre-activation moments (from a
massive MC run) into the exact ReLU-Gaussian mean formula and compare against
the true E[ReLU].

Key questions answered:
  1. Infinite-width signal: how far is the truth from the width->inf constant?
     (He-init -> every neuron mean = sqrt(1/pi); deviation IS the finite-width signal)
  2. Gaussian-closure ceiling: with TRUE mu_i, sigma_i, how close is the exact
     ReLU-Gaussian formula to the true mean? (lower bound on any closure method)
  3. Non-Gaussianity: skew / excess-kurtosis of the final pre-activations.

Run: python scripts/diag_finite_width.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_erf = np.vectorize(math.erf)  # scipy-free; only ever applied to (width,) vectors

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
SEEDS = [0, 1, 2, 3, 4, 5]
N = 1_500_000
CHUNK = 50_000


def _norm_pdf(a: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi)


def _norm_cdf(a: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + _erf(a / math.sqrt(2.0)))


def _relu_gauss_mean(mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Exact E[ReLU(z)] for z ~ N(mu, var) (per neuron)."""
    sigma = np.sqrt(np.maximum(var, 1e-30))
    alpha = mu / sigma
    return mu * _norm_cdf(alpha) + sigma * _norm_pdf(alpha)


def _relu_gram_charlier_mean(
    mu: np.ndarray, var: np.ndarray, skew: np.ndarray, exkurt: np.ndarray
) -> np.ndarray:
    """E[ReLU(z)] under a 4-moment Gram-Charlier A density (captures skew+kurtosis).

    z = mu + sigma * xi, xi standardized with skew g3, excess-kurtosis g4.
    f(xi) = phi(xi) [1 + (g3/6) He3(xi) + (g4/24) He4(xi)].
    Numerically integrated on a shared grid; trivial cost (vectorized over neurons).
    """
    sigma = np.sqrt(np.maximum(var, 1e-30))
    alpha = mu / sigma  # (width,)

    xi = np.linspace(-14.0, 14.0, 6001)
    dxi = xi[1] - xi[0]
    phi = _norm_pdf(xi)
    He3 = xi**3 - 3.0 * xi
    He4 = xi**4 - 6.0 * xi**2 + 3.0

    corr = 1.0 + (skew[:, None] / 6.0) * He3[None, :] + (exkurt[:, None] / 24.0) * He4[None, :]
    f = phi[None, :] * corr  # (width, grid)
    relu = np.maximum(xi[None, :] + alpha[:, None], 0.0)  # (width, grid)
    integral = (relu * f).sum(axis=1) * dxi
    return sigma * integral


def _accumulate(weights: list[np.ndarray], seed: int):
    """Stream N inputs; collect moments of the final pre-activation z_L."""
    rng = np.random.default_rng(seed + 9999)
    w_last = weights[-1]
    hidden = weights[:-1]
    width = weights[0].shape[0]

    n = 0
    s_relu = np.zeros(width)  # sum ReLU(z_L)   -> truth mean
    s1 = np.zeros(width)      # sum z
    s2 = np.zeros(width)      # sum z^2
    s3 = np.zeros(width)      # sum z^3
    s4 = np.zeros(width)      # sum z^4

    remaining = N
    while remaining > 0:
        b = min(CHUNK, remaining)
        x = rng.standard_normal((b, width)).astype(np.float32)
        for w in hidden:
            x = np.maximum(x @ w, 0.0)
        z = (x @ w_last).astype(np.float64)  # final pre-activation (b, width)

        s_relu += np.maximum(z, 0.0).sum(0)
        s1 += z.sum(0)
        s2 += (z * z).sum(0)
        s3 += (z**3).sum(0)
        s4 += (z**4).sum(0)
        n += b
        remaining -= b

    truth = s_relu / n
    mu = s1 / n
    m2 = s2 / n - mu**2
    m3 = s3 / n - 3 * mu * (s2 / n) + 2 * mu**3
    m4 = s4 / n - 4 * mu * (s3 / n) + 6 * mu**2 * (s2 / n) - 3 * mu**4
    var = np.maximum(m2, 1e-30)
    skew = m3 / var**1.5
    exkurt = m4 / var**2 - 3.0
    return truth, mu, var, skew, exkurt


def main() -> None:
    inf_width_const = math.sqrt(1.0 / math.pi)  # He-init width->inf per-neuron mean

    print(f"Finite-width diagnostic | N={N:,} per seed, depth={DEPTH}, width={WIDTH}")
    print(f"Infinite-width prediction (He): every neuron mean = sqrt(1/pi) = {inf_width_const:.4f}\n")

    rows = []
    for s in SEEDS:
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, dtype=np.float32) for w in mlp.weights]
        truth, mu, var, skew, exkurt = _accumulate(weights, s)

        # cache moments so we can iterate on closures without re-running MC
        np.savez(ROOT / "scripts" / f"_fw_moments_seed{s}.npz",
                 truth=truth, mu=mu, var=var, skew=skew, exkurt=exkurt)

        g_gauss = _relu_gauss_mean(mu, var)                       # 2-moment closure
        g_gc = _relu_gram_charlier_mean(mu, var, skew, exkurt)    # 4-moment closure

        mse_inf = float(np.mean((inf_width_const - truth) ** 2))
        mse_gauss = float(np.mean((g_gauss - truth) ** 2))
        mse_gc = float(np.mean((g_gc - truth) ** 2))

        rows.append((s, mse_inf, mse_gauss, mse_gc,
                     float(np.mean(np.abs(skew))), float(np.mean(np.abs(exkurt)))))

        print(f"seed {s}: truth mean={truth.mean():.4f} std={truth.std():.4f}")
        print(f"   MSE vs inf-width const      : {mse_inf:.3e}   (finite-width signal to predict)")
        print(f"   MSE Gaussian closure (2-mom): {mse_gauss:.3e}   (ceiling, exact mu/sigma)")
        print(f"   MSE Gram-Charlier   (4-mom) : {mse_gc:.3e}   (ceiling, exact mu/sigma/skew/kurt)")
        print(f"   |skew| mean={np.mean(np.abs(skew)):.3f}   |exkurt| mean={np.mean(np.abs(exkurt)):.3f}\n")

    inf = np.mean([r[1] for r in rows])
    g2 = np.mean([r[2] for r in rows])
    g4 = np.mean([r[3] for r in rows])
    print("=" * 70)
    print("SUMMARY (mean over seeds)")
    print(f"  MSE vs infinite-width const   : {inf:.3e}")
    print(f"  MSE Gaussian-closure ceiling  : {g2:.3e}   ({g2/3.357e-7:.2f}x current best 3.357e-7)")
    print(f"  MSE Gram-Charlier ceiling     : {g4:.3e}   ({g4/3.357e-7:.2f}x current best 3.357e-7)")
    print(f"  mean |skew|={np.mean([r[4] for r in rows]):.3f}  mean |exkurt|={np.mean([r[5] for r in rows]):.3f}")


if __name__ == "__main__":
    main()
