"""Unscented Transform (UT) propagation from N(0, I) through the full MLP.

Baseline for A/B vs production whitened MC.  At each layer: build 2n+1 sigma
points from (mu, Sigma), apply ReLU(W @ ·), form the next Gaussian via weighted
moments.  Uses fixed spread (n + λ = 3) and **uniform weights** 1/(2n+1) so
high-dimensional layers stay numerically stable (standard UT central weights
are strongly negative at n=256 and blow up the covariance).

Input: x ~ N(0, I) — same as grader ground truth (no batch whitening).

Gate: ``python scripts/gate_ut_vs_prod.py``
"""

from __future__ import annotations

import math

import flopscope.numpy as fnp
from whestbench import BaseEstimator, MLP, SetupContext

_UT_SPREAD = 3.0  # n + λ; sigma points at mu ± columns of sqrt(3·Sigma)
_COV_JITTER = fnp.float32(1e-3)
_COV_RESCALE_THRESHOLD = 1e4


def _equal_weights(n: int) -> fnp.ndarray:
    w = fnp.float32(1.0 / (2 * n + 1))
    return fnp.full(2 * n + 1, w, dtype=fnp.float32)


def _psd_cov(cov: fnp.ndarray) -> fnp.ndarray:
    cov = fnp.multiply(cov + cov.T, fnp.float32(0.5))
    eigvals, eigvecs = fnp.linalg.eigh(cov)
    eigvals = fnp.maximum(eigvals, _COV_JITTER)
    scaled = fnp.multiply(eigvecs, eigvals)
    return scaled @ eigvecs.T


def _maybe_rescale(mu: fnp.ndarray, cov: fnp.ndarray, log_scale: float) -> tuple[fnp.ndarray, fnp.ndarray, float]:
    max_var = float(fnp.max(fnp.diag(cov)))
    if max_var > _COV_RESCALE_THRESHOLD:
        s = float(fnp.sqrt(max_var / _COV_RESCALE_THRESHOLD))
        mu = mu / fnp.float32(s)
        cov = cov / fnp.float32(s * s)
        log_scale += math.log(s)
    return mu, cov, log_scale


def _sigma_points(mu: fnp.ndarray, cov: fnp.ndarray) -> fnp.ndarray:
    n = int(mu.shape[0])
    cov_s = _psd_cov(cov)
    jitter = fnp.eye(n, dtype=fnp.float32) * _COV_JITTER
    root = fnp.linalg.cholesky(cov_s * fnp.float32(_UT_SPREAD) + jitter)
    pts = fnp.empty((2 * n + 1, n), dtype=fnp.float32)
    pts[0] = mu
    for i in range(n):
        col = root[:, i]
        pts[i + 1] = mu + col
        pts[i + 1 + n] = mu - col
    return pts


def _weighted_moments(points: fnp.ndarray, w: fnp.ndarray) -> tuple[fnp.ndarray, fnp.ndarray]:
    mu = fnp.sum(w[:, None] * points, axis=0)
    diff = points - mu[None, :]
    # Equal weights: sample covariance (stable vs negative central UT weights at n=256).
    n_pts = fnp.float32(points.shape[0])
    cov = (diff.T @ diff) / n_pts
    return mu, _psd_cov(cov)


def _ut_relu_layer(
    mu: fnp.ndarray,
    cov: fnp.ndarray,
    weight: fnp.ndarray,
    w: fnp.ndarray,
    log_scale: float,
) -> tuple[fnp.ndarray, fnp.ndarray, float]:
    mu, cov, log_scale = _maybe_rescale(mu, cov, log_scale)
    sigma = _sigma_points(mu, cov)
    post = fnp.maximum(sigma @ weight, fnp.float32(0.0))
    mu_y, cov_y = _weighted_moments(post, w)
    return mu_y, cov_y, log_scale


def _ut_forward(weights: list[fnp.ndarray]) -> fnp.ndarray:
    n = int(weights[0].shape[0])
    mu = fnp.zeros(n, dtype=fnp.float32)
    cov = fnp.eye(n, dtype=fnp.float32)
    w = _equal_weights(n)
    log_scale = 0.0
    rows: list[fnp.ndarray] = []
    for wt in weights:
        mu, cov, log_scale = _ut_relu_layer(mu, cov, wt, w, log_scale)
        rows.append(mu * fnp.float32(math.exp(log_scale)))
    return fnp.stack(rows, axis=0)


class Estimator(BaseEstimator):
    """Full-depth unscented propagation (uniform-weight UT); fnp-only."""

    def setup(self, ctx: SetupContext) -> None:
        pass

    def predict(self, mlp: MLP, budget: int) -> fnp.ndarray:
        del budget
        weights = [fnp.asarray(w, dtype=fnp.float32) for w in mlp.weights]
        return _ut_forward(weights)
