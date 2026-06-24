"""Cholesky fold-whiten A/B candidate (flopscope linalg guide).

Gate: ``python scripts/gate_cholesky_whiten.py``
"""

from __future__ import annotations

import estimator as _est
import flopscope.numpy as fnp
from estimator import Estimator as _ProdEstimator, _batch_gram

_CHOLESKY_FIXED_FLOPS = 50_397_439


def _whiten_fold_chol(x: fnp.ndarray, w0: fnp.ndarray) -> fnp.ndarray:
    n = x.shape[0] // 2
    u = x[:n]
    cov = _batch_gram(u)
    w = cov.shape[0]
    jitter = fnp.eye(w, dtype=fnp.float32) * fnp.float32(1e-6)
    L = fnp.linalg.cholesky(cov + jitter)
    w0_folded = fnp.linalg.solve(L.T, w0)
    return fnp.maximum(x @ w0_folded, 0.0)


def _sample_count_chol(budget: int, width: int, depth: int, **_: object) -> int:
    per_sample = depth * (2 * width * width + width)
    fixed = _CHOLESKY_FIXED_FLOPS
    flop_budget = int(_est._BUDGET_FRACTION * budget)
    k = (flop_budget - fixed) // max(per_sample, 1)
    for _ in range(6):
        cov = _est._cov_einsum_flops(k, width)
        k_new = (flop_budget - fixed - cov) // max(per_sample, 1)
        k_new = int(max(_est._MIN_SAMPLES, min(_est._MAX_SAMPLES, k_new)))
        k_new -= k_new & 1
        if k_new == k:
            break
        k = k_new
    max_k = _est._ARRAY_BYTES_LIMIT // max(width * _est._WORST_CASE_ITEMSIZE, 1)
    k = min(k, max_k)
    k = int(max(_est._MIN_SAMPLES, min(_est._MAX_SAMPLES, k)))
    return k - (k & 1)


class Estimator(_ProdEstimator):
    """Production path with Cholesky whitening fold (scoped swap, prod-safe)."""

    def predict(self, mlp, budget):  # type: ignore[no-untyped-def]
        old_w, old_s = _est._whiten_fold, _est._sample_count
        _est._whiten_fold = _whiten_fold_chol
        _est._sample_count = _sample_count_chol
        try:
            return super().predict(mlp, budget)
        finally:
            _est._whiten_fold = old_w
            _est._sample_count = old_s
