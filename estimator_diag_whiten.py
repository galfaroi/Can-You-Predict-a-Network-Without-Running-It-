"""Diagonal-only fold-whiten A/B candidate.

Gate: ``python scripts/gate_diag_whiten.py``
"""

from __future__ import annotations

import estimator as _est
import flopscope.numpy as fnp
from estimator import Estimator as _ProdEstimator


def _diag_cov_flops(k: int, width: int) -> int:
    return (k // 2) * width


def _whiten_fold_diag(x: fnp.ndarray, w0: fnp.ndarray) -> fnp.ndarray:
    n = x.shape[0] // 2
    u = x[:n]
    var = fnp.mean(u * u, axis=0)
    scale = fnp.reciprocal(fnp.sqrt(var + fnp.float32(1e-6)))
    return fnp.maximum(x @ (w0 * scale[:, None]), 0.0)


def _sample_count_diag(budget: int, width: int, depth: int, **_: object) -> int:
    per_sample = depth * (2 * width * width + width)
    fixed = 0
    flop_budget = int(_est._BUDGET_FRACTION * budget)
    k = (flop_budget - fixed) // max(per_sample, 1)
    for _ in range(6):
        cov = _diag_cov_flops(k, width)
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
    """Production path with diagonal whitening fold (scoped swap, prod-safe)."""

    def predict(self, mlp, budget):  # type: ignore[no-untyped-def]
        old_w, old_s = _est._whiten_fold, _est._sample_count
        _est._whiten_fold = _whiten_fold_diag
        _est._sample_count = _sample_count_diag
        try:
            return super().predict(mlp, budget)
        finally:
            _est._whiten_fold = old_w
            _est._sample_count = old_s
