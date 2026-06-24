"""Owen-scrambled Sobol + fold-whiten (grader A/B candidate).

Gate: ``python scripts/gate_sobol_owen_package.py``
"""

from __future__ import annotations

import estimator as _est
import flopscope.numpy as fnp
from estimator import Estimator as _ProdEstimator

_LAMBDA = 1e11
_SOBOL_RM_EXTRA_S = 0.045


def _acklam_ppf(p: fnp.ndarray) -> fnp.ndarray:
    a = (
        fnp.float32(-3.969683028665376e01),
        fnp.float32(2.209460984245205e02),
        fnp.float32(-2.759285104469687e02),
        fnp.float32(1.383577518672690e02),
        fnp.float32(-3.066479806614716e01),
        fnp.float32(2.506628277459239e00),
    )
    b = (
        fnp.float32(-5.447609879822406e01),
        fnp.float32(1.615858368580409e02),
        fnp.float32(-1.556989798598866e02),
        fnp.float32(6.680654618783163e01),
        fnp.float32(-1.328068155288572e01),
    )
    c = (
        fnp.float32(-7.784894002430293e-03),
        fnp.float32(-3.223964580411365e-01),
        fnp.float32(-2.400758277161838e00),
        fnp.float32(-2.549732539343734e00),
        fnp.float32(4.374664141464968e00),
        fnp.float32(2.938163982698783e00),
    )
    d = (
        fnp.float32(7.784695709091636e-03),
        fnp.float32(3.224671290700398e-01),
        fnp.float32(2.445134137142996e00),
        fnp.float32(3.754408661907416e00),
    )
    plow = fnp.float32(0.02425)
    phigh = fnp.float32(1.0 - 0.02425)
    p = fnp.clip(p.astype(fnp.float32), fnp.float32(1e-6), fnp.float32(1.0 - 1e-6))
    q = p - fnp.float32(0.5)
    r = q * q
    x = (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
        * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + fnp.float32(1.0))
    )
    tail_lo = p < plow
    tail_hi = p > phigh
    pt = fnp.where(tail_lo, p, fnp.where(tail_hi, fnp.float32(1.0) - p, fnp.float32(0.5)))
    s = fnp.sqrt(fnp.float32(-2.0) * fnp.log(pt))
    xt = (
        (((((c[0] * s + c[1]) * s + c[2]) * s + c[3]) * s + c[4]) * s + c[5])
        / ((((d[0] * s + d[1]) * s + d[2]) * s + d[3]) * s + fnp.float32(1.0))
    )
    xt = fnp.where(tail_hi, -xt, xt)
    return fnp.where(tail_lo | tail_hi, xt, x)


def _scipy_sobol_normal(rng: fnp.random.Generator, n: int, width: int) -> fnp.ndarray:
    from scipy.stats import qmc

    seed = int(rng.integers(0, 2**31))
    eng = qmc.Sobol(d=width, scramble=True, seed=seed, bits=32)
    u = eng.random(n)
    p = fnp.clip(fnp.asarray(u, dtype=fnp.float32), fnp.float32(1e-6), fnp.float32(1.0 - 1e-6))
    return _acklam_ppf(p).astype(fnp.float32)


def _sample_inputs_sobol(rng: fnp.random.Generator, k: int, width: int) -> fnp.ndarray:
    u = _scipy_sobol_normal(rng, k // 2, width)
    return fnp.concatenate([u, -u], axis=0)


def _sample_count_sobol(budget: int, width: int, depth: int, **_: object) -> int:
    per_sample = depth * (2 * width * width + width)
    fixed = _est._WHITEN_FIXED_FLOPS
    flop_budget = int(_est._BUDGET_FRACTION * budget) - int(_LAMBDA * _SOBOL_RM_EXTRA_S)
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
    """Production fold-whiten path with scipy Owen Sobol draws."""

    def predict(self, mlp, budget):  # type: ignore[no-untyped-def]
        old_s, old_i = _est._sample_count, _est._sample_inputs
        _est._sample_count = _sample_count_sobol
        _est._sample_inputs = _sample_inputs_sobol
        try:
            return super().predict(mlp, budget)
        finally:
            _est._sample_count = old_s
            _est._sample_inputs = old_i
