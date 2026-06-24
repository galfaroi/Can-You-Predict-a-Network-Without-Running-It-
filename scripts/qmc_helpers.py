"""QMC / LHS / eigh helpers for local diagnostics (not used in production submit).

Production ``estimator.py`` is Gaussian + Cholesky fold-whiten only; closed
experiments (LHS, Sobol, eigh whitening) live here for gate and bench scripts.
"""

from __future__ import annotations

import flopscope as flops
import flopscope.numpy as fnp

_LAMBDA_FLOPS_PER_SEC = 1e11
_LHS_RM_EXTRA_S = 0.198
_LHS_RM_EXTRA_S_FAST = 0.121
_LHS_RM_EXTRA_S_CEIL = 0.070
_SOBOL_SCIPY_RM_EXTRA_S = 0.045
_EIGH_FLOP_COEF = 9.0


def _eigh_flops(width: int) -> int:
    return int(_EIGH_FLOP_COEF * width**3)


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


def _lhs_uniform_strata(rng: fnp.random.Generator, n: int, width: int) -> fnp.ndarray:
    base = fnp.arange(n, dtype=fnp.float32)[:, None]
    return (base + rng.random((n, width)).astype(fnp.float32)) / fnp.float32(n)


def _lhs_permute(rng: fnp.random.Generator, n: int, width: int) -> fnp.ndarray:
    return fnp.argsort(rng.random((n, width)).astype(fnp.float32), axis=0)


def _lhs_normal(rng: fnp.random.Generator, n: int, width: int) -> fnp.ndarray:
    cuts = _lhs_uniform_strata(rng, n, width)
    cuts = fnp.take_along_axis(cuts, _lhs_permute(rng, n, width), axis=0)
    cuts = fnp.clip(cuts, fnp.float32(1e-6), fnp.float32(1.0 - 1e-6))
    return flops.stats.norm.ppf(cuts).astype(fnp.float32)


def _lhs_normal_fast(rng: fnp.random.Generator, n: int, width: int) -> fnp.ndarray:
    cuts = _lhs_uniform_strata(rng, n, width)
    cuts = fnp.take_along_axis(cuts, _lhs_permute(rng, n, width), axis=0)
    cuts = fnp.clip(cuts, fnp.float32(1e-6), fnp.float32(1.0 - 1e-6))
    return _acklam_ppf(cuts).astype(fnp.float32)


def _lhs_normal_ceil(rng: fnp.random.Generator, n: int, width: int) -> fnp.ndarray:
    import numpy as np

    rng_np = np.random.default_rng(int(rng.integers(0, 2**31)))
    cuts = (np.arange(n, dtype=np.float64)[:, None] + rng_np.random((n, width))) / n
    perm = np.stack([rng_np.permutation(n) for _ in range(width)], axis=1)
    cuts = np.clip(cuts[perm, np.arange(width)], 1e-6, 1.0 - 1e-6)
    return _acklam_ppf(fnp.asarray(cuts, dtype=fnp.float32)).astype(fnp.float32)


def _scipy_sobol_normal(rng: fnp.random.Generator, n: int, width: int) -> fnp.ndarray:
    from scipy.stats import qmc

    seed = int(rng.integers(0, 2**31))
    eng = qmc.Sobol(d=width, scramble=True, seed=seed, bits=32)
    u = eng.random(n)
    p = fnp.clip(fnp.asarray(u, dtype=fnp.float32), fnp.float32(1e-6), fnp.float32(1.0 - 1e-6))
    return _acklam_ppf(p).astype(fnp.float32)


def sample_count_qmc(
    budget: int,
    width: int,
    depth: int,
    *,
    sampler: str,
    whiten_fixed: int,
    cov_flops_fn,
) -> int:
    """Budget solver with QMC residual wall-time trim (diagnostics only)."""
    from estimator import _BUDGET_FRACTION, _MAX_SAMPLES, _MIN_SAMPLES  # noqa: WPS433

    per_sample = depth * (2 * width * width + width)
    flop_budget = int(_BUDGET_FRACTION * budget)
    if sampler == "lhs":
        flop_budget -= int(_LAMBDA_FLOPS_PER_SEC * _LHS_RM_EXTRA_S)
    elif sampler == "lhs_fast":
        flop_budget -= int(_LAMBDA_FLOPS_PER_SEC * _LHS_RM_EXTRA_S_FAST)
    elif sampler == "lhs_ceil":
        flop_budget -= int(_LAMBDA_FLOPS_PER_SEC * _LHS_RM_EXTRA_S_CEIL)
    elif sampler == "scipy_sobol":
        flop_budget -= int(_LAMBDA_FLOPS_PER_SEC * _SOBOL_SCIPY_RM_EXTRA_S)
    k = (flop_budget - whiten_fixed) // max(per_sample, 1)
    for _ in range(6):
        cov = cov_flops_fn(k, width)
        k_new = (flop_budget - whiten_fixed - cov) // max(per_sample, 1)
        k_new = int(max(_MIN_SAMPLES, min(_MAX_SAMPLES, k_new)))
        k_new -= k_new & 1
        if k_new == k:
            break
        k = k_new
    max_k = (100 * 1024 * 1024) // max(width * 8, 1)
    k = min(k, max_k)
    k = int(max(_MIN_SAMPLES, min(_MAX_SAMPLES, k)))
    return k - (k & 1)
