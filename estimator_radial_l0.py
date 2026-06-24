"""Whitened antithetic MC + L0 radial ||u||² stratification (B′ gate winner).

Same FLOP budget as production ``estimator.py``; replaces i.i.d. Gaussian
half-batch draws with equal-count χ²_w radial tertiles and π-weighted stratum
means. Batch fold-Cholesky whitening is unchanged (Σ̂ from the same u used in
the forward).

Gate: ``scripts/gate_radial_l0.py`` — radial_same_k adj ~0.87× vs prod locally.
"""

from __future__ import annotations

import flopscope as flops
import flopscope.numpy as fnp
from whestbench import MLP, BaseEstimator, SetupContext

from estimator import (  # noqa: E402
    _ARRAY_BYTES_LIMIT,
    _BUDGET_FRACTION,
    _MAX_SAMPLES,
    _MIN_SAMPLES,
    _WHITEN_FIXED_FLOPS,
    _WORST_CASE_ITEMSIZE,
    _batch_gram,
    _cov_einsum_flops,
)

_N_STRATA = 3
_STRAT_PI = (fnp.float32(1.0 / 3.0),) * 3
# scipy.stats.chi2.ppf(1/3, 256), chi2.ppf(2/3, 256) — fixed at width=256
_CHI2_Q1 = fnp.float32(245.72547247304166)
_CHI2_Q2 = fnp.float32(265.1891269452155)


def _sample_count(budget: int, width: int, depth: int, **_: object) -> int:
    per_sample = depth * (2 * width * width + width)
    fixed = _WHITEN_FIXED_FLOPS
    flop_budget = int(_BUDGET_FRACTION * budget)
    k = (flop_budget - fixed) // max(per_sample, 1)
    for _ in range(6):
        cov = _cov_einsum_flops(k, width)
        k_new = (flop_budget - fixed - cov) // max(per_sample, 1)
        k_new = int(max(_MIN_SAMPLES, min(_MAX_SAMPLES, k_new)))
        k_new -= k_new & 1
        if k_new == k:
            break
        k = k_new
    max_k_by_bytes = _ARRAY_BYTES_LIMIT // max(width * _WORST_CASE_ITEMSIZE, 1)
    k = min(k, max_k_by_bytes)
    k = int(max(_MIN_SAMPLES, min(_MAX_SAMPLES, k)))
    return k - (k & 1)


def _sample_radial_antithetic(rng: fnp.random.Generator, k: int, width: int) -> fnp.ndarray:
    n_pairs = k // 2
    base = n_pairs // _N_STRATA
    rem = n_pairs % _N_STRATA
    blocks: list[fnp.ndarray] = []
    for s in range(_N_STRATA):
        n_s = base + (1 if s < rem else 0)
        if n_s == 0:
            continue
        lo = fnp.float32(s) / fnp.float32(_N_STRATA)
        hi = fnp.float32(s + 1) / fnp.float32(_N_STRATA)
        u_cdf = rng.uniform(lo, hi, size=n_s).astype(fnp.float32)
        r2 = _chi2_ppf(u_cdf, width)
        dirs = rng.standard_normal((n_s, width), dtype=fnp.float32)
        norms = fnp.sqrt(fnp.sum(dirs * dirs, axis=1, keepdims=True) + fnp.float32(1e-12))
        blocks.append(dirs / norms * fnp.sqrt(r2)[:, None])
    u = fnp.concatenate(blocks, axis=0)
    perm = rng.permutation(u.shape[0])
    u = u[perm]
    return fnp.concatenate([u, -u], axis=0)


def _chi2_ppf(p: fnp.ndarray, df: int) -> fnp.ndarray:
    """χ² df=256 inverse CDF via Wilson-Hilferty (fnp-only, width fixed)."""
    p = fnp.clip(p.astype(fnp.float32), fnp.float32(1e-6), fnp.float32(1.0 - 1e-6))
    z = flops.stats.norm.ppf(p).astype(fnp.float32)
    df_f = fnp.float32(df)
    t = fnp.float32(2.0) / (fnp.float32(9.0) * df_f)
    root = fnp.subtract(fnp.float32(1.0), t, dtype=fnp.float32)
    root = fnp.add(root, fnp.multiply(z, fnp.sqrt(t), dtype=fnp.float32), dtype=fnp.float32)
    cube = fnp.multiply(fnp.multiply(root, root, dtype=fnp.float32), root, dtype=fnp.float32)
    return fnp.multiply(df_f, cube, dtype=fnp.float32)


def _tertile_masks(r2: fnp.ndarray) -> tuple[fnp.ndarray, fnp.ndarray, fnp.ndarray]:
    return (
        r2 <= _CHI2_Q1,
        (r2 > _CHI2_Q1) & (r2 <= _CHI2_Q2),
        r2 > _CHI2_Q2,
    )


def _aggregate_stratified(y: fnp.ndarray, u: fnp.ndarray) -> fnp.ndarray:
    n = u.shape[0] // 2
    u_half = u[:n]
    r2 = fnp.sum(u_half * u_half, axis=1)
    out = fnp.zeros(y.shape[1], dtype=fnp.float32)
    for pi, mask in zip(_STRAT_PI, _tertile_masks(r2)):
        idx = fnp.nonzero(mask)[0]
        if idx.shape[0] == 0:
            continue
        idx_full = fnp.concatenate([idx, idx + n])
        out = fnp.add(out, fnp.multiply(pi, fnp.mean(y[idx_full], axis=0), dtype=fnp.float32), dtype=fnp.float32)
    return out


def _whiten_fold(x: fnp.ndarray, w0: fnp.ndarray) -> fnp.ndarray:
    n = x.shape[0] // 2
    u = x[:n]
    cov = _batch_gram(u)
    w = cov.shape[0]
    jitter = fnp.eye(w, dtype=fnp.float32) * fnp.float32(1e-6)
    L = fnp.linalg.cholesky(cov + jitter)
    w0_folded = fnp.linalg.solve(L.T, w0)
    return fnp.maximum(x @ w0_folded, 0.0)


class Estimator(BaseEstimator):
    """Radial L0 strat + fold-whiten antithetic MC."""

    def setup(self, ctx: SetupContext) -> None:
        pass

    def predict(self, mlp: MLP, budget: int) -> fnp.ndarray:
        rng = fnp.random.default_rng(mlp.seed)
        k = _sample_count(budget, mlp.width, mlp.depth)
        x = _sample_radial_antithetic(rng, k, mlp.width)
        h = _whiten_fold(x, mlp.weights[0])
        for w in mlp.weights[1:-1]:
            h = fnp.maximum(h @ w, 0.0)
        z = h @ mlp.weights[-1]
        y = fnp.maximum(z, 0.0)
        final_mean = _aggregate_stratified(y, x)
        return fnp.concatenate(
            [fnp.zeros((mlp.depth - 1, mlp.width)), final_mean[None, :]],
            axis=0,
        )
