"""Grader A/B: prod radial IS + batch-observable cov shrink (cond-based α).

Tail-adaptive whitening from ``scripts/gate_tail_adaptive.py`` (``shrink_adapt``):
  cond = λ_max/λ_min of batch input Gram; α=0.02 if cond>3.0, α=0.01 if cond>2.6, else 0.
On easy batches this matches prod; shrink only when the pilot cov is ill-conditioned.

Local gate (8 seeds): mean adj **0.986×** vs prod — grader **3.045×10⁻⁷** (+9.0% vs 2.794) **REJECTED**; worse than fixed shrink 2.835.

Submit: ``whest submit --estimator submit_ab_shrink_adapt --watch`` — **graded CLOSED**
"""

from __future__ import annotations

import flopscope as flops
import flopscope.numpy as fnp
from whestbench import MLP, BaseEstimator, SetupContext

_BUDGET_FRACTION = 0.155
_MIN_SAMPLES = 32
_MAX_SAMPLES = 1_000_000
_ARRAY_BYTES_LIMIT = 100 * 1024 * 1024
_WORST_CASE_ITEMSIZE = 8
# prod fold-whiten + eigvalsh(cond) @ w=256
_WHITEN_FIXED_FLOPS = 50_397_439 + 22_369_621

_SYM_WW = flops.SymmetryGroup.symmetric(axes=(0, 1))
_N_STRATA = 3
_STRAT_PI = (fnp.float32(1.0 / 3.0),) * 3
_CHI2_Q1 = fnp.float32(245.72547247304166)
_CHI2_Q2 = fnp.float32(265.1891269452155)
_COND_LO = fnp.float32(2.6)
_COND_HI = fnp.float32(3.0)
_ALPHA_MID = fnp.float32(0.01)
_ALPHA_HI = fnp.float32(0.02)


def _cov_einsum_flops(k: int, width: int) -> int:
    return (k // 2) * width * width


def _batch_gram(x: fnp.ndarray) -> fnp.ndarray:
    n = x.shape[0]
    return fnp.einsum("ki,kj->ij", x, x, symmetry=_SYM_WW) / float(n)


def _shrink_alpha_from_cov(cov: fnp.ndarray) -> fnp.ndarray:
    eigs = fnp.linalg.eigvalsh(cov)
    eigs = fnp.maximum(eigs, fnp.float32(1e-12))
    cond = eigs[-1] / eigs[0]
    return fnp.where(
        cond > _COND_HI,
        _ALPHA_HI,
        fnp.where(cond > _COND_LO, _ALPHA_MID, fnp.float32(0.0)),
    )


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


def _chi2_ppf(p: fnp.ndarray, df: int) -> fnp.ndarray:
    p = fnp.clip(p.astype(fnp.float32), fnp.float32(1e-6), fnp.float32(1.0 - 1e-6))
    z = flops.stats.norm.ppf(p).astype(fnp.float32)
    df_f = fnp.float32(df)
    t = fnp.float32(2.0) / (fnp.float32(9.0) * df_f)
    root = fnp.subtract(fnp.float32(1.0), t, dtype=fnp.float32)
    root = fnp.add(root, fnp.multiply(z, fnp.sqrt(t), dtype=fnp.float32), dtype=fnp.float32)
    cube = fnp.multiply(fnp.multiply(root, root, dtype=fnp.float32), root, dtype=fnp.float32)
    return fnp.multiply(df_f, cube, dtype=fnp.float32)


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
    u = u[rng.permutation(u.shape[0])]
    return fnp.concatenate([u, -u], axis=0)


def _tertile_masks(r2: fnp.ndarray) -> tuple[fnp.ndarray, fnp.ndarray, fnp.ndarray]:
    return (
        r2 <= _CHI2_Q1,
        (r2 > _CHI2_Q1) & (r2 <= _CHI2_Q2),
        r2 > _CHI2_Q2,
    )


def _radial_is_weights(u_half: fnp.ndarray) -> fnp.ndarray:
    n_f = fnp.float32(u_half.shape[0])
    r2 = fnp.sum(u_half * u_half, axis=1)
    w = fnp.zeros(u_half.shape[0], dtype=fnp.float32)
    for pi, mask in zip(_STRAT_PI, _tertile_masks(r2)):
        nh = fnp.maximum(fnp.sum(mask.astype(fnp.float32)), fnp.float32(1.0))
        w = fnp.where(
            mask,
            fnp.multiply(pi, fnp.divide(n_f, nh, dtype=fnp.float32), dtype=fnp.float32),
            w,
        )
    return w


def _weighted_mean_antithetic(y: fnp.ndarray, w_half: fnp.ndarray) -> fnp.ndarray:
    w_full = fnp.concatenate([w_half, w_half], axis=0)
    denom = fnp.sum(w_full)
    return fnp.divide(
        fnp.sum(fnp.multiply(y, w_full[:, None], dtype=fnp.float32), axis=0),
        denom,
        dtype=fnp.float32,
    )


def _whiten_fold(x: fnp.ndarray, w0: fnp.ndarray) -> fnp.ndarray:
    n = x.shape[0] // 2
    u = x[:n]
    cov = _batch_gram(u)
    w = cov.shape[0]
    alpha = _shrink_alpha_from_cov(cov)
    one_m_a = fnp.subtract(fnp.float32(1.0), alpha, dtype=fnp.float32)
    cov = fnp.add(
        fnp.multiply(one_m_a, cov, dtype=fnp.float32),
        fnp.multiply(alpha, fnp.eye(w, dtype=fnp.float32), dtype=fnp.float32),
        dtype=fnp.float32,
    )
    jitter = fnp.eye(w, dtype=fnp.float32) * fnp.float32(1e-6)
    L = fnp.linalg.cholesky(cov + jitter)
    w0_folded = fnp.linalg.solve(L.T, w0)
    return fnp.maximum(x @ w0_folded, 0.0)


class Estimator(BaseEstimator):
    """Prod radial IS + cond-triggered cov shrink before Cholesky (grader A/B)."""

    def setup(self, ctx: SetupContext) -> None:
        pass

    def predict(self, mlp: MLP, budget: int) -> fnp.ndarray:
        rng = fnp.random.default_rng(mlp.seed)
        k = _sample_count(budget, mlp.width, mlp.depth)
        x = _sample_radial_antithetic(rng, k, mlp.width)
        h = _whiten_fold(x, mlp.weights[0])
        for w in mlp.weights[1:-1]:
            h = fnp.maximum(h @ w, 0.0)
        y = fnp.maximum(h @ mlp.weights[-1], 0.0)
        final_mean = _weighted_mean_antithetic(y, _radial_is_weights(x[: k // 2]))
        return fnp.concatenate(
            [fnp.zeros((mlp.depth - 1, mlp.width), dtype=fnp.float32), final_mean[None, :]],
            axis=0,
        )
