"""Grader A/B: adaptive MC budget by entropy_rank@L8 (easy/mid/hard).

Adj-policy from ``gate_adaptive_k_rank.py`` v2 (local 0.921× adj):
  probe k=256 raw Gaussian → entropy_rank of activations after layer 8
  high e8 → easy → frac=0.10 (save util)
  mid/low e8 → frac=0.155 (prod)

Fixed tercile cuts from **fnp** probe on build_mlp seeds 0..19 (same path as predict):
  p33=37.3226, p67=39.9272  (higher e8 = easier → frac=0.10)

Grader public **2026-07-10:** **2.852×10⁻⁷** adjusted — **REJECTED** (+2.1% vs prod 2.794).
Local gate was 0.921× adj — reversed on public split (same class as frac150).

Submit (do not promote):
  whest submit --estimator submit_adaptive_k/estimator.py --watch
  # or: whest submit --estimator submit_adaptive_k --watch
"""

from __future__ import annotations

import flopscope as flops
import flopscope.numpy as fnp
from whestbench import MLP, BaseEstimator, SetupContext

_FRAC_EASY = 0.100
_FRAC_DEFAULT = 0.155
_MIN_SAMPLES = 32
_MAX_SAMPLES = 1_000_000
_ARRAY_BYTES_LIMIT = 100 * 1024 * 1024
_WORST_CASE_ITEMSIZE = 8
_WHITEN_FIXED_FLOPS = 50_397_439

_PROBE_K = 256
_PROBE_LAYERS = 9  # matmuls for activations after L0..L8
# Fixed cuts from fnp probe on build_mlp seeds 0..19 (same RNG as predict)
_ENT_P33 = 37.3226
_ENT_P67 = 39.9272

_SYM_WW = flops.SymmetryGroup.symmetric(axes=(0, 1))
_N_STRATA = 3
_STRAT_PI = (fnp.float32(1.0 / 3.0),) * 3
_CHI2_Q1 = fnp.float32(245.72547247304166)
_CHI2_Q2 = fnp.float32(265.1891269452155)


def _cov_einsum_flops(k: int, width: int) -> int:
    return (k // 2) * width * width


def _probe_flops(width: int, k_probe: int = _PROBE_K) -> int:
    per = 2 * width * width + width
    return k_probe * _PROBE_LAYERS * per


def _batch_gram(x: fnp.ndarray) -> fnp.ndarray:
    n = x.shape[0]
    return fnp.einsum("ki,kj->ij", x, x, symmetry=_SYM_WW) / float(n)


def _sample_count(
    budget: int,
    width: int,
    depth: int,
    *,
    frac: float,
    reserved: int = 0,
) -> int:
    per_sample = depth * (2 * width * width + width)
    fixed = _WHITEN_FIXED_FLOPS
    flop_budget = int(frac * budget) - int(reserved)
    if flop_budget <= fixed:
        return _MIN_SAMPLES - (_MIN_SAMPLES & 1)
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
    jitter = fnp.eye(w, dtype=fnp.float32) * fnp.float32(1e-6)
    L = fnp.linalg.cholesky(cov + jitter)
    w0_folded = fnp.linalg.solve(L.T, w0)
    return fnp.maximum(x @ w0_folded, 0.0)


def _entropy_rank_from_acts(h: fnp.ndarray) -> float:
    """Spectral entropy rank of batch activations (fnp-only)."""
    n = float(h.shape[0])
    mean = fnp.sum(h, axis=0) / fnp.float32(n)
    hc = h - mean
    cov = (hc.T @ hc) / fnp.float32(n)
    evals = fnp.linalg.eigvalsh(cov)
    evals = fnp.maximum(evals, fnp.float32(0.0))
    s = float(fnp.sum(evals))
    if s <= 0.0:
        return 0.0
    p = fnp.clip(evals / fnp.float32(s), fnp.float32(1e-30), fnp.float32(1.0))
    return float(fnp.exp(-fnp.sum(p * fnp.log(p))))


def _probe_entropy_l8(weights: list, rng: fnp.random.Generator, width: int) -> float:
    """Raw antithetic Gaussian → entropy_rank after layer 8 (no whitening)."""
    k = _PROBE_K - (_PROBE_K & 1)
    n = k // 2
    u = rng.standard_normal((n, width), dtype=fnp.float32)
    x = fnp.concatenate([u, -u], axis=0)
    h = fnp.maximum(x @ weights[0], 0.0)
    # layers 1..8 inclusive → activations after L8
    for w in weights[1:9]:
        h = fnp.maximum(h @ w, 0.0)
    return _entropy_rank_from_acts(h)


def _frac_from_entropy(e8: float) -> float:
    """Higher entropy_rank @ L8 → easier → lower frac (adj-policy)."""
    if e8 > _ENT_P67:
        return _FRAC_EASY
    return _FRAC_DEFAULT


class Estimator(BaseEstimator):
    """Prod radial IS + adj-policy adaptive frac via entropy_rank@L8."""

    def setup(self, ctx: SetupContext) -> None:
        pass

    def predict(self, mlp: MLP, budget: int) -> fnp.ndarray:
        width = mlp.width
        reserved = _probe_flops(width)
        rng_probe = fnp.random.default_rng(mlp.seed + 999)
        e8 = _probe_entropy_l8(mlp.weights, rng_probe, width)
        frac = _frac_from_entropy(e8)
        k = _sample_count(budget, width, mlp.depth, frac=frac, reserved=reserved)

        rng = fnp.random.default_rng(mlp.seed)
        x = _sample_radial_antithetic(rng, k, width)
        h = _whiten_fold(x, mlp.weights[0])
        for w in mlp.weights[1:-1]:
            h = fnp.maximum(h @ w, 0.0)
        y = fnp.maximum(h @ mlp.weights[-1], 0.0)
        final_mean = _weighted_mean_antithetic(y, _radial_is_weights(x[: k // 2]))
        return fnp.concatenate(
            [fnp.zeros((mlp.depth - 1, width), dtype=fnp.float32), final_mean[None, :]],
            axis=0,
        )
