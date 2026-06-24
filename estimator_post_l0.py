"""Whitened antithetic MC + post-hoc L0 ||u||² tertile stratification.

Same FLOP budget and i.i.d. Gaussian sampling as production ``estimator.py``;
replaces the plain batch mean with π-weighted stratum means over χ²_w cutpoints
on the half-batch inputs used for fold-whitening. No change to the forward map.

Gate: ``scripts/gate_strat_norm.py`` — post_l0 ~0.97× MSE on build_mlp locally;
``scripts/diag_radial_debug.py`` — 0.61× on whest MLP 8 (seed 42).
"""

from __future__ import annotations

import flopscope.numpy as fnp
from whestbench import MLP, BaseEstimator, SetupContext

from estimator import (  # noqa: E402
    _sample_count,
    _sample_inputs,
    _whiten_fold,
)

_STRAT_PI = (fnp.float32(1.0 / 3.0),) * 3
# scipy.stats.chi2.ppf(1/3, 256), chi2.ppf(2/3, 256) — fixed at width=256
_CHI2_Q1 = fnp.float32(245.72547247304166)
_CHI2_Q2 = fnp.float32(265.1891269452155)


def _tertile_masks(r2: fnp.ndarray) -> tuple[fnp.ndarray, fnp.ndarray, fnp.ndarray]:
    return (
        r2 <= _CHI2_Q1,
        (r2 > _CHI2_Q1) & (r2 <= _CHI2_Q2),
        r2 > _CHI2_Q2,
    )


def _aggregate_post_l0(y: fnp.ndarray, x: fnp.ndarray) -> fnp.ndarray:
    n = x.shape[0] // 2
    u_half = x[:n]
    r2 = fnp.sum(u_half * u_half, axis=1)
    out = fnp.zeros(y.shape[1], dtype=fnp.float32)
    for pi, mask in zip(_STRAT_PI, _tertile_masks(r2)):
        idx = fnp.nonzero(mask)[0]
        if idx.shape[0] == 0:
            continue
        idx_full = fnp.concatenate([idx, idx + n])
        out = fnp.add(out, fnp.multiply(pi, fnp.mean(y[idx_full], axis=0), dtype=fnp.float32), dtype=fnp.float32)
    return out


class Estimator(BaseEstimator):
    """Production whitened MC with post-stratified L0 norm aggregation."""

    def setup(self, ctx: SetupContext) -> None:
        pass

    def predict(self, mlp: MLP, budget: int) -> fnp.ndarray:
        rng = fnp.random.default_rng(mlp.seed)
        k = _sample_count(budget, mlp.width, mlp.depth)
        x = _sample_inputs(rng, k, mlp.width)
        h = _whiten_fold(x, mlp.weights[0])
        for w in mlp.weights[1:-1]:
            h = fnp.maximum(h @ w, 0.0)
        z = h @ mlp.weights[-1]
        y = fnp.maximum(z, 0.0)
        final_mean = _aggregate_post_l0(y, x)
        return fnp.concatenate(
            [fnp.zeros((mlp.depth - 1, mlp.width)), final_mean[None, :]],
            axis=0,
        )
