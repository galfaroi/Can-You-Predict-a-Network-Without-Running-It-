"""E gate: layer-wise particle / SMC paths vs production whitened MC.

Offline gate for sequential-MC ideas (transcript option E):

  prod              — i.i.d. antithetic + fold-whiten + plain mean
  particles_sanity  — explicit half-batch particles, w=1 (must match prod)
  smc_l0_tilt       — L0 radial stratified q with explicit IS weights
  smc_l0_resample   — L0 tilt + one systematic resample if ESS/n < 0.5, re-forward
  smc_pivot_is      — L0 tilt + pivot resample at hidden layers 8/16/24 (tail only)
  smc_pivot_plain   — w=1 pivot resample (negative control; adds resampling noise)

Tracks ESS vs depth (constant under deterministic layers for fixed weights).

Run: python scripts/gate_layer_particles.py
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from estimator import (  # noqa: E402
    _BUDGET_FRACTION,
    _WHITEN_FIXED_FLOPS,
    _cov_einsum_flops,
    _sample_count,
)
from gate_radial_l0 import (  # noqa: E402
    fold_w0_from_u,
    forward_from_x,
    sample_iid_antithetic,
    sample_radial_antithetic,
)
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC  # noqa: E402
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
SEEDS = list(range(10))
BATCHES = 12
N_TRUTH = 60_000
CHUNK = 4096
N_STRATA = 3
STRAT_PI = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
_CHI2_Q1 = float(chi2.ppf(1 / 3, WIDTH))
_CHI2_Q2 = float(chi2.ppf(2 / 3, WIDTH))
PIVOT_LAYERS = (8, 16, 24)
ESS_THRESH = 0.5
PASS_RATIO = 0.97


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def flops_prod(k: int) -> int:
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def adj_proxy(mse: float, flops: int, rm_s: float = 0.0) -> float:
    util = (flops + _LAMBDA_FLOPS_PER_SEC * rm_s) / BUDGET
    return mse * max(0.1, util)


def truth_final(weights: list[np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 9000)
    acc = np.zeros(WIDTH, dtype=np.float64)
    done = 0
    while done < N_TRUTH:
        b = min(CHUNK, N_TRUTH - done)
        x = rng.standard_normal((b, WIDTH))
        h = np.maximum(x @ weights[0], 0.0)
        for wt in weights[1:-1]:
            h = np.maximum(h @ wt, 0.0)
        acc += np.maximum(h @ weights[-1], 0.0).sum(0)
        done += b
    return acc / N_TRUTH


def chi2_tertile_masks(r2: np.ndarray) -> list[np.ndarray]:
    return [r2 <= _CHI2_Q1, (r2 > _CHI2_Q1) & (r2 <= _CHI2_Q2), r2 > _CHI2_Q2]


def ess(w: np.ndarray) -> float:
    w = np.asarray(w, dtype=np.float64)
    s = float(w.sum())
    if s <= 0:
        return 0.0
    return (s * s) / float(np.sum(w * w))


def ess_profile(w_half: np.ndarray, n_layers: int) -> list[float]:
    """Under deterministic layers, weights are unchanged — replicate for each layer."""
    e = ess(w_half)
    return [e] * n_layers


def radial_is_weights(u: np.ndarray) -> np.ndarray:
    """Unbiased weights for equal-count radial tertile sampling (half-batch u)."""
    n = u.shape[0]
    r2 = np.sum(u * u, axis=1)
    w = np.zeros(n, dtype=np.float64)
    for pi, mask in zip(STRAT_PI, chi2_tertile_masks(r2)):
        nh = int(np.count_nonzero(mask))
        if nh > 0:
            w[mask] = pi * n / nh
    return w


def systematic_resample(w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = w.shape[0]
    p = w / w.sum()
    cdf = np.cumsum(p)
    u0 = rng.uniform(0.0, 1.0 / n)
    positions = u0 + np.arange(n, dtype=np.float64) / n
    return np.searchsorted(cdf, positions, side="left").astype(np.int64)


def weighted_mean_antithetic(y: np.ndarray, w_half: np.ndarray) -> np.ndarray:
    w_full = np.concatenate([w_half, w_half])
    return (y * w_full[:, None]).sum(0) / w_full.sum()


def forward_to_hidden(
    weights: list[np.ndarray],
    x: np.ndarray,
    w0_fold: np.ndarray,
    hidden_idx: int,
) -> np.ndarray:
    """Hidden activations after hidden layer ``hidden_idx`` (0 = after L0 whiten+relu)."""
    h = np.maximum(x @ w0_fold, 0.0)
    if hidden_idx == 0:
        return h
    for li in range(1, hidden_idx + 1):
        h = np.maximum(h @ weights[li], 0.0)
    return h


def forward_tail(weights: list[np.ndarray], h: np.ndarray, from_hidden: int) -> np.ndarray:
    for li in range(from_hidden + 1, len(weights) - 1):
        h = np.maximum(h @ weights[li], 0.0)
    z = h @ weights[-1]
    return np.maximum(z, 0.0)


@dataclass
class RunStats:
    pred: np.ndarray
    ess_layers: list[float]
    n_resamples: int


def estimate_prod(weights: list[np.ndarray], k: int, seed: int) -> RunStats:
    rng = np.random.default_rng(seed)
    x, u = sample_iid_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    y = forward_from_x(weights, x, w0_fold)
    w_half = np.ones(u.shape[0], dtype=np.float64)
    return RunStats(y.mean(0), ess_profile(w_half, DEPTH), 0)


def estimate_particles_sanity(weights: list[np.ndarray], k: int, seed: int) -> RunStats:
    """Explicit particle loop — must match prod."""
    rng = np.random.default_rng(seed)
    x, u = sample_iid_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    n = u.shape[0]
    acc = np.zeros(WIDTH, dtype=np.float64)
    for i in range(n):
        xi = np.vstack([u[i : i + 1], -u[i : i + 1]])
        yi = forward_from_x(weights, xi, w0_fold)
        acc += yi.mean(0)
    pred = acc / n
    w_half = np.ones(n, dtype=np.float64)
    return RunStats(pred, ess_profile(w_half, DEPTH), 0)


def estimate_smc_l0_tilt(weights: list[np.ndarray], k: int, seed: int) -> RunStats:
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    y = forward_from_x(weights, x, w0_fold)
    w_half = radial_is_weights(u)
    return RunStats(weighted_mean_antithetic(y, w_half), ess_profile(w_half, DEPTH), 0)


def estimate_smc_l0_resample(weights: list[np.ndarray], k: int, seed: int) -> RunStats:
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w_half = radial_is_weights(u)
    n_res = 0
    if ess(w_half) < ESS_THRESH * u.shape[0]:
        idx = systematic_resample(w_half, rng)
        u = u[idx]
        x = np.vstack([u, -u])
        w_half = np.ones(u.shape[0], dtype=np.float64)
        n_res = 1
    w0_fold = fold_w0_from_u(u, weights[0])
    y = forward_from_x(weights, x, w0_fold)
    pred = y.mean(0) if n_res else weighted_mean_antithetic(y, w_half)
    return RunStats(pred, ess_profile(w_half, DEPTH), n_res)


def estimate_smc_pivot(
    weights: list[np.ndarray],
    k: int,
    seed: int,
    *,
    use_l0_tilt: bool,
) -> RunStats:
    rng = np.random.default_rng(seed)
    if use_l0_tilt:
        x, u = sample_radial_antithetic(rng, k)
        w_half = radial_is_weights(u)
    else:
        x, u = sample_iid_antithetic(rng, k)
        w_half = np.ones(u.shape[0], dtype=np.float64)

    w0_fold = fold_w0_from_u(u, weights[0])
    n = u.shape[0]
    n_res = 0
    h = np.maximum(x @ w0_fold, 0.0)
    pivot_set = set(PIVOT_LAYERS)

    for li in range(1, len(weights) - 1):
        h = np.maximum(h @ weights[li], 0.0)
        if li not in pivot_set:
            continue
        if ess(w_half) >= ESS_THRESH * n:
            continue
        idx = systematic_resample(w_half, rng)
        u = u[idx]
        w_half = np.ones(n, dtype=np.float64)
        h = h[np.concatenate([idx, idx + n])]
        n_res += 1

    z = h @ weights[-1]
    y = np.maximum(z, 0.0)
    return RunStats(y.mean(0), ess_profile(w_half, DEPTH), n_res)


def main() -> None:
    k = _sample_count(BUDGET, WIDTH, DEPTH)
    f_prod = flops_prod(k)

    estimators = {
        "prod": lambda w, s: estimate_prod(w, k, s),
        "particles_sanity": lambda w, s: estimate_particles_sanity(w, k, s),
        "smc_l0_tilt": lambda w, s: estimate_smc_l0_tilt(w, k, s),
        "smc_l0_resample": lambda w, s: estimate_smc_l0_resample(w, k, s),
        "smc_pivot_is": lambda w, s: estimate_smc_pivot(w, k, s, use_l0_tilt=True),
        "smc_pivot_plain": lambda w, s: estimate_smc_pivot(w, k, s, use_l0_tilt=False),
    }

    print("=" * 78)
    print("E gate — layer-wise particles / SMC vs prod")
    print("=" * 78)
    print(f"k={k}  F/B={f_prod / BUDGET:.4f}  pivots={PIVOT_LAYERS}  ESS thresh={ESS_THRESH}")
    print(f"χ² tertiles: q1={_CHI2_Q1:.3f}  q2={_CHI2_Q2:.3f}\n")

    truths: dict[int, tuple[list[np.ndarray], np.ndarray]] = {}
    for s in SEEDS:
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = (w, truth_final(w, s))

    mses: dict[str, list[float]] = {m: [] for m in estimators}
    sanity_diff: list[float] = []
    ess_by_method: dict[str, list[list[float]]] = {m: [] for m in estimators}
    resample_rate: dict[str, list[int]] = {m: [] for m in estimators}

    t0 = time.perf_counter()
    for s in SEEDS:
        w, tr = truths[s]
        for b in range(BATCHES):
            seed = s * 10_000 + b * 17
            prod_pred = estimators["prod"](w, seed).pred
            for name, fn in estimators.items():
                st = fn(w, seed)
                mse = float(np.mean((st.pred - tr) ** 2))
                mses[name].append(mse)
                ess_by_method[name].append(st.ess_layers)
                resample_rate[name].append(st.n_resamples)
                if name == "particles_sanity":
                    sanity_diff.append(float(np.max(np.abs(st.pred - prod_pred))))
    elapsed = time.perf_counter() - t0
    rm_per_call = elapsed / (len(SEEDS) * BATCHES * len(estimators))

    print(f"{'method':>18} {'MSE':>12} {'vs prod':>9} {'adj*':>12} {'adj/prod':>9} {'ESS/n':>7} {'res%':>6}")
    print("-" * 78)
    prod_mse = float(np.mean(mses["prod"]))
    prod_adj = adj_proxy(prod_mse, f_prod, rm_per_call)
    rows: list[tuple[str, float, float, float]] = []
    for name in estimators:
        mu = float(np.mean(mses[name]))
        adj = adj_proxy(mu, f_prod, rm_per_call)
        ess_med = float(np.median([e[0] / (k // 2) for e in ess_by_method[name]]))
        res_pct = 100.0 * float(np.mean(resample_rate[name]))
        rows.append((name, mu, mu / prod_mse, adj))
        print(
            f"{name:>18} {mu:12.3e} {mu / prod_mse:9.3f}x {adj:12.3e} "
            f"{adj / prod_adj:9.3f}x {ess_med:7.3f} {res_pct:5.1f}%"
        )
    print("* adj_proxy: same analytic F for all arms; R_m averaged over all calls.\n")

    if sanity_diff:
        print(
            f"particles_sanity vs prod max|Δ| on same seeds: "
            f"mean={np.mean(sanity_diff):.3e}  max={np.max(sanity_diff):.3e}"
        )
        if np.max(sanity_diff) > 1e-10:
            print("  WARNING: sanity path diverges from prod — check implementation.")
        else:
            print("  OK: particle sanity matches prod.\n")

    tilt_ess = ess_by_method["smc_l0_tilt"]
    if tilt_ess:
        e0 = np.median([e[0] for e in tilt_ess])
        eL = np.median([e[-1] for e in tilt_ess])
        print(f"ESS profile smc_l0_tilt: median start={e0:.1f}  end={eL:.1f}  (n={k//2})")
        print("  Weights constant through depth under deterministic ReLU layers.\n")

    print("--- Per-seed MSE ratio vs prod ---")
    for s in SEEDS:
        idx = slice(s * BATCHES, (s + 1) * BATCHES)
        pm = float(np.mean(mses["prod"][idx]))
        parts = [f"prod={pm:.2e}"]
        for name in list(estimators)[2:]:
            mm = float(np.mean(mses[name][idx]))
            parts.append(f"{name}={mm / pm:.3f}x")
        print(f"  seed {s:2d}: " + "  ".join(parts))

    best = min(rows, key=lambda r: r[3])
    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    if best[0] != "prod" and best[3] < PASS_RATIO * prod_adj:
        print(
            f"  MARGINAL PASS — {best[0]} adj {best[3] / prod_adj:.3f}x vs prod "
            f"(MSE {best[2]:.3f}x). Next: fnp estimator + grader A/B."
        )
    else:
        print(
            f"  CLOSED — no SMC arm beats prod adj by >{(1 - PASS_RATIO) * 100:.0f}% "
            f"(best={best[0]} adj {best[3] / prod_adj:.3f}x, MSE {best[2]:.3f}x)."
        )
    print(
        "  Layer pivot resample without new weights cannot help when w=1 (smc_pivot_plain). "
        "L0 tilt + SMC fights fold-whiten batch geometry (cf. radial gate)."
    )


if __name__ == "__main__":
    main()
