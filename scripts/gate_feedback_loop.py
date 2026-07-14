"""Closed-loop (feedback) estimators vs open-loop prod radial IS.

Open-loop prod: draw all u → one Σ̂ → one fold → forward once → mean(y).
No observation from y feeds back into the control (whitening / sampling).

Rocket-style arms @ same k and FLOPs as prod where possible:

  prod                 — baseline (open-loop)
  seq_whiten_4         — 4 burns: Σ̂ grows; each burn forwards only new u with
                         fold(Σ̂_cumulative). Late burns see better calibration.
  seq_whiten_invvar    — same, inverse-variance weight across burns (diag est.)
  probe_then_main      — burn-0: k_probe u calibrate Σ̂ only; main k_main u
                         forwarded with fold(Σ̂_probe ∪ u_main) — decoupled Σ̂
                         (expected fail; negative control from gate_radial_l0)
  refold_rerun         — burn-1 forward all @ fold(Σ̂); sensor μ̂; burn-2 RE-forward
                         same u @ same fold (2× forward tax → k_eff = k/2)
  residual_tilt        — burn-1 half batch → μ̂; burn-2 half batch radial IS
                         with weights boosted on |y−μ̂| tertiles (honest feedback)

Run:
  .venv/bin/python scripts/gate_feedback_loop.py --quick
  .venv/bin/python scripts/gate_feedback_loop.py --seeds 20 --batches 12
"""

from __future__ import annotations

import argparse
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
    aggregate_stratified,
    fold_w0_from_u,
    forward_from_x,
    sample_radial_antithetic,
)
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC  # noqa: E402
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
N_TRUTH = 60_000
CHUNK = 4096
N_STRATA = 3
PROBE_K = 512
PASS_RATIO = 0.97
_CHI2_Q1 = float(chi2.ppf(1 / 3, WIDTH))
_CHI2_Q2 = float(chi2.ppf(2 / 3, WIDTH))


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


def estimate_prod(weights: list[np.ndarray], k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    y = forward_from_x(weights, x, w0_fold)
    return aggregate_stratified(y, u)


def _forward_chunk(
    weights: list[np.ndarray],
    x: np.ndarray,
    u_half: np.ndarray,
    w0_fold: np.ndarray,
) -> np.ndarray:
    y = forward_from_x(weights, x, w0_fold)
    return aggregate_stratified(y, u_half)


@dataclass
class BurnStats:
    mean: np.ndarray
    mse_scalar: float


def estimate_seq_whiten(
    weights: list[np.ndarray],
    k: int,
    seed: int,
    n_burns: int,
    *,
    invvar_weight: bool,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_pairs = k // 2
    base, rem = divmod(n_pairs, n_burns)
    counts = [base + (1 if i < rem else 0) for i in range(n_burns)]

    u_pool: list[np.ndarray] = []
    burn_stats: list[BurnStats] = []

    for n_s in counts:
        if n_s == 0:
            continue
        x_b, u_b = sample_radial_antithetic(rng, 2 * n_s)
        u_pool.append(u_b)
        u_cat = np.vstack(u_pool)
        w0_fold = fold_w0_from_u(u_cat, weights[0])
        mu_b = _forward_chunk(weights, x_b, u_b, w0_fold)
        y_b = forward_from_x(weights, x_b, w0_fold)
        var_b = float(np.mean(np.var(y_b, axis=0))) + 1e-18
        burn_stats.append(BurnStats(mean=mu_b, mse_scalar=var_b))

    if not invvar_weight:
        return np.mean(np.stack([b.mean for b in burn_stats], axis=0), axis=0)

    inv = np.array([1.0 / b.mse_scalar for b in burn_stats], dtype=np.float64)
    inv /= inv.sum()
    out = np.zeros(WIDTH, dtype=np.float64)
    for w, b in zip(inv, burn_stats):
        out += w * b.mean
    return out


def estimate_probe_then_main(weights: list[np.ndarray], k: int, seed: int) -> np.ndarray:
    """Negative control: Σ̂ from probe u only, main batch forwarded separately."""
    rng = np.random.default_rng(seed)
    k_probe = min(PROBE_K, max(32, k // 8))
    k_main = k - k_probe
    k_main -= k_main & 1
    _, u_probe = sample_radial_antithetic(rng, k_probe)
    x_main, u_main = sample_radial_antithetic(rng, k_main)
    w0_fold = fold_w0_from_u(u_probe, weights[0])
    y = forward_from_x(weights, x_main, w0_fold)
    return aggregate_stratified(y, u_main)


def estimate_refold_rerun(weights: list[np.ndarray], k: int, seed: int) -> np.ndarray:
    """Two-pass: forward all k samples twice @ same fold(Σ̂) — pays 2× forward tax."""
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    y1 = forward_from_x(weights, x, w0_fold)
    y2 = forward_from_x(weights, x, w0_fold)
    mu1 = aggregate_stratified(y1, u)
    mu2 = aggregate_stratified(y2, u)
    return 0.5 * (mu1 + mu2)


def estimate_residual_tilt(weights: list[np.ndarray], k: int, seed: int) -> np.ndarray:
    """Half-batch sensor μ̂; second half IS weights ∝ residual magnitude (feedback)."""
    rng = np.random.default_rng(seed)
    k1 = (k // 4) * 2
    k2 = k - k1
    x1, u1 = sample_radial_antithetic(rng, k1)
    w0_1 = fold_w0_from_u(u1, weights[0])
    y1 = forward_from_x(weights, x1, w0_1)
    mu1 = y1.mean(0)

    x2, u2 = sample_radial_antithetic(rng, k2)
    u_all = np.vstack([u1, u2])
    w0_2 = fold_w0_from_u(u_all, weights[0])
    y2 = forward_from_x(weights, x2, w0_2)
    n2 = u2.shape[0]
    y2h = y2[:n2]
    resid = np.linalg.norm(y2h - mu1[None, :], axis=1)
    w_rad = np.zeros(u2.shape[0], dtype=np.float64)
    pi = 1.0 / N_STRATA
    r2 = np.sum(u2 * u2, axis=1)
    masks = [r2 <= _CHI2_Q1, (r2 > _CHI2_Q1) & (r2 <= _CHI2_Q2), r2 > _CHI2_Q2]
    r_med = float(np.median(resid))
    for mask in masks:
        nh = int(np.count_nonzero(mask))
        if nh == 0:
            continue
        boost = np.where(resid[mask] >= r_med, 1.5, 0.75)
        w_rad[mask] = pi * u2.shape[0] / nh * boost
    w_rad /= w_rad.sum() / u2.shape[0]
    w_full = np.concatenate([w_rad, w_rad])
    return (y2 * w_full[:, None]).sum(0) / w_full.sum()


def main() -> None:
    parser = argparse.ArgumentParser(description="Feedback-loop gate vs open-loop prod")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.seeds = 5
        args.batches = 6

    seeds = list(range(args.seeds))
    k = _sample_count(BUDGET, WIDTH, DEPTH)
    f_prod = flops_prod(k)

    methods = {
        "prod": lambda w, s: estimate_prod(w, k, s),
        "seq_whiten_4": lambda w, s: estimate_seq_whiten(w, k, s, 4, invvar_weight=False),
        "seq_whiten_invvar": lambda w, s: estimate_seq_whiten(w, k, s, 4, invvar_weight=True),
        "probe_then_main": lambda w, s: estimate_probe_then_main(w, k, s),
        "refold_rerun": lambda w, s: estimate_refold_rerun(w, k, s),
        "residual_tilt": lambda w, s: estimate_residual_tilt(w, k, s),
    }

    print("=" * 72)
    print("Feedback-loop gate — closed-loop vs open-loop prod radial IS")
    print("=" * 72)
    print(f"B={BUDGET:.2e}  k={k}  F/B={f_prod / BUDGET:.4f}\n")

    truths: dict[int, tuple[list[np.ndarray], np.ndarray]] = {}
    for s in seeds:
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = (w, truth_final(w, s))

    mses: dict[str, list[float]] = {m: [] for m in methods}
    t0 = time.perf_counter()
    for s in seeds:
        w, tr = truths[s]
        for b in range(args.batches):
            seed = s * 10_000 + b * 17
            for name, fn in methods.items():
                pred = fn(w, seed)
                mses[name].append(float(np.mean((pred - tr) ** 2)))
    elapsed = time.perf_counter() - t0
    rm_per_call = elapsed / (len(seeds) * args.batches * len(methods))

    print(f"{'method':>18} {'mean MSE':>12} {'vs prod':>9} {'adj*':>12} {'adj/prod':>9}")
    print("-" * 66)
    prod_mse = float(np.mean(mses["prod"]))
    prod_adj = adj_proxy(prod_mse, f_prod, rm_per_call)
    rows: list[tuple[str, float, float, float]] = []
    for name in methods:
        mu = float(np.mean(mses[name]))
        flops = f_prod * (2 if name == "refold_rerun" else 1)
        adj = adj_proxy(mu, flops, rm_per_call)
        rows.append((name, mu, mu / prod_mse, adj / prod_adj))
        print(f"{name:>18} {mu:>12.3e} {mu / prod_mse:>9.3f}x {adj:>12.3e} {adj / prod_adj:>9.3f}x")
    print("* refold_rerun charged 2× forward FLOPs.\n")

    best = min((r for r in rows if r[0] != "prod"), key=lambda r: r[2])
    print("=" * 72)
    print("VERDICT")
    print("=" * 72)
    if best[2] < PASS_RATIO:
        print(f"  PASS candidate: {best[0]} MSE {best[2]:.3f}x adj {best[3]:.3f}x vs prod")
    else:
        print(f"  No feedback arm beats prod MSE by >{(1-PASS_RATIO)*100:.0f}% (best={best[0]} {best[2]:.3f}x)")
    print(
        "\n  Open-loop prod = one Σ̂ snapshot, no y→control path."
        "\n  True rocket loop needs sensor(y) → retune proposal/whitening with unbiased weights."
    )


if __name__ == "__main__":
    main()
