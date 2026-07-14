"""Phase 2 — L0 proposal geometry + post-ReLU CV (no pre-ReLU linear combos).

Arms @ production k (~9942), single-batch fold-whiten unless noted:

  prod                 — equal χ² tertiles, uniform u_cdf (current prod)
  tilt_inner_tail      — γ=1/3 u_cdf tilt within equal tertiles + IS correction
  tilt_inner_head      — γ=3 u_cdf tilt within equal tertiles + IS correction
  tilt_boundary_20_60  — boundaries π=[0.2, 0.6, 0.2], γ=1, equal counts + IS
  tilt_boundary_15_50  — boundaries π=[0.15, 0.35, 0.50], γ=1
  cv_postrelu_split    — same batch; 50/50 pair split estimates β on post-ReLU
                         scalar g=sum(h_L30); prod IS weights on corrected y

Promotion bar: any arm ≤0.95× prod mean MSE @ 20×20 → grader candidate folder.

Run:
  .venv/bin/python scripts/gate_l0_phase2.py --quick
  .venv/bin/python scripts/gate_l0_phase2.py --seeds 20 --batches 20
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import flopscope.numpy as fnp
import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from estimator import (  # noqa: E402
    _N_STRATA,
    _WHITEN_FIXED_FLOPS,
    _chi2_ppf,
    _cov_einsum_flops,
    _radial_is_weights,
    _sample_count,
    _sample_radial_antithetic,
    _weighted_mean_antithetic,
    _whiten_fold,
)
from gate_radial_strata import adj_proxy, truth_final  # noqa: E402
from local_engine import build_mlp  # noqa: E402
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
N_TRUTH = 100_000
CHUNK = 20_000
PASS_RATIO = 0.95
WIN_BAND = 0.03
RM_S = 0.0
_CHI2_Q1 = float(chi2.ppf(1.0 / 3.0, WIDTH))
_CHI2_Q2 = float(chi2.ppf(2.0 / 3.0, WIDTH))


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def flops_for_k(k: int) -> int:
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def to_fnp_weights(weights: list[np.ndarray]) -> list[fnp.ndarray]:
    return [fnp.asarray(w, dtype=fnp.float32) for w in weights]


def forward_final_y(wf: list[fnp.ndarray], x: fnp.ndarray) -> fnp.ndarray:
    h = _whiten_fold(x, wf[0])
    for w in wf[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
    return fnp.maximum(h @ wf[-1], 0.0)


def forward_y_and_penultimate(wf: list[fnp.ndarray], x: fnp.ndarray) -> tuple[fnp.ndarray, fnp.ndarray]:
    h = _whiten_fold(x, wf[0])
    for w in wf[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
    h_pen = h
    y = fnp.maximum(h @ wf[-1], 0.0)
    return y, h_pen


def _sample_u_cdf_tilt(
    rng: fnp.random.Generator,
    n_s: int,
    lo: float,
    hi: float,
    gamma: float,
) -> tuple[fnp.ndarray, fnp.ndarray]:
    """Return (u_cdf, tilt_is_factor) for stratified u_cdf proposal."""
    v = rng.uniform(fnp.float32(0.0), fnp.float32(1.0), size=n_s).astype(fnp.float32)
    width = fnp.float32(hi - lo)
    lo_f = fnp.float32(lo)
    g = fnp.float32(gamma)
    if gamma == 1.0:
        u_cdf = fnp.add(lo_f, fnp.multiply(width, v, dtype=fnp.float32), dtype=fnp.float32)
        tilt_w = fnp.ones(n_s, dtype=fnp.float32)
    else:
        u_cdf = fnp.add(
            lo_f,
            fnp.multiply(width, fnp.power(v, g, dtype=fnp.float32), dtype=fnp.float32),
            dtype=fnp.float32,
        )
        # q0/q for uniform vs power tilt on u_cdf within stratum
        tilt_w = fnp.multiply(g, fnp.power(v, fnp.subtract(g, fnp.float32(1.0), dtype=fnp.float32) / g, dtype=fnp.float32))
    return u_cdf, tilt_w


def stratum_cdf_bounds(pis: np.ndarray) -> list[tuple[float, float]]:
    cum = np.concatenate([[0.0], np.cumsum(pis)])
    return [(float(cum[h]), float(cum[h + 1])) for h in range(len(pis))]


def tertile_masks_from_cuts(r2: np.ndarray, cuts: np.ndarray) -> list[np.ndarray]:
    masks: list[np.ndarray] = []
    lo = -np.inf
    for hi in cuts:
        masks.append((r2 > lo) & (r2 <= hi))
        lo = hi
    masks.append(r2 > lo)
    return masks


def sample_radial_custom(
    rng: fnp.random.Generator,
    k: int,
    *,
    pis: np.ndarray,
    gamma: float,
) -> tuple[fnp.ndarray, fnp.ndarray]:
    """Equal pair counts per stratum; optional u_cdf power tilt; corrected IS weights."""
    n_strata = len(pis)
    n_pairs = k // 2
    base = n_pairs // n_strata
    rem = n_pairs % n_strata
    cdf_bounds = stratum_cdf_bounds(pis)
    blocks: list[fnp.ndarray] = []
    tilt_blocks: list[fnp.ndarray] = []
    for s in range(n_strata):
        n_s = base + (1 if s < rem else 0)
        if n_s == 0:
            continue
        lo_cdf, hi_cdf = cdf_bounds[s]
        u_cdf, tilt_w = _sample_u_cdf_tilt(rng, n_s, lo_cdf, hi_cdf, gamma)
        r2 = _chi2_ppf(u_cdf, WIDTH)
        dirs = rng.standard_normal((n_s, WIDTH), dtype=fnp.float32)
        norms = fnp.sqrt(fnp.sum(dirs * dirs, axis=1, keepdims=True) + fnp.float32(1e-12))
        blocks.append(dirs / norms * fnp.sqrt(r2)[:, None])
        tilt_blocks.append(tilt_w)
    u = fnp.concatenate(blocks, axis=0)
    tilt = fnp.concatenate(tilt_blocks, axis=0)
    perm = rng.permutation(int(u.shape[0]))
    u = u[perm]
    tilt = tilt[perm]
    x = fnp.concatenate([u, -u], axis=0)

    r2 = np.asarray(fnp.sum(u * u, axis=1), dtype=np.float64)
    cuts = np.array([float(chi2.ppf(float(np.sum(pis[: h + 1])), WIDTH)) for h in range(n_strata - 1)])
    w = np.zeros(n_pairs, dtype=np.float64)
    for h, mask in enumerate(tertile_masks_from_cuts(r2, cuts)):
        nh = int(np.count_nonzero(mask))
        if nh > 0:
            w[mask] = float(pis[h]) * n_pairs / nh
    w = np.asarray(tilt, dtype=np.float64) * w
    return x, fnp.asarray(w, dtype=fnp.float32)


def run_prod(wf: list[fnp.ndarray], k: int, seed: int) -> np.ndarray:
    rng = fnp.random.default_rng(seed)
    x = _sample_radial_antithetic(rng, k, WIDTH)
    y = forward_final_y(wf, x)
    w = _radial_is_weights(x[: k // 2])
    return np.asarray(_weighted_mean_antithetic(y, w), dtype=np.float64)


def run_tilt(wf: list[fnp.ndarray], k: int, seed: int, *, pis: np.ndarray, gamma: float) -> np.ndarray:
    rng = fnp.random.default_rng(seed)
    x, w = sample_radial_custom(rng, k, pis=pis, gamma=gamma)
    y = forward_final_y(wf, x)
    return np.asarray(_weighted_mean_antithetic(y, w), dtype=np.float64)


def run_cv_postrelu(wf: list[fnp.ndarray], k: int, seed: int) -> np.ndarray:
    rng = fnp.random.default_rng(seed)
    x = _sample_radial_antithetic(rng, k, WIDTH)
    y, h_pen = forward_y_and_penultimate(wf, x)
    n_pairs = k // 2
    w_half = np.asarray(_radial_is_weights(x[:n_pairs]), dtype=np.float64)

    g = np.asarray(fnp.sum(h_pen, axis=1), dtype=np.float64)
    y_np = np.asarray(y, dtype=np.float64)

    rng_split = np.random.default_rng(seed + 31_337)
    perm = rng_split.permutation(n_pairs)
    n_pilot = max(n_pairs // 2, 8)
    pilot = perm[:n_pilot]
    main = perm[n_pilot:]

    def pair_rows(idxp: np.ndarray) -> np.ndarray:
        return np.concatenate([idxp, idxp + n_pairs])

    def wmean_pairs(idxp: np.ndarray, arr: np.ndarray) -> np.ndarray:
        idx = pair_rows(idxp)
        wt = np.concatenate([w_half[idxp], w_half[idxp]])
        return (arr[idx] * wt[:, None]).sum(0) / wt.sum()

    def wmean_scalar(idxp: np.ndarray, arr: np.ndarray) -> float:
        idx = pair_rows(idxp)
        wt = np.concatenate([w_half[idxp], w_half[idxp]])
        return float((arr[idx] * wt).sum() / wt.sum())

    mu_y_main = wmean_pairs(main, y_np)
    g_bar = wmean_scalar(pilot, g)

    beta = np.zeros(WIDTH, dtype=np.float64)
    g_p = g[pair_rows(pilot)]
    y_p = y_np[pair_rows(pilot)]
    w_p = np.concatenate([w_half[pilot], w_half[pilot]])
    wg = float((w_p * (g_p - g_bar) ** 2).sum() / w_p.sum())
    if wg > 1e-12:
        for j in range(WIDTH):
            yj = y_p[:, j]
            y_bar = float((w_p * yj).sum() / w_p.sum())
            cov = float((w_p * (g_p - g_bar) * (yj - y_bar)).sum() / w_p.sum())
            beta[j] = cov / wg

    g_main_bar = wmean_scalar(main, g)
    return mu_y_main - beta * (g_main_bar - g_bar)


@dataclass
class ArmSpec:
    name: str
    pis: np.ndarray | None = None
    gamma: float = 1.0
    cv: bool = False


def build_arms() -> list[ArmSpec]:
    eq = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
    return [
        ArmSpec("prod"),
        ArmSpec("tilt_inner_mild_lo", pis=eq, gamma=0.85),
        ArmSpec("tilt_inner_mild_hi", pis=eq, gamma=1.15),
        ArmSpec("tilt_inner_tail", pis=eq, gamma=1.0 / 3.0),
        ArmSpec("tilt_inner_head", pis=eq, gamma=3.0),
        ArmSpec("tilt_boundary_25_50", pis=np.array([0.25, 0.5, 0.25], dtype=np.float64), gamma=1.0),
        ArmSpec("tilt_boundary_20_60", pis=np.array([0.2, 0.6, 0.2], dtype=np.float64), gamma=1.0),
        ArmSpec("cv_postrelu_split", cv=True),
    ]


def run_arm(arm: ArmSpec, wf: list[fnp.ndarray], k: int, seed: int) -> np.ndarray:
    if arm.name == "prod":
        return run_prod(wf, k, seed)
    if arm.cv:
        return run_cv_postrelu(wf, k, seed)
    assert arm.pis is not None
    return run_tilt(wf, k, seed, pis=arm.pis, gamma=arm.gamma)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--batches", type=int, default=20)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    seeds = list(range(3 if args.quick else args.seeds))
    batches = 3 if args.quick else args.batches
    k = _sample_count(BUDGET, WIDTH, DEPTH)
    flops = flops_for_k(k)
    arms = build_arms()

    print("=" * 88)
    print("Phase 2 — L0 proposal geometry + post-ReLU CV")
    print("=" * 88)
    print(f"k={k}  util≈{flops / BUDGET:.4f}  seeds={len(seeds)}  batches={batches}")
    print(f"Pass bar: ≤{PASS_RATIO:.2f}× prod mean MSE\n")

    truths: dict[int, np.ndarray] = {}
    wf_cache: dict[int, list[fnp.ndarray]] = {}
    for s in seeds:
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = truth_final(w, s)
        wf_cache[s] = to_fnp_weights(w)

    mses: dict[str, list[float]] = {a.name: [] for a in arms}
    t0 = time.perf_counter()
    for s in seeds:
        wf = wf_cache[s]
        tr = truths[s]
        for b in range(batches):
            batch_seed = s * 10_000 + b * 17
            for arm in arms:
                pred = run_arm(arm, wf, k, batch_seed)
                mses[arm.name].append(float(np.mean((pred - tr) ** 2)))

    prod_mean = float(np.mean(mses["prod"]))
    print(f"{'arm':>24} {'MSE':>11} {'MSE/prod':>9} {'adj/prod':>9} {'wins':>8}")
    print("-" * 72)
    promote: list[str] = []
    for arm in arms:
        mse = float(np.mean(mses[arm.name]))
        ratio = mse / prod_mean if prod_mean else float("nan")
        adj_ratio = adj_proxy(mse, flops, RM_S) / adj_proxy(prod_mean, flops, RM_S)
        wins = 0
        if arm.name != "prod":
            for s in seeds:
                prod_s = float(np.mean(mses["prod"][s * batches : (s + 1) * batches]))
                arm_s = float(np.mean(mses[arm.name][s * batches : (s + 1) * batches]))
                if arm_s < prod_s * (1.0 - WIN_BAND):
                    wins += 1
        wins_s = f"{wins}/{len(seeds)}" if arm.name != "prod" else "—"
        print(f"{arm.name:>24} {mse:>11.3e} {ratio:>8.3f}x {adj_ratio:>8.3f}x {wins_s:>8}")
        if arm.name != "prod" and ratio <= PASS_RATIO:
            promote.append(arm.name)

    print(f"\nElapsed {time.perf_counter() - t0:.1f}s")
    print("\n" + "=" * 88)
    print("VERDICT")
    print("=" * 88)
    if promote:
        for name in promote:
            print(f"  {name}: PASS — build submit folder + grader A/B")
    else:
        print("  No arm clears ≤0.95× bar — Phase 2 CLOSED for these proposals")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
