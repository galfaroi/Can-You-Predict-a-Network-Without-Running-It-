"""RT-inspired MIS over radial L0 proposals (single-batch fold-whiten).

Compares production radial IS vs combining **stratified** radial proposals only
(no global uniform χ² CDF). All arms share one ``u_half`` → one ``Σ̂``.

Strategies (equal tertile counts, antithetic + fold-whiten):
  tert      — prod: u_cdf uniform within each tertile
  st_tail   — u_cdf = lo + (hi-lo)·v^γ, γ=1/3 (tilt to upper edge of stratum)
  st_head   — u_cdf = lo + (hi-lo)·v^γ, γ=3   (tilt to lower edge of stratum)

Arms:
  prod_balanced   — ``estimator.py`` radial IS
  mis2_tert_tail  — tert + st_tail, 50/50 MIS balance
  mis3_balance    — tert + st_tail + st_head, equal mix
  mis3_power2     — mis3 with power heuristic β=2

Gate: mean MSE ≤ 0.95× prod @ 20×20 (≥5% win), same k/FLOPs.

Run:
  python scripts/exp_rt_mis_radial.py
  python scripts/exp_rt_mis_radial.py --quick
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from enum import Enum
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
from local_engine import build_mlp  # noqa: E402
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
N_TRUTH = 100_000
CHUNK = 20_000
PASS_MSE_RATIO = 0.95
WIN_BAND = 0.03
TAIL_GAMMA = 1.0 / 3.0
HEAD_GAMMA = 3.0
_CHI2_Q1 = float(chi2.ppf(1.0 / 3.0, WIDTH))
_CHI2_Q2 = float(chi2.ppf(2.0 / 3.0, WIDTH))


class Strategy(str, Enum):
    TERT = "tert"
    ST_TAIL = "st_tail"
    ST_HEAD = "st_head"


_STRAT_ID = {Strategy.TERT: 0, Strategy.ST_TAIL: 1, Strategy.ST_HEAD: 2}
_ID_STRAT = {v: k for k, v in _STRAT_ID.items()}
_STRAT_GAMMA = {
    Strategy.TERT: 1.0,
    Strategy.ST_TAIL: TAIL_GAMMA,
    Strategy.ST_HEAD: HEAD_GAMMA,
}


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def flops_for_k(k: int) -> int:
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


def to_fnp_weights(weights: list[np.ndarray]) -> list[fnp.ndarray]:
    return [fnp.asarray(w, dtype=fnp.float32) for w in weights]


def forward_final_y(wf: list[fnp.ndarray], x: fnp.ndarray) -> fnp.ndarray:
    h = _whiten_fold(x, wf[0])
    for w in wf[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
    return fnp.maximum(h @ wf[-1], 0.0)


def chi2_pdf(r2: np.ndarray) -> np.ndarray:
    return chi2.pdf(r2, WIDTH)


def tertile_index(r2: np.ndarray) -> np.ndarray:
    h = np.zeros(r2.shape, dtype=np.int32)
    h[r2 > _CHI2_Q1] = 1
    h[r2 > _CHI2_Q2] = 2
    return h


def stratum_bounds(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = h.astype(np.float64) / float(_N_STRATA)
    hi = (h.astype(np.float64) + 1.0) / float(_N_STRATA)
    return lo, hi


def q_density_strat(r2: np.ndarray, strat: Strategy) -> np.ndarray:
    """q(r²) for equal-count tertile strat with optional power tilt on u_cdf."""
    gamma = _STRAT_GAMMA[strat]
    h = tertile_index(r2)
    lo, hi = stratum_bounds(h)
    width = hi - lo
    u_cdf = np.clip(chi2.cdf(r2, WIDTH), lo + 1e-15, hi - 1e-15)
    w = np.clip((u_cdf - lo) / width, 1e-12, 1.0 - 1e-12)
    if gamma == 1.0:
        q_u = 1.0 / width
    else:
        q_u = 1.0 / (width * gamma * np.power(w, (gamma - 1.0) / gamma))
    return q_u * chi2_pdf(r2)


def target_r2(r2: np.ndarray) -> np.ndarray:
    return chi2_pdf(r2)


def q_density(r2: np.ndarray, strat: Strategy) -> np.ndarray:
    return q_density_strat(r2, strat)


def mis_weights(
    r2: np.ndarray,
    strategies: list[Strategy],
    gen: np.ndarray,
    mix: np.ndarray,
    beta: float = 1.0,
) -> np.ndarray:
    p = target_r2(r2)
    denom = np.zeros(r2.shape[0], dtype=np.float64)
    for j, strat in enumerate(strategies):
        q = np.maximum(q_density(r2, strat), 1e-300)
        denom += mix[j] * np.power(p / q, beta)
    if beta != 1.0:
        denom = np.power(np.maximum(denom, 1e-300), 1.0 / beta)
    q_gen = np.empty(r2.shape[0], dtype=np.float64)
    for sid in np.unique(gen):
        m = gen == sid
        q_gen[m] = q_density(r2[m], _ID_STRAT[int(sid)])
    q_gen = np.maximum(q_gen, 1e-300)
    return (p / q_gen) / np.maximum(denom, 1e-300)


def _sample_u_cdf_in_strata(
    rng: fnp.random.Generator,
    n_s: int,
    lo: float,
    hi: float,
    gamma: float,
) -> fnp.ndarray:
    v = rng.uniform(fnp.float32(0.0), fnp.float32(1.0), size=n_s).astype(fnp.float32)
    width = fnp.float32(hi - lo)
    lo_f = fnp.float32(lo)
    if gamma == 1.0:
        return fnp.add(lo_f, fnp.multiply(width, v, dtype=fnp.float32), dtype=fnp.float32)
    return fnp.add(
        lo_f,
        fnp.multiply(width, fnp.power(v, fnp.float32(gamma)), dtype=fnp.float32),
        dtype=fnp.float32,
    )


def _radial_pair_block(
    rng: fnp.random.Generator,
    n_pairs: int,
    strat: Strategy,
) -> fnp.ndarray:
    gamma = _STRAT_GAMMA[strat]
    dirs = rng.standard_normal((n_pairs, WIDTH), dtype=fnp.float32)
    norms = fnp.sqrt(fnp.sum(dirs * dirs, axis=1, keepdims=True) + fnp.float32(1e-12))
    dirs = dirs / norms
    inv = 1.0 / float(_N_STRATA)
    blocks: list[fnp.ndarray] = []
    base = n_pairs // _N_STRATA
    rem = n_pairs % _N_STRATA
    pos = 0
    for s in range(_N_STRATA):
        n_s = base + (1 if s < rem else 0)
        if n_s <= 0:
            continue
        lo = s * inv
        hi = (s + 1) * inv
        u_cdf = _sample_u_cdf_in_strata(rng, n_s, lo, hi, gamma)
        r2 = _chi2_ppf(u_cdf, WIDTH)
        blocks.append(dirs[pos : pos + n_s] * fnp.sqrt(r2)[:, None])
        pos += n_s
    u = fnp.concatenate(blocks, axis=0)
    return u[rng.permutation(int(u.shape[0]))]


def sample_mis_batch(
    rng: fnp.random.Generator,
    k: int,
    strategies: list[Strategy],
    mix: np.ndarray,
    beta: float = 1.0,
) -> tuple[fnp.ndarray, fnp.ndarray]:
    n_pairs = k // 2
    counts = np.floor(mix * n_pairs).astype(int)
    remainder = n_pairs - int(counts.sum())
    frac = mix * n_pairs - counts
    for _ in range(max(0, remainder)):
        j = int(np.argmax(frac))
        counts[j] += 1
        frac[j] = -1.0
    blocks_u: list[fnp.ndarray] = []
    tags: list[np.ndarray] = []
    for strat, cnt in zip(strategies, counts, strict=True):
        cnt = int(cnt)
        if cnt <= 0:
            continue
        blocks_u.append(_radial_pair_block(rng, cnt, strat))
        tags.append(np.full(cnt, _STRAT_ID[strat], dtype=np.int8))
    u = fnp.concatenate(blocks_u, axis=0)
    gen = np.concatenate(tags, axis=0)
    perm = np.asarray(rng.permutation(int(u.shape[0])), dtype=np.int64)
    u = u[perm]
    gen = gen[perm]
    r2 = np.asarray(fnp.sum(u * u, axis=1), dtype=np.float64)
    w = mis_weights(r2, strategies, gen, mix, beta=beta)
    x = fnp.concatenate([u, -u], axis=0)
    return x, fnp.asarray(w, dtype=fnp.float32)


def ess_from_weights(w_half: fnp.ndarray) -> float:
    w = np.asarray(w_half, dtype=np.float64)
    s = float(w.sum())
    if s <= 0:
        return 0.0
    return (s * s) / float(np.sum(w * w))


@dataclass
class RunStats:
    pred: np.ndarray
    ess: float


def estimate_prod(wf: list[fnp.ndarray], k: int, seed: int) -> RunStats:
    rng = fnp.random.default_rng(seed)
    x = _sample_radial_antithetic(rng, k, WIDTH)
    y = forward_final_y(wf, x)
    w = _radial_is_weights(x[: k // 2])
    pred = np.asarray(_weighted_mean_antithetic(y, w), dtype=np.float64)
    return RunStats(pred, ess_from_weights(w))


def estimate_mis(
    wf: list[fnp.ndarray],
    k: int,
    seed: int,
    strategies: list[Strategy],
    mix: np.ndarray,
    beta: float = 1.0,
) -> RunStats:
    rng = fnp.random.default_rng(seed)
    x, w = sample_mis_batch(rng, k, strategies, mix, beta=beta)
    y = forward_final_y(wf, x)
    pred = np.asarray(_weighted_mean_antithetic(y, w), dtype=np.float64)
    return RunStats(pred, ess_from_weights(w))


@dataclass
class ArmSpec:
    name: str
    strategies: list[Strategy]
    mix: np.ndarray
    beta: float = 1.0


def build_arms() -> list[ArmSpec]:
    s2 = [Strategy.TERT, Strategy.ST_TAIL]
    s3 = [Strategy.TERT, Strategy.ST_TAIL, Strategy.ST_HEAD]
    return [
        ArmSpec("prod_balanced", [], np.array([])),
        ArmSpec("mis2_tert_tail", s2, np.array([0.5, 0.5]), beta=1.0),
        ArmSpec("mis3_balance", s3, np.array([1 / 3, 1 / 3, 1 / 3]), beta=1.0),
        ArmSpec("mis3_power2", s3, np.array([1 / 3, 1 / 3, 1 / 3]), beta=2.0),
    ]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="2 seeds × 2 batches")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--batches", type=int, default=20)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        seeds = list(range(2))
        batches = 2
    else:
        seeds = list(range(args.seeds))
        batches = args.batches

    k = _sample_count(BUDGET, WIDTH, DEPTH)
    f_k = flops_for_k(k)
    arms = build_arms()

    print("=" * 78)
    print("RT MIS radial gate — stratified tilts only (no uniform CDF)")
    print("=" * 78)
    print(f"k={k}  F/B={f_k / BUDGET:.4f}  seeds={len(seeds)}  batches={batches}  n_truth={N_TRUTH}")
    print("Strategies: tert (prod) | st_tail (v^1/3 in stratum) | st_head (v^3 in stratum)")
    print()

    truths: dict[int, np.ndarray] = {}
    wf_cache: dict[int, list[fnp.ndarray]] = {}
    for s in seeds:
        w = [np.asarray(x, dtype=np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = truth_final(w, s)
        wf_cache[s] = to_fnp_weights(w)

    mses: dict[str, list[float]] = {a.name: [] for a in arms}
    ess_vals: dict[str, list[float]] = {a.name: [] for a in arms}
    per_seed_ratio: dict[str, list[float]] = {a.name: [] for a in arms if a.name != "prod_balanced"}

    t0 = time.perf_counter()
    for s in seeds:
        wf = wf_cache[s]
        tr = truths[s]
        seed_mse_prod: list[float] = []
        seed_mse_arm: dict[str, list[float]] = {a.name: [] for a in arms if a.name != "prod_balanced"}
        for b in range(batches):
            batch_seed = s * 10_000 + b * 17
            st_prod = estimate_prod(wf, k, batch_seed)
            mp = float(np.mean((st_prod.pred - tr) ** 2))
            mses["prod_balanced"].append(mp)
            ess_vals["prod_balanced"].append(st_prod.ess)
            seed_mse_prod.append(mp)
            for arm in arms:
                if arm.name == "prod_balanced":
                    continue
                st = estimate_mis(wf, k, batch_seed, arm.strategies, arm.mix, beta=arm.beta)
                m = float(np.mean((st.pred - tr) ** 2))
                mses[arm.name].append(m)
                ess_vals[arm.name].append(st.ess)
                seed_mse_arm[arm.name].append(m)
        rp = float(np.mean(seed_mse_prod))
        for arm in arms:
            if arm.name == "prod_balanced":
                continue
            ra = float(np.mean(seed_mse_arm[arm.name]))
            per_seed_ratio[arm.name].append(ra / rp if rp else float("nan"))

    elapsed = time.perf_counter() - t0
    rm_call = elapsed / max(len(seeds) * batches * len(arms), 1)

    ref_mse = float(np.mean(mses["prod_balanced"]))
    ref_adj = adj_proxy(ref_mse, f_k, rm_call)

    print(f"{'method':>18} {'mean MSE':>12} {'vs prod':>9} {'adj*':>12} {'adj/prod':>9} {'ESS':>8}")
    print("-" * 76)
    rows: list[tuple[str, float, float, float]] = []
    for arm in arms:
        mu = float(np.mean(mses[arm.name]))
        adj = adj_proxy(mu, f_k, rm_call)
        ess_m = float(np.mean(ess_vals[arm.name]))
        r_mse = mu / ref_mse
        r_adj = adj / ref_adj
        rows.append((arm.name, mu, r_mse, r_adj))
        print(f"{arm.name:>18} {mu:12.3e} {r_mse:9.3f}x {adj:12.3e} {r_adj:9.3f}x {ess_m:8.1f}")
    print("* adj_proxy: same k/FLOPs for all arms.\n")

    print("--- Per-seed vs prod (MSE ratio) ---")
    for arm in arms:
        if arm.name == "prod_balanced":
            continue
        ratios = np.array(per_seed_ratio[arm.name], dtype=np.float64)
        wins = int(np.sum(ratios < 1.0 - WIN_BAND))
        losses = int(np.sum(ratios > 1.0 + WIN_BAND))
        print(
            f"  {arm.name:>18}: median={np.median(ratios):.3f}x  "
            f"wins={wins}/{len(seeds)}  losses={losses}/{len(seeds)}"
        )

    print(f"\nElapsed: {elapsed:.1f}s\n")

    print("=" * 78)
    print("VERDICT (gate ≥5% MSE win → ratio ≤ 0.95, ≥60% seeds)")
    print("=" * 78)
    best_name = None
    best_ratio = float("inf")
    for name, _, r_mse, _ in rows:
        if name == "prod_balanced":
            continue
        if r_mse < best_ratio:
            best_ratio = r_mse
            best_name = name
    any_pass = False
    for name, _, r_mse, r_adj in rows:
        if name == "prod_balanced":
            continue
        ratios = np.array(per_seed_ratio[name], dtype=np.float64)
        win_frac = float(np.mean(ratios < 1.0 - WIN_BAND))
        if r_mse <= PASS_MSE_RATIO and win_frac >= 0.60:
            print(f"  PASS — {name}: MSE {r_mse:.3f}x, adj {r_adj:.3f}x, wins {100*win_frac:.0f}%")
            any_pass = True
        elif r_mse < 1.0:
            print(f"  MARGINAL — {name}: MSE {r_mse:.3f}x but wins {100*win_frac:.0f}% (need ≥60%)")
        else:
            print(f"  CLOSED — {name}: MSE {r_mse:.3f}x vs prod")
    if not any_pass and best_name:
        print(f"\n  Best arm {best_name} @ {best_ratio:.3f}x — no promotion (need ≤{PASS_MSE_RATIO:.2f}x).")


if __name__ == "__main__":
    main()
