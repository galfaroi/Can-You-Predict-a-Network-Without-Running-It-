"""Phase 1 — budget fraction A/B on radial-IS prod (flopscope path).

Compares ``_BUDGET_FRACTION`` values at production budget with identical
radial IS + fold-whiten estimator logic.

Run:
  .venv/bin/python scripts/gate_frac_phase1.py --quick
  .venv/bin/python scripts/gate_frac_phase1.py --seeds 20 --batches 20
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import flopscope.numpy as fnp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from estimator import (  # noqa: E402
    _ARRAY_BYTES_LIMIT,
    _MAX_SAMPLES,
    _MIN_SAMPLES,
    _WHITEN_FIXED_FLOPS,
    _cov_einsum_flops,
    _radial_is_weights,
    _sample_radial_antithetic,
    _weighted_mean_antithetic,
    _whiten_fold,
)
from gate_radial_strata import adj_proxy, truth_final  # noqa: E402
from local_engine import build_mlp  # noqa: E402
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
FRACS = (0.155, 0.150, 0.160)
PASS_RATIO = 0.995  # promote if mean adj <= prod * this
RM_S = 0.0


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def sample_count(frac: float, budget: int = BUDGET) -> int:
    flop_budget = int(frac * budget)
    k = (flop_budget - _WHITEN_FIXED_FLOPS) // max(per_sample_flops(), 1)
    for _ in range(6):
        cov = _cov_einsum_flops(k, WIDTH)
        k_new = (flop_budget - _WHITEN_FIXED_FLOPS - cov) // max(per_sample_flops(), 1)
        k_new = int(max(_MIN_SAMPLES, min(_MAX_SAMPLES, k_new)))
        k_new -= k_new & 1
        if k_new == k:
            break
        k = k_new
    max_k_by_bytes = _ARRAY_BYTES_LIMIT // max(WIDTH * 8, 1)
    k = min(k, max_k_by_bytes)
    k = int(max(_MIN_SAMPLES, min(_MAX_SAMPLES, k)))
    return k - (k & 1)


def flops_for_k(k: int) -> int:
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def to_fnp_weights(weights: list[np.ndarray]) -> list[fnp.ndarray]:
    return [fnp.asarray(w, dtype=fnp.float32) for w in weights]


def forward_final_y(wf: list[fnp.ndarray], x: fnp.ndarray) -> fnp.ndarray:
    h = _whiten_fold(x, wf[0])
    for w in wf[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
    return fnp.maximum(h @ wf[-1], 0.0)


@dataclass
class ArmStats:
    frac: float
    k: int
    flops: int
    mse: float
    adj: float
    util: float
    wins: int
    n: int


def run_arm(
    frac: float,
    wf: list[fnp.ndarray],
    truth: np.ndarray,
    seed: int,
    batches: int,
) -> tuple[float, float]:
    k = sample_count(frac)
    flops = flops_for_k(k)
    mses: list[float] = []
    for b in range(batches):
        rng = fnp.random.default_rng(seed * 10_000 + b * 17)
        x = _sample_radial_antithetic(rng, k, WIDTH)
        y = forward_final_y(wf, x)
        pred = _weighted_mean_antithetic(y, _radial_is_weights(x[: k // 2]))
        pred_np = np.asarray(pred, dtype=np.float64)
        mses.append(float(np.mean((pred_np - truth) ** 2)))
    mse = float(np.mean(mses))
    return mse, adj_proxy(mse, flops, RM_S)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--fracs", type=float, nargs="+", default=list(FRACS))
    args = p.parse_args()
    seeds = list(range(3 if args.quick else args.seeds))
    batches = 3 if args.quick else args.batches

    print("=" * 80)
    print("Phase 1 — frac A/B on radial-IS prod (flopscope path)")
    print("=" * 80)
    for frac in args.fracs:
        k = sample_count(frac)
        flops = flops_for_k(k)
        util = (flops + _LAMBDA_FLOPS_PER_SEC * RM_S) / BUDGET
        print(f"  frac={frac:.3f}  k={k}  util≈{util:.4f}")
    print(f"seeds={len(seeds)}  batches={batches}\n")

    truths: dict[int, np.ndarray] = {}
    wf_cache: dict[int, list[fnp.ndarray]] = {}
    for s in seeds:
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = truth_final(w, s)
        wf_cache[s] = to_fnp_weights(w)

    per_seed_adj: dict[float, list[float]] = {f: [] for f in args.fracs}
    wins_vs_prod: dict[float, int] = {f: 0 for f in args.fracs if f != args.fracs[0]}
    prod_frac = args.fracs[0]

    t0 = time.perf_counter()
    for s in seeds:
        prod_adj = None
        seed_adjs: dict[float, float] = {}
        for frac in args.fracs:
            _, adj = run_arm(frac, wf_cache[s], truths[s], s, batches)
            per_seed_adj[frac].append(adj)
            seed_adjs[frac] = adj
            if frac == prod_frac:
                prod_adj = adj
        for frac in args.fracs:
            if frac == prod_frac:
                continue
            if seed_adjs[frac] < prod_adj:
                wins_vs_prod[frac] += 1

    stats: list[ArmStats] = []
    prod_mean = float(np.mean(per_seed_adj[prod_frac]))
    for frac in args.fracs:
        k = sample_count(frac)
        flops = flops_for_k(k)
        util = (flops + _LAMBDA_FLOPS_PER_SEC * RM_S) / BUDGET
        mse_proxy = float(np.mean(per_seed_adj[frac])) / max(0.1, util)
        adj_mean = float(np.mean(per_seed_adj[frac]))
        stats.append(
            ArmStats(
                frac=frac,
                k=k,
                flops=flops,
                mse=mse_proxy,
                adj=adj_mean,
                util=util,
                wins=wins_vs_prod.get(frac, 0),
                n=len(seeds),
            )
        )

    print(f"{'frac':>6} {'k':>6} {'util':>7} {'MSE':>11} {'adj':>11} {'adj/prod':>9} {'wins':>8}")
    print("-" * 72)
    for st in stats:
        ratio = st.adj / prod_mean if prod_mean else float("nan")
        wins = f"{st.wins}/{st.n}" if st.frac != prod_frac else "—"
        print(
            f"{st.frac:>6.3f} {st.k:>6} {st.util:>7.4f} {st.mse:>11.3e} {st.adj:>11.3e} "
            f"{ratio:>8.3f}x {wins:>8}"
        )

    elapsed = time.perf_counter() - t0
    print(f"\nElapsed {elapsed:.1f}s")
    print("\n" + "=" * 80)
    print("VERDICT (promote if mean adj <= prod × 0.995)")
    print("=" * 80)
    promote: list[float] = []
    for st in stats:
        if st.frac == prod_frac:
            continue
        ratio = st.adj / prod_mean
        if ratio <= PASS_RATIO:
            print(f"  frac={st.frac:.3f}: {ratio:.3f}x  wins {st.wins}/{st.n}  → GRADER CANDIDATE")
            promote.append(st.frac)
        else:
            print(f"  frac={st.frac:.3f}: {ratio:.3f}x  wins {st.wins}/{st.n}  → skip grader")
    if not promote:
        print("  No frac arm clears gate — keep prod 0.155")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
