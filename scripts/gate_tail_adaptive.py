"""Gate: tail-adaptive rules triggered by batch-observable signals (no truth).

Oracle arm uses truth_var (diagnostic upper bound only). Deployable arms use
signals computable from a single predict() batch: cov cond, batch y-var, W0 norm.

Run:
  python scripts/gate_tail_adaptive.py --quick
  python scripts/gate_tail_adaptive.py --seeds 50
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from estimator import _WHITEN_FIXED_FLOPS, _cov_einsum_flops, _sample_count  # noqa: E402
from gate_radial_l0 import fold_w0_from_u, forward_from_x  # noqa: E402
from gate_radial_strata import (  # noqa: E402
    hybrid_weighted_mean,
    radial_is_weights,
    sample_radial_antithetic_n,
    weighted_mean_antithetic,
)
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC  # noqa: E402
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
N_STRATA = 3
N_TRUTH = 50_000
CHUNK = 4096
BATCHES = 10
PASS_RATIO = 0.97
WIN_BAND = 0.03


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def flops_for_k(k: int) -> int:
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def adj_proxy(mse: float, flops: int, rm_s: float = 0.0) -> float:
    return mse * max(0.1, (flops + _LAMBDA_FLOPS_PER_SEC * rm_s) / BUDGET)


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


def batch_cov_cond(u_half: np.ndarray) -> float:
    cov = (u_half.T @ u_half) / float(u_half.shape[0])
    e = np.linalg.eigvalsh(cov)
    e = np.maximum(e, 1e-12)
    return float(e[-1] / e[0])


def batch_y_var(y: np.ndarray) -> float:
    return float(np.var(y))


def fold_w0_shrink(u_half: np.ndarray, w0: np.ndarray, alpha: float) -> np.ndarray:
    cov = (u_half.T @ u_half) / float(u_half.shape[0])
    if alpha > 0:
        cov = (1.0 - alpha) * cov + alpha * np.eye(WIDTH)
    w, v = np.linalg.eigh(cov)
    w = np.maximum(w, 1e-6)
    inv = (v / np.sqrt(w)) @ v.T
    return inv @ w0


def run_prod(
    weights: list[np.ndarray],
    k: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, float]]:
    _, _, x_rad, u_rad = sample_radial_antithetic_n(rng, k, N_STRATA, alpha_iid=0.0)
    assert x_rad is not None and u_rad is not None
    w_half = radial_is_weights(u_rad, N_STRATA)
    w0_fold = fold_w0_from_u(u_rad, weights[0])
    y = forward_from_x(weights, x_rad, w0_fold)
    pred = weighted_mean_antithetic(y, w_half)
    sig = {
        "cov_cond": batch_cov_cond(u_rad),
        "y_var": batch_y_var(y),
        "w0_fro": float(np.linalg.norm(weights[0], ord="fro")),
    }
    return pred, sig


def run_hybrid(
    weights: list[np.ndarray],
    k: int,
    rng: np.random.Generator,
    alpha_iid: float,
    shrink: float = 0.0,
) -> np.ndarray:
    x_iid, u_iid, x_rad, u_rad = sample_radial_antithetic_n(rng, k, N_STRATA, alpha_iid=alpha_iid)
    y_iid = y_rad = None
    w_rad = None
    if x_iid is not None and u_iid is not None:
        w0 = fold_w0_shrink(u_iid, weights[0], shrink) if shrink > 0 else fold_w0_from_u(u_iid, weights[0])
        y_iid = forward_from_x(weights, x_iid, w0)
    if x_rad is not None and u_rad is not None:
        w_rad = radial_is_weights(u_rad, N_STRATA)
        w0 = fold_w0_shrink(u_rad, weights[0], shrink) if shrink > 0 else fold_w0_from_u(u_rad, weights[0])
        y_rad = forward_from_x(weights, x_rad, w0)
    return hybrid_weighted_mean(y_iid, y_rad, w_rad, k)


def run_adaptive(
    weights: list[np.ndarray],
    k: int,
    rng: np.random.Generator,
    mode: str,
    truth_var: float | None = None,
) -> np.ndarray:
    if mode == "prod":
        pred, _ = run_prod(weights, k, rng)
        return pred

    if mode == "hybrid10":
        return run_hybrid(weights, k, rng, alpha_iid=0.10)

    if mode == "shrink_adapt":
        _, _, x_rad, u_rad = sample_radial_antithetic_n(rng, k, N_STRATA, alpha_iid=0.0)
        assert x_rad is not None and u_rad is not None
        cond = batch_cov_cond(u_rad)
        alpha = 0.02 if cond > 3.0 else 0.01 if cond > 2.6 else 0.0
        w_half = radial_is_weights(u_rad, N_STRATA)
        w0 = fold_w0_shrink(u_rad, weights[0], alpha)
        y = forward_from_x(weights, x_rad, w0)
        return weighted_mean_antithetic(y, w_half)

    if mode == "hybrid_if_yvar":
        _, _, x_rad, u_rad = sample_radial_antithetic_n(rng, k, N_STRATA, alpha_iid=0.0)
        assert x_rad is not None and u_rad is not None
        w0 = fold_w0_from_u(u_rad, weights[0])
        y_probe = forward_from_x(weights, x_rad, w0)
        if batch_y_var(y_probe) > 0.85:
            rng2 = np.random.default_rng(rng.integers(0, 2**31 - 1))
            return run_hybrid(weights, k, rng2, alpha_iid=0.10)
        w_half = radial_is_weights(u_rad, N_STRATA)
        return weighted_mean_antithetic(y_probe, w_half)

    if mode == "hybrid_if_w0":
        fro = float(np.linalg.norm(weights[0], ord="fro"))
        if fro > 23.0:
            return run_hybrid(weights, k, rng, alpha_iid=0.10)
        pred, _ = run_prod(weights, k, rng)
        return pred

    if mode == "hybrid_if_cond":
        _, _, x_rad, u_rad = sample_radial_antithetic_n(rng, k, N_STRATA, alpha_iid=0.0)
        assert x_rad is not None and u_rad is not None
        if batch_cov_cond(u_rad) > 2.55:
            rng2 = np.random.default_rng(rng.integers(0, 2**31 - 1))
            return run_hybrid(weights, k, rng2, alpha_iid=0.10)
        w_half = radial_is_weights(u_rad, N_STRATA)
        w0 = fold_w0_from_u(u_rad, weights[0])
        y = forward_from_x(weights, x_rad, w0)
        return weighted_mean_antithetic(y, w_half)

    if mode == "oracle_hybrid_if_truthvar":
        assert truth_var is not None
        if truth_var > 0.55:
            return run_hybrid(weights, k, rng, alpha_iid=0.10)
        pred, _ = run_prod(weights, k, rng)
        return pred

    if mode == "oracle_hybrid_if_truthvar_p50":
        assert truth_var is not None
        if truth_var > 0.35:
            return run_hybrid(weights, k, rng, alpha_iid=0.10)
        pred, _ = run_prod(weights, k, rng)
        return pred

    raise ValueError(mode)


@dataclass
class ArmResult:
    name: str
    mean_mse: float
    mean_adj: float
    worst_adj: float
    wins: int
    losses: int
    ties: int


def eval_arm(
    name: str,
    mode: str,
    seeds: list[int],
    k: int,
    flops: int,
    rm_s: float,
    truth_vars: dict[int, float],
    prod_adjs: dict[int, float],
) -> ArmResult:
    mses: list[float] = []
    adjs: list[float] = []
    wins = losses = ties = 0
    for seed in seeds:
        weights = [np.asarray(w, np.float64) for w in build_mlp(WIDTH, DEPTH, seed).weights]
        truth = truth_final(weights, seed)
        sm: list[float] = []
        for b in range(BATCHES):
            rng = np.random.default_rng(seed * 10_000 + b * 17)
            pred = run_adaptive(
                weights,
                k,
                rng,
                mode,
                truth_var=truth_vars.get(seed),
            )
            sm.append(float(np.mean((pred - truth) ** 2)))
        mse = float(np.mean(sm))
        adj = adj_proxy(mse, flops, rm_s)
        mses.append(mse)
        adjs.append(adj)
        pa = prod_adjs[seed]
        if adj < pa * (1.0 - WIN_BAND):
            wins += 1
        elif adj > pa * (1.0 + WIN_BAND):
            losses += 1
        else:
            ties += 1
    return ArmResult(
        name=name,
        mean_mse=float(np.mean(mses)),
        mean_adj=float(np.mean(adjs)),
        worst_adj=float(np.max(adjs)),
        wins=wins,
        losses=losses,
        ties=ties,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=50)
    args = p.parse_args()
    seeds = list(range(8)) if args.quick else list(range(args.seeds))

    k = _sample_count(BUDGET, WIDTH, DEPTH)
    flops = flops_for_k(k)

    t0 = time.perf_counter()
    truth_vars = {s: float(np.var(truth_final([np.asarray(w) for w in build_mlp(WIDTH, DEPTH, s).weights], s))) for s in seeds[:3]}
    rm_s = (time.perf_counter() - t0) / 3.0

    truth_vars = {
        s: float(np.var(truth_final([np.asarray(w) for w in build_mlp(WIDTH, DEPTH, s).weights], s)))
        for s in seeds
    }

    prod_adjs: dict[int, float] = {}
    for seed in seeds:
        weights = [np.asarray(w, np.float64) for w in build_mlp(WIDTH, DEPTH, seed).weights]
        truth = truth_final(weights, seed)
        sm = []
        for b in range(BATCHES):
            rng = np.random.default_rng(seed * 10_000 + b * 17)
            pred, _ = run_prod(weights, k, rng)
            sm.append(float(np.mean((pred - truth) ** 2)))
        prod_adjs[seed] = adj_proxy(float(np.mean(sm)), flops, rm_s)

    arms = [
        ("prod", "prod"),
        ("hybrid10_global", "hybrid10"),
        ("shrink_adapt_cond", "shrink_adapt"),
        ("hybrid_if_yvar>0.85", "hybrid_if_yvar"),
        ("hybrid_if_w0fro>23", "hybrid_if_w0"),
        ("hybrid_if_cond>2.55", "hybrid_if_cond"),
        ("oracle_hybrid_truthvar>0.55", "oracle_hybrid_if_truthvar"),
        ("oracle_hybrid_truthvar>0.35", "oracle_hybrid_if_truthvar_p50"),
    ]

    print("=" * 88)
    print(f"Tail-adaptive gate  k={k}  seeds={len(seeds)}  batches={BATCHES}")
    print("=" * 88)
    print(f"{'arm':>32} {'mean_adj':>12} {'vs prod':>9} {'worst_adj':>12} {'W/T/L':>12}")
    print("-" * 88)

    prod_adj_mean = float(np.mean(list(prod_adjs.values())))
    results: list[ArmResult] = []
    for name, mode in arms:
        r = eval_arm(name, mode, seeds, k, flops, rm_s, truth_vars, prod_adjs)
        results.append(r)
        ratio = r.mean_adj / prod_adj_mean
        print(
            f"{r.name:>32} {r.mean_adj:12.3e} {ratio:9.3f}x {r.worst_adj:12.3e} "
            f"{r.wins:3d}/{r.ties:3d}/{r.losses:3d}"
        )

    best = min(results[1:], key=lambda r: r.mean_adj)
    print("\nBest non-prod:", best.name, f"{best.mean_adj / prod_adj_mean:.3f}x")
    if best.mean_adj / prod_adj_mean <= PASS_RATIO:
        print("PASS — promote candidate to grader A/B")
    else:
        print("FAIL — no deployable arm beats prod aggregate")

    oracle = next(r for r in results if r.name.startswith("oracle_hybrid_truthvar>0.55"))
    print(
        f"\nOracle ceiling (truth_var>0.55 → hybrid): mean {oracle.mean_adj / prod_adj_mean:.3f}x, "
        f"worst {oracle.worst_adj / max(prod_adjs.values()):.3f}x vs prod worst"
    )


if __name__ == "__main__":
    main()
