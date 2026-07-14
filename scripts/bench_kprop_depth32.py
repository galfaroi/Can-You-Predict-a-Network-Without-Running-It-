#!/usr/bin/env python3
"""Cumulant propagation (kprop) raw-MSE benchmark at the challenge shape (256x32).

Reopens the ARC "crown jewel" MSP estimator (cumulant propagation) after the
2026-06-21 depth=32 benchmark (K=3 lost 4x to MC). This time:
  - Match the whest metric EXACTLY: ReLU on all 32 layers -> E[relu(Z_32)].
    kprop applies nonlin after the first D-1 layers, so we append one relu_kprop.
  - Sweep k_max in {1,2,3,4}; factorized for k>=3.
  - He-init weights (variance 2/width) = same distribution as build_mlp.
  - Report raw final-layer MSE vs high-N MC truth, plus wall time per k_max.

Run (kprop venv):
  .venv-kprop/bin/python scripts/bench_kprop_depth32.py
  .venv-kprop/bin/python scripts/bench_kprop_depth32.py --seeds 0 1 --kmax 1 2 3 --truth-n 2000000
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

torch.set_grad_enabled(False)
torch.set_default_dtype(torch.float64)

from mlp_kprop.mlp import MLP  # noqa: E402
from mlp_kprop.kprop_harmonic import mlp_kprop, nonlin_kprop  # noqa: E402
from mlp_kprop.wick import relu_wick_coef  # noqa: E402

WIDTH, DEPTH = 256, 32
PROD_RAW_MSE = 2.26e-6  # leaderboard 2.774e-7 dashboard: raw final-layer MSE mean


def gen_weights(seed: int) -> list[np.ndarray]:
    """He-init square weights, same distribution as local_engine.build_mlp."""
    rng = np.random.default_rng(seed)
    scale = (2.0 / WIDTH) ** 0.5
    return [(rng.standard_normal((WIDTH, WIDTH)) * scale) for _ in range(DEPTH)]


def mc_truth(weights: list[np.ndarray], n: int, bs: int, seed: int = 9000) -> np.ndarray:
    """High-N MC estimate of E[relu(final layer)] (per-neuron mean vector)."""
    rng = np.random.default_rng(seed)
    acc = np.zeros(WIDTH, dtype=np.float64)
    done = 0
    while done < n:
        b = min(bs, n - done)
        x = rng.standard_normal((b, WIDTH))
        for w in weights:
            x = np.maximum(x @ w, 0.0)
        acc += x.sum(axis=0)
        done += b
    return acc / n


def mc_at_k(weights: list[np.ndarray], k: int, seed: int) -> np.ndarray:
    """Plain MC estimate at budget-matched k (naive baseline)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((k, WIDTH))
    for w in weights:
        x = np.maximum(x @ w, 0.0)
    return x.mean(axis=0)


def build_kprop_mlp(weights: list[np.ndarray]) -> MLP:
    mlp = MLP(
        input_dim=WIDTH,
        hidden_dim=WIDTH,
        output_dim=WIDTH,
        num_layers=DEPTH,
        nonlin="relu",
        init_kind="he",
    ).double()
    for i, wt in enumerate(weights):
        # nn.Linear computes x @ W.T; whest computes x @ W_whest -> kprop_W = W_whest.T
        mlp.Ws[i].weight.data = torch.from_numpy(np.ascontiguousarray(wt.T))
    return mlp


def kprop_mean(mlp: MLP, k_max: int) -> np.ndarray:
    K_in = {
        1: torch.zeros(WIDTH, dtype=torch.float64),
        2: torch.eye(WIDTH, dtype=torch.float64),
    }
    factor = k_max >= 3
    K = mlp_kprop(mlp, K_in, k_max=k_max, use_avg_metric=False, factor=factor)
    # whest applies ReLU on all 32 layers; kprop MLP only nonlin on first D-1.
    # Must pass factor= through — unfactored relu_kprop tries to materialize n^d tensors.
    K = nonlin_kprop(K, relu_wick_coef, k_max=k_max, factor=factor)
    return K[1].to_tensor().cpu().numpy().astype(np.float64)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--kmax", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--truth-n", type=int, default=2_000_000)
    p.add_argument("--truth-bs", type=int, default=100_000)
    p.add_argument("--mc-k", type=int, default=9942, help="budget-matched naive MC k")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    print("=" * 92)
    print(f"kprop raw-MSE benchmark @ {WIDTH}x{DEPTH}  (ReLU on all layers, E[relu(Z_D)])")
    print("=" * 92)
    print(f"seeds={args.seeds}  k_max={args.kmax}  truth_N={args.truth_n:,}  mc_k={args.mc_k}")
    print(f"bar to beat: prod raw final-layer MSE ~ {PROD_RAW_MSE:.2e}\n")

    per_kmax_mse: dict[int, list[float]] = {k: [] for k in args.kmax}
    per_kmax_time: dict[int, list[float]] = {k: [] for k in args.kmax}
    mc_mse: list[float] = []
    truth_selfnoise: list[float] = []

    for seed in args.seeds:
        weights = gen_weights(seed)
        t0 = time.perf_counter()
        truth = mc_truth(weights, args.truth_n, args.truth_bs, seed=seed + 9000)
        # crude self-noise: second independent truth half for floor estimate
        truth2 = mc_truth(weights, args.truth_n // 4, args.truth_bs, seed=seed + 4242)
        floor = float(np.mean((truth - truth2) ** 2)) * (1.0 / (1 + 4))  # rough
        truth_selfnoise.append(floor)
        t_truth = time.perf_counter() - t0

        mc_pred = mc_at_k(weights, args.mc_k, seed=seed + 1)
        mc_mse.append(float(np.mean((mc_pred - truth) ** 2)))

        print(f"seed {seed}: truth {t_truth:.1f}s  |mu|_mean={np.mean(np.abs(truth)):.4f}  "
              f"truth_floor~{floor:.2e}  MC@k={args.mc_k} MSE={mc_mse[-1]:.3e}")

        mlp = build_kprop_mlp(weights)
        for k_max in args.kmax:
            t1 = time.perf_counter()
            try:
                pred = kprop_mean(mlp, k_max)
                dt = time.perf_counter() - t1
                mse = float(np.mean((pred - truth) ** 2))
                per_kmax_mse[k_max].append(mse)
                per_kmax_time[k_max].append(dt)
                print(f"    k_max={k_max}: MSE={mse:.3e}  ({dt:.1f}s)")
            except Exception as e:  # noqa: BLE001
                dt = time.perf_counter() - t1
                print(f"    k_max={k_max}: FAILED after {dt:.1f}s -> {type(e).__name__}: {e}")

    print("\n" + "=" * 92)
    print("SUMMARY (mean over seeds)")
    print("=" * 92)
    mc_mean = float(np.mean(mc_mse)) if mc_mse else float("nan")
    print(f"  naive MC @ k={args.mc_k}: raw MSE {mc_mean:.3e}")
    print(f"  truth self-noise floor: ~{np.mean(truth_selfnoise):.2e} (need kprop >> this to trust)")
    print(f"  prod (whitened+radial IS) raw MSE bar: {PROD_RAW_MSE:.2e}\n")
    print(f"  {'k_max':>6} {'raw MSE':>12} {'vs MC':>9} {'vs prod':>9} {'time/seed':>10}")
    print("  " + "-" * 52)
    for k_max in args.kmax:
        if not per_kmax_mse[k_max]:
            print(f"  {k_max:>6} {'(failed)':>12}")
            continue
        m = float(np.mean(per_kmax_mse[k_max]))
        t = float(np.mean(per_kmax_time[k_max]))
        print(f"  {k_max:>6} {m:>12.3e} {m/mc_mean:>8.2f}x {m/PROD_RAW_MSE:>8.2f}x {t:>9.1f}s")

    print("\nNext: if any k_max raw MSE < ~5e-7, refine truth (N=1e8) + measure flopscope cost.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
