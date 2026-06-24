"""B′ gate: L0 radial stratification with optional pilot/main budget split.

Compares production whitened MC against:

  prod              — i.i.d. antithetic + batch fold-whiten (estimator.py path)
  radial_same_k     — radial ||u||² tertiles @ same k and FLOPs as prod
  radial_pilot    — k_pilot i.i.d. draws fit whitening only; k_main radial @
                      remaining budget (main samples excluded from Σ̂)

Pilot/main saves full-depth forwards on pilot samples and skips main-batch cov
einsum. **Note:** decoupled Σ̂_pilot from radial main breaks fold-whiten — this
arm is expected to fail; kept as a negative control.

Run: python scripts/gate_radial_l0.py
"""

from __future__ import annotations

import sys
import time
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
PILOT_K = 512
_CHI2_Q1 = float(chi2.ppf(1 / 3, WIDTH))
_CHI2_Q2 = float(chi2.ppf(2 / 3, WIDTH))
PASS_RATIO = 0.97


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def even_k(k: int) -> int:
    k = int(max(32, min(1_000_000, k)))
    return k - (k & 1)


def k_main_for_pilot(budget: int, k_pilot: int) -> int:
    flop_budget = int(_BUDGET_FRACTION * budget)
    pilot_cov = _cov_einsum_flops(k_pilot, WIDTH)
    k_main = (flop_budget - _WHITEN_FIXED_FLOPS - pilot_cov) // per_sample_flops()
    return even_k(k_main)


def flops_prod(k: int) -> int:
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def flops_radial_pilot(k_pilot: int, k_main: int) -> int:
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k_pilot, WIDTH) + k_main * per_sample_flops()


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


def fold_w0_from_u(u: np.ndarray, w0: np.ndarray) -> np.ndarray:
    cov = (u.T @ u) / float(u.shape[0])
    w = cov.shape[0]
    L = np.linalg.cholesky(cov + np.eye(w, dtype=np.float64) * 1e-6)
    return np.linalg.solve(L.T, w0)


def forward_from_x(weights: list[np.ndarray], x: np.ndarray, w0_fold: np.ndarray) -> np.ndarray:
    h = np.maximum(x @ w0_fold, 0.0)
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    z = h @ weights[-1]
    return np.maximum(z, 0.0)


def sample_iid_antithetic(rng: np.random.Generator, k: int) -> tuple[np.ndarray, np.ndarray]:
    u = rng.standard_normal((k // 2, WIDTH))
    x = np.vstack([u, -u])
    return x, u


def sample_radial_antithetic(rng: np.random.Generator, k: int) -> tuple[np.ndarray, np.ndarray]:
    n_pairs = k // 2
    base, rem = divmod(n_pairs, N_STRATA)
    counts = [base + (1 if s < rem else 0) for s in range(N_STRATA)]
    blocks: list[np.ndarray] = []
    for s, n_s in enumerate(counts):
        if n_s == 0:
            continue
        u_cdf = rng.uniform(s / N_STRATA, (s + 1) / N_STRATA, size=n_s)
        r2 = chi2.ppf(u_cdf, WIDTH)
        dirs = rng.standard_normal((n_s, WIDTH))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
        blocks.append(dirs * np.sqrt(r2)[:, None])
    u = np.vstack(blocks)
    rng.shuffle(u)
    x = np.vstack([u, -u])
    return x, u


def chi2_tertile_masks(r2: np.ndarray) -> list[np.ndarray]:
    return [r2 <= _CHI2_Q1, (r2 > _CHI2_Q1) & (r2 <= _CHI2_Q2), r2 > _CHI2_Q2]


def aggregate_stratified(y: np.ndarray, u: np.ndarray) -> np.ndarray:
    n = u.shape[0]
    r2 = np.sum(u * u, axis=1)
    out = np.zeros(WIDTH, dtype=np.float64)
    for pi, mask in zip(STRAT_PI, chi2_tertile_masks(r2)):
        if not np.any(mask):
            continue
        idx = np.concatenate([np.where(mask)[0], np.where(mask)[0] + n])
        out += pi * y[idx].mean(0)
    return out


def estimate_prod(weights: list[np.ndarray], k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x, u = sample_iid_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    y = forward_from_x(weights, x, w0_fold)
    return y.mean(0)


def estimate_radial_same_k(weights: list[np.ndarray], k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    y = forward_from_x(weights, x, w0_fold)
    return aggregate_stratified(y, u)


def estimate_radial_pilot(
    weights: list[np.ndarray],
    k_pilot: int,
    k_main: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u_pilot = rng.standard_normal((k_pilot // 2, WIDTH))
    w0_fold = fold_w0_from_u(u_pilot, weights[0])
    x, u = sample_radial_antithetic(rng, k_main)
    y = forward_from_x(weights, x, w0_fold)
    return aggregate_stratified(y, u)


def main() -> None:
    k_prod_val = _sample_count(BUDGET, WIDTH, DEPTH)
    k_main = k_main_for_pilot(BUDGET, PILOT_K)
    f_prod = flops_prod(k_prod_val)
    f_pilot = flops_radial_pilot(PILOT_K, k_main)

    print("=" * 72)
    print("B′ gate — L0 radial strat + pilot/main whitening split")
    print("=" * 72)
    print(f"B={BUDGET:.2e}  frac={_BUDGET_FRACTION}  pilot_k={PILOT_K}")
    print(f"prod k={k_prod_val}  F/B={f_prod / BUDGET:.4f}")
    print(f"pilot k_main={k_main}  F/B={f_pilot / BUDGET:.4f}  Δk_main={k_main - k_prod_val:+d}")
    print(f"χ² tertiles @ w={WIDTH}: q1={_CHI2_Q1:.3f}  q2={_CHI2_Q2:.3f}\n")

    truths: dict[int, tuple[list[np.ndarray], np.ndarray]] = {}
    for s in SEEDS:
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = (w, truth_final(w, s))

    methods = ("prod", "radial_same_k", "radial_pilot")
    mses: dict[str, list[float]] = {m: [] for m in methods}

    t0 = time.perf_counter()
    for s in SEEDS:
        w, tr = truths[s]
        for b in range(BATCHES):
            seed = s * 10_000 + b * 17
            preds = {
                "prod": estimate_prod(w, k_prod_val, seed),
                "radial_same_k": estimate_radial_same_k(w, k_prod_val, seed),
                "radial_pilot": estimate_radial_pilot(w, PILOT_K, k_main, seed),
            }
            for name, pred in preds.items():
                mses[name].append(float(np.mean((pred - tr) ** 2)))
    elapsed = time.perf_counter() - t0
    rm_per_call = elapsed / (len(SEEDS) * BATCHES * len(methods))

    print(f"{'method':>14} {'mean MSE':>12} {'vs prod':>9} {'adj*':>12} {'adj/prod':>9}")
    print("-" * 62)
    prod_mse = float(np.mean(mses["prod"]))
    prod_adj = adj_proxy(prod_mse, f_prod, rm_per_call)
    rows: list[tuple[str, float, float, float]] = []
    for name in methods:
        mu = float(np.mean(mses[name]))
        flops = f_prod if name != "radial_pilot" else f_pilot
        adj = adj_proxy(mu, flops, rm_per_call)
        rows.append((name, mu, mu / prod_mse, adj))
        print(
            f"{name:>14} {mu:>12.3e} {mu / prod_mse:>9.3f}x {adj:>12.3e} {adj / prod_adj:>9.3f}x"
        )
    print("* adj_proxy uses analytic F only (rm shared); grader adds λ·R_m per path.\n")

    print("--- Per-seed MSE ratio vs prod (batch mean) ---")
    for s in SEEDS:
        idx = slice(s * BATCHES, (s + 1) * BATCHES)
        pm = float(np.mean(mses["prod"][idx]))
        parts = [f"prod={pm:.2e}"]
        for name in methods[1:]:
            mm = float(np.mean(mses[name][idx]))
            parts.append(f"{name}={mm / pm:.3f}x")
        print(f"  seed {s:2d}: " + "  ".join(parts))

    best = min(rows, key=lambda r: r[3])
    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    if best[0] != "prod" and best[3] < PASS_RATIO * prod_adj:
        print(
            f"  MARGINAL PASS — {best[0]} adj {best[3] / prod_adj:.3f}x vs prod "
            f"(MSE {best[2]:.3f}x). Next: fnp estimator_radial_l0.py + grader A/B."
        )
    elif best[0] == "radial_same_k" and best[2] < PASS_RATIO:
        print(
            f"  MSE WIN @ same k — radial_same_k MSE {best[2]:.3f}x but adj {best[3] / prod_adj:.3f}x; "
            "check budget-normalized score before grader."
        )
    else:
        print(
            f"  CLOSED — no method beats prod adj_proxy by >{(1 - PASS_RATIO) * 100:.0f}% "
            f"(best={best[0]} adj {best[3] / prod_adj:.3f}x, MSE {best[2]:.3f}x)."
        )
    if float(np.mean(mses["radial_pilot"])) > 1e-3:
        print(
            "  radial_pilot: CLOSED — pilot Σ̂ on i.i.d. u cannot fold-whiten a radial main "
            "batch; use radial_same_k (same-batch Σ̂ + stratified u) instead."
        )


if __name__ == "__main__":
    main()
