"""post_l0 vs plain MC at reduced k — tertile imbalance vs MSE gain.

At prod k≈9942, ||u||² tertile counts sit within ~2% of ⅓ each, so post_l0 ≈
plain mean. This sweeps k down (including <10% budget util and <10% of prod k)
and measures tertile spread vs MSE ratio on the same MLPs/truth.

Run: python scripts/diag_post_l0_low_k.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from estimator import (  # noqa: E402
    _BUDGET_FRACTION,
    _WHITEN_FIXED_FLOPS,
    _cov_einsum_flops,
    _sample_count,
)
from gate_strat_norm import (  # noqa: E402
    aggregate_post_l0,
    aggregate_prod,
    forward_y_h12,
    sample_iid_antithetic,
)
from whestbench.scoring import ContestSpec, make_contest  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
N_TRUTH = 200_000
CHUNK = 4096
N_MLPS = 10
SEED = 42
BATCHES = 8
K_PROD = _sample_count(BUDGET, WIDTH, DEPTH)
PER_SAMPLE = DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def even_k(k: int) -> int:
    k = int(max(32, k))
    return k - (k & 1)


def flops_for_k(k: int) -> int:
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * PER_SAMPLE


def budget_util(k: int) -> float:
    return flops_for_k(k) / float(BUDGET)


def k_for_util(target: float) -> int:
    lo, hi = 32, K_PROD
    while lo < hi:
        mid = even_k((lo + hi + 1) // 2)
        if budget_util(mid) <= target:
            lo = mid + 2
        else:
            hi = mid - 2
    return even_k(hi)


def tertile_stats(u_half: np.ndarray) -> tuple[tuple[float, float, float], float]:
    q1 = chi2.ppf(1 / 3, WIDTH)
    q2 = chi2.ppf(2 / 3, WIDTH)
    r2 = np.sum(u_half * u_half, axis=1)
    n = u_half.shape[0]
    fracs = (
        float(np.mean(r2 <= q1)),
        float(np.mean((r2 > q1) & (r2 <= q2))),
        float(np.mean(r2 > q2)),
    )
    imbalance = max(abs(f - 1 / 3) for f in fracs)
    return fracs, imbalance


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


def run_pair(
    weights: list[np.ndarray],
    truth: np.ndarray,
    k: int,
    seed: int,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    x = sample_iid_antithetic(rng, k)
    y, _, u = forward_y_h12(weights, x)
    mse_plain = float(np.mean((aggregate_prod(y) - truth) ** 2))
    mse_post = float(np.mean((aggregate_post_l0(y, u) - truth) ** 2))
    _, imb = tertile_stats(u)
    return mse_plain, mse_post, imb


def main() -> None:
    k_targets = [
        ("prod", K_PROD),
        ("util10%", k_for_util(0.10)),
        ("util5%", k_for_util(0.05)),
        ("util2%", k_for_util(0.02)),
        ("k10%ofProd", even_k(int(K_PROD * 0.10))),
        ("k5%ofProd", even_k(int(K_PROD * 0.05))),
        ("k1%ofProd", even_k(int(K_PROD * 0.01))),
    ]
    seen: set[int] = set()
    ks: list[tuple[str, int]] = []
    for label, k in k_targets:
        if k not in seen:
            seen.add(k)
            ks.append((label, k))

    spec = ContestSpec(
        width=WIDTH,
        depth=DEPTH,
        n_mlps=N_MLPS,
        flop_budget=BUDGET,
        ground_truth_samples=N_TRUTH,
        seed=SEED,
    )
    mlps = make_contest(spec).mlps
    truths = [truth_final([np.asarray(w, np.float64) for w in m.weights], int(m.seed)) for m in mlps]

    print("post_l0 vs plain @ reduced k (whest make_contest seed=42)")
    print(f"K_prod={K_PROD}  n_mlps={N_MLPS}  batches={BATCHES}  truth_n={N_TRUTH}\n")
    print(
        f"{'label':>12} {'k':>6} {'util%':>7} {'imb±1/3':>9} "
        f"{'plain MSE':>12} {'post MSE':>12} {'post/plain':>11} {'win%':>6}"
    )
    print("-" * 88)

    for label, k in ks:
        plain_ms: list[float] = []
        post_ms: list[float] = []
        imbs: list[float] = []
        for mlp, truth in zip(mlps, truths):
            weights = [np.asarray(w, np.float64) for w in mlp.weights]
            for b in range(BATCHES):
                seed = int(mlp.seed) + b * 17
                mp, mpost, imb = run_pair(weights, truth, k, seed)
                plain_ms.append(mp)
                post_ms.append(mpost)
                imbs.append(imb)

        mu_p = float(np.mean(plain_ms))
        mu_post = float(np.mean(post_ms))
        ratio = mu_post / mu_p if mu_p else float("nan")
        win_pct = 100.0 * float(np.mean([a > b for a, b in zip(plain_ms, post_ms)]))
        imb_med = float(np.median(imbs))
        imb_p90 = float(np.percentile(imbs, 90))
        print(
            f"{label:>12} {k:6d} {budget_util(k)*100:6.2f}% "
            f"{imb_med:5.3f}/{imb_p90:4.3f} "
            f"{mu_p:12.3e} {mu_post:12.3e} {ratio:11.3f}x {win_pct:5.1f}%"
        )

    print("\nimb±1/3 = median/p90 max |frac_h − ⅓| over batches (higher → buckets less uniform)")
    print("win% = fraction of runs where post_l0 MSE < plain MSE")
    n_half = ks[-1][1] // 2
    sd_tert = math.sqrt(n_half / 3 * (1 - 1 / 3))
    print(
        f"\nAt k={ks[-1][1]} (half={n_half}): expected tertile count sd ≈ {sd_tert:.1f} "
        f"({100*sd_tert/(n_half/3):.1f}% of mean count {n_half/3:.0f})"
    )


if __name__ == "__main__":
    main()
