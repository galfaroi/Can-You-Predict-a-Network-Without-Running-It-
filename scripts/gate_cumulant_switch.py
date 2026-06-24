"""Cumulant / cov-prop head + MC tail switch gate (arXiv:2605.05179 thesis).

Tests: propagate analytically (K=2 covariance closure = cumulant order 2) through
hidden layers 0..pivot, then Monte Carlo on the remaining layers.

Also includes the reverse telescoping path from EXPERIMENTS.md:
  MC prefix (prod whitened) -> cov-prop suffix from batch (mu, Sigma) at pivot.

K=3 factorized cumulant propagation (paper best) is NOT vendored here; this gate
uses the in-repo K=2 closure (``examples/03_covariance_propagation.py``). Vendor
K=3 benchmarks are in EXPERIMENTS.md (full stack ~4x worse than prod @ depth 32).

Methods @ fixed k:
  prod                 whitened antithetic MC (estimator path)
  cov_head_mc_tail     K=2 cov to pivot, sample h~N(mu,Sigma), MC suffix
  mc_head_cov_tail     MC prefix to pivot, cov-prop suffix from batch moments
  cov_full             K=2 cov through all layers (no MC)

Run: python scripts/gate_cumulant_switch.py
     python scripts/gate_cumulant_switch.py --quick
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import flopscope as flops
import flopscope.numpy as fnp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from estimator import _sample_count, _whiten_fold  # noqa: E402
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
N_TRUTH = 60_000
CHUNK = 4096
N_HIDDEN = DEPTH - 1  # weights[0]..weights[N_HIDDEN-1] hidden; weights[N_HIDDEN] final
# Last hidden index with post-ReLU state before final linear layer
MAX_PIVOT = N_HIDDEN - 1  # 30 @ depth=32
PIVOTS = (0, 2, 4, 8, 12, 16, 20, 24, 28, 30)
_COV_JITTER = 1e-5


def _relu_cov_step(
    w: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """One linear + ReLU K=2 closure step (numpy float64)."""
    w = np.asarray(w, dtype=np.float64)
    mu_pre = w.T @ mu
    cov_pre = w.T @ cov @ w
    var_pre = np.maximum(np.diag(cov_pre), 1e-12)
    sigma_pre = np.sqrt(var_pre)
    alpha = mu_pre / sigma_pre
    al = fnp.asarray(alpha, fnp.float32)
    phi = np.asarray(flops.stats.norm.pdf(al), dtype=np.float64)
    Phi = np.asarray(flops.stats.norm.cdf(al), dtype=np.float64)
    mu_post = mu_pre * Phi + sigma_pre * phi
    ez2 = (mu_pre * mu_pre + var_pre) * Phi + mu_pre * sigma_pre * phi
    var_post = np.maximum(ez2 - mu_post * mu_post, 0.0)
    gain = np.where(sigma_pre > 1e-12, Phi, 0.0)
    cov_post = np.outer(gain, gain) * cov_pre
    np.fill_diagonal(cov_post, var_post)
    return mu_post, cov_post


def cov_prop_to_pivot(
    weights: list[np.ndarray],
    pivot: int,
) -> tuple[np.ndarray, np.ndarray]:
    """K=2 state after ReLU at hidden layer ``pivot`` (0-indexed hidden)."""
    mu = np.zeros(WIDTH, dtype=np.float64)
    cov = np.eye(WIDTH, dtype=np.float64)
    for li in range(pivot + 1):
        mu, cov = _relu_cov_step(weights[li], mu, cov)
    return mu, cov


def cov_prop_suffix(
    weights: list[np.ndarray],
    pivot: int,
    mu: np.ndarray,
    cov: np.ndarray,
) -> np.ndarray:
    """Continue K=2 through hidden (pivot+1)..end and final linear+ReLU mean."""
    for li in range(pivot + 1, N_HIDDEN):
        mu, cov = _relu_cov_step(weights[li], mu, cov)
    w_final = np.asarray(weights[N_HIDDEN], dtype=np.float64)
    mu_pre = w_final.T @ mu
    cov_pre = w_final.T @ cov @ w_final
    var_pre = np.maximum(np.diag(cov_pre), 1e-12)
    sigma_pre = np.sqrt(var_pre)
    alpha = mu_pre / sigma_pre
    al = fnp.asarray(alpha, fnp.float32)
    phi = np.asarray(flops.stats.norm.pdf(al), dtype=np.float64)
    Phi = np.asarray(flops.stats.norm.cdf(al), dtype=np.float64)
    return mu_pre * Phi + sigma_pre * phi


def sample_from_cov(mu: np.ndarray, cov: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    cov = cov + np.eye(cov.shape[0], dtype=np.float64) * _COV_JITTER
    L = np.linalg.cholesky(cov)
    z = rng.standard_normal((k, WIDTH))
    return mu + z @ L.T


def mc_suffix(h: np.ndarray, weights: list[np.ndarray], start_hidden: int) -> np.ndarray:
    out = h
    for li in range(start_hidden, N_HIDDEN):
        out = np.maximum(out @ weights[li], 0.0)
    return np.maximum(out @ weights[N_HIDDEN], 0.0)


def prod_forward_to_pivot(
    weights: list[np.ndarray],
    k: int,
    pivot: int,
    seed: int,
) -> np.ndarray:
    """Whitened antithetic MC activations after hidden layer ``pivot``."""
    rng = fnp.random.default_rng(seed)
    u = rng.standard_normal((k // 2, WIDTH), dtype=fnp.float32)
    x = fnp.concatenate([u, -u], axis=0)
    h = np.asarray(_whiten_fold(x, fnp.asarray(weights[0], fnp.float32)), dtype=np.float64)
    for li in range(1, pivot + 1):
        h = np.maximum(h @ weights[li], 0.0)
    return h


def prod_final_batch(weights: list[np.ndarray], k: int, seed: int) -> np.ndarray:
    h = prod_forward_to_pivot(weights, k, MAX_PIVOT, seed)
    z = mc_suffix(h, weights, N_HIDDEN)
    return z


def cov_head_mc_tail(
    weights: list[np.ndarray],
    pivot: int,
    k: int,
    seed: int,
) -> np.ndarray:
    mu, cov = cov_prop_to_pivot(weights, pivot)
    rng = np.random.default_rng(seed)
    h = sample_from_cov(mu, cov, k, rng)
    h = np.maximum(h, 0.0)
    z = mc_suffix(h, weights, pivot + 1)
    return z.mean(0)


def mc_head_cov_tail(
    weights: list[np.ndarray],
    pivot: int,
    k: int,
    seed: int,
) -> np.ndarray:
    h = prod_forward_to_pivot(weights, k, pivot, seed)
    mu_b = h.mean(0)
    cov_b = (h.T @ h) / float(h.shape[0]) - np.outer(mu_b, mu_b)
    cov_b = 0.5 * (cov_b + cov_b.T)
    return cov_prop_suffix(weights, pivot, mu_b, cov_b)


def cov_full_mean(weights: list[np.ndarray], pivot: int = MAX_PIVOT) -> np.ndarray:
    mu, cov = cov_prop_to_pivot(weights, pivot)
    return cov_prop_suffix(weights, pivot, mu, cov)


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="4 seeds x 4 batches")
    args = parser.parse_args()

    seeds = list(range(4 if args.quick else 10))
    batches = 4 if args.quick else 8
    k = _sample_count(BUDGET, WIDTH, DEPTH)

    print("=" * 72)
    print("Cumulant switch gate (K=2 cov head / MC tail)")
    print("=" * 72)
    print(f"k={k}  seeds={len(seeds)}  batches={batches}")
    print(f"pivots={PIVOTS}  (K=3 needs mlp_cumulant_propagation vendor clone)\n")

    truths: dict[int, tuple[list[np.ndarray], np.ndarray]] = {}
    for s in seeds:
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = (w, truth_final(w, s))

    prod_mses: list[float] = []
    cov_full_mse: list[float] = []

    head_cov: dict[int, list[float]] = {p: [] for p in PIVOTS}
    head_mc: dict[int, list[float]] = {p: [] for p in PIVOTS}

    for s in seeds:
        w, tr = truths[s]
        for b in range(batches):
            seed = s * 10_000 + b * 17
            z = prod_final_batch(w, k, seed)
            prod_mses.append(float(np.mean((z.mean(0) - tr) ** 2)))
            cf = cov_full_mean(w)
            cov_full_mse.append(float(np.mean((cf - tr) ** 2)))
            for p in PIVOTS:
                zh = cov_head_mc_tail(w, p, k, seed + 1)
                head_cov[p].append(float(np.mean((zh - tr) ** 2)))
                zm = mc_head_cov_tail(w, p, k, seed + 2)
                head_mc[p].append(float(np.mean((zm - tr) ** 2)))

    prod_mean = float(np.mean(prod_mses))
    cf_mean = float(np.mean(cov_full_mse))

    print(f"{'method':>22} {'pivot':>6} {'mean MSE':>12} {'vs prod':>10}")
    print("-" * 54)
    print(f"{'prod (whiten MC)':>22} {'—':>6} {prod_mean:>12.3e} {1.0:>10.3f}x")
    print(f"{'cov_full (K=2 all)':>22} {'all':>6} {cf_mean:>12.3e} {cf_mean/prod_mean:>10.3f}x")
    print()
    for p in PIVOTS:
        hc = float(np.mean(head_cov[p]))
        hm = float(np.mean(head_mc[p]))
        print(f"{'cov_head_mc_tail':>22} {p:>6} {hc:>12.3e} {hc/prod_mean:>10.3f}x")
        print(f"{'mc_head_cov_tail':>22} {p:>6} {hm:>12.3e} {hm/prod_mean:>10.3f}x")

    best_p_cov = min(PIVOTS, key=lambda p: float(np.mean(head_cov[p])))
    best_p_mc = min(PIVOTS, key=lambda p: float(np.mean(head_mc[p])))
    best_cov = float(np.mean(head_cov[best_p_cov]))
    best_mc = float(np.mean(head_mc[best_p_mc]))

    print("\n--- Best pivot per direction ---")
    print(f"  cov_head_mc_tail: pivot={best_p_cov}  MSE={best_cov:.3e}  ({best_cov/prod_mean:.3f}x prod)")
    print(f"  mc_head_cov_tail: pivot={best_p_mc}  MSE={best_mc:.3e}  ({best_mc/prod_mean:.3f}x prod)")

    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    if best_cov < 0.97 * prod_mean or best_mc < 0.97 * prod_mean:
        print(
            f"  MARGINAL — best hybrid {min(best_cov, best_mc)/prod_mean:.3f}x prod "
            f"(K=2 only; re-gate with vendor K=3 before submit)."
        )
    else:
        print(
            f"  CLOSED — cumulant/cov head→MC tail (and reverse) do not beat prod "
            f"@ fixed k (best cov_head {best_cov/prod_mean:.3f}x, mc_head {best_mc/prod_mean:.3f}x)."
        )


if __name__ == "__main__":
    main()
