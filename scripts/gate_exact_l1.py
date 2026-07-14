"""Gate: exact layer-1 ReLU mean on plain (no-whiten) antithetic MC.

Tests the Phase-1 forum recipe ingredient in isolation:
  z⁽¹⁾ = x @ W⁽⁰⁾ with x ~ N(0,I) ⇒ E[ReLU(z⁽¹⁾)_i] = ||W⁽⁰⁾_{:,i}|| / √(2π).

Arms @ fixed plain-MC k (no fold-whiten, no radial IS):
  plain_mc          — full-depth antithetic MC, final-layer mean
  l1_cv_pooled      — CV: y - β (h1 - μ1_exact), single β per neuron from batch OLS
  l1_cv_diag        — CV with diagonal β_j = cov(y_j,h1_j)/var(h1_j)
  l1_rb_cond_mean   — Rao–Blackwell-ish: replace h1 by μ1 in linear E[y|h1] correction only
                      (same as l1_cv with β=1 on centered h1 — included for sanity)

Reference (different estimator family):
  prod_radial       — fold-whiten + L0 radial IS @ prod k (~9942)

Run: .venv/bin/python scripts/gate_exact_l1.py --seeds 20 --batches 12
"""

from __future__ import annotations

import argparse
import math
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
from gate_radial_l0 import (  # noqa: E402
    aggregate_stratified,
    fold_w0_from_u,
    forward_from_x,
    sample_iid_antithetic,
    sample_radial_antithetic,
)
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC  # noqa: E402
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
N_TRUTH = 60_000
CHUNK = 4096
N_STRATA = 3
PASS_RATIO = 0.97
_CHI2_Q1 = float(chi2.ppf(1 / 3, WIDTH))
_CHI2_Q2 = float(chi2.ppf(2 / 3, WIDTH))


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def even_k(k: int) -> int:
    k = int(max(32, min(1_000_000, k)))
    return k - (k & 1)


def k_plain_mc(budget: int, frac: float = _BUDGET_FRACTION) -> int:
    """Sample count for full-depth MC without whitening overhead."""
    flop_budget = int(frac * budget)
    return even_k(flop_budget // max(per_sample_flops(), 1))


def flops_plain(k: int) -> int:
    return k * per_sample_flops()


def flops_prod(k: int) -> int:
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def adj_proxy(mse: float, flops: int, rm_s: float = 0.0) -> float:
    util = (flops + _LAMBDA_FLOPS_PER_SEC * rm_s) / BUDGET
    return mse * max(0.1, util)


def exact_l1_mean(w0: np.ndarray) -> np.ndarray:
    """E[ReLU(x @ W0)] for x ~ N(0,I); W0 shape (width, width), columns = output neurons."""
    col_norms = np.linalg.norm(w0, axis=0)
    return col_norms / math.sqrt(2.0 * math.pi)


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


def forward_h1_y(weights: list[np.ndarray], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h1 = np.maximum(x @ weights[0], 0.0)
    h = h1
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    y = np.maximum(h @ weights[-1], 0.0)
    return h1, y


def radial_is_weights(u: np.ndarray) -> np.ndarray:
    n = u.shape[0]
    r2 = np.sum(u * u, axis=1)
    w = np.zeros(n, dtype=np.float64)
    pi = 1.0 / N_STRATA
    masks = [
        r2 <= _CHI2_Q1,
        (r2 > _CHI2_Q1) & (r2 <= _CHI2_Q2),
        r2 > _CHI2_Q2,
    ]
    for mask in masks:
        nh = int(np.count_nonzero(mask))
        if nh > 0:
            w[mask] = pi * n / nh
    return w


def weighted_mean(y: np.ndarray, w_half: np.ndarray) -> np.ndarray:
    w_full = np.concatenate([w_half, w_half])
    return (y * w_full[:, None]).sum(0) / w_full.sum()


def estimate_plain_mc(weights: list[np.ndarray], k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x, _ = sample_iid_antithetic(rng, k)
    _, y = forward_h1_y(weights, x)
    return y.mean(0)


def estimate_l1_cv(
    weights: list[np.ndarray],
    k: int,
    seed: int,
    *,
    diag_beta: bool,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x, _ = sample_iid_antithetic(rng, k)
    mu1 = exact_l1_mean(weights[0])
    h1, y = forward_h1_y(weights, x)
    dh = h1 - mu1[None, :]
    if diag_beta:
        beta = np.zeros(WIDTH, dtype=np.float64)
        for j in range(WIDTH):
            v = float(np.var(dh[:, j]))
            if v > 1e-18:
                beta[j] = float(np.cov(y[:, j], dh[:, j])[0, 1] / v)
    else:
        y_flat = y.reshape(-1)
        dh_flat = dh.reshape(-1)
        v = float(np.var(dh_flat))
        b = float(np.cov(y_flat, dh_flat)[0, 1] / v) if v > 1e-18 else 0.0
        beta = np.full(WIDTH, b, dtype=np.float64)
    y_cv = y - dh * beta[None, :]
    return y_cv.mean(0)


def estimate_prod_radial(weights: list[np.ndarray], k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    y = forward_from_x(weights, x, w0_fold)
    return aggregate_stratified(y, u)


def verify_exact_l1_formula(weights: list[np.ndarray], seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((500_000, WIDTH))
    h1 = np.maximum(x @ weights[0], 0.0)
    mc = h1.mean(0)
    ex = exact_l1_mean(weights[0])
    rel = np.max(np.abs(mc - ex) / (np.abs(ex) + 1e-8))
    print(f"  exact L1 check seed={seed}: max rel err vs 500k MC = {rel:.2e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact L1 gate on plain antithetic MC")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--quick", action="store_true", help="5 seeds × 6 batches")
    args = parser.parse_args()
    if args.quick:
        args.seeds = 5
        args.batches = 6

    seeds = list(range(args.seeds))
    k_plain = k_plain_mc(BUDGET)
    k_prod = _sample_count(BUDGET, WIDTH, DEPTH)
    f_plain = flops_plain(k_plain)
    f_prod = flops_prod(k_prod)

    print("=" * 72)
    print("Gate — exact L1 on plain (no-whiten) antithetic MC")
    print("=" * 72)
    print(f"B={BUDGET:.2e}  frac={_BUDGET_FRACTION}")
    print(f"plain k={k_plain}  F/B={f_plain / BUDGET:.4f}  (~{f_plain / 1e9:.2f} GF)")
    print(f"prod  k={k_prod}   F/B={f_prod / BUDGET:.4f}  Δk_plain-prod={k_plain - k_prod:+d}")
    print()

    print("Formula verification:")
    for s in seeds[:3]:
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        verify_exact_l1_formula(w, s)
    print()

    truths: dict[int, tuple[list[np.ndarray], np.ndarray]] = {}
    for s in seeds:
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = (w, truth_final(w, s))

    methods = ("plain_mc", "l1_cv_pooled", "l1_cv_diag", "prod_radial")
    mses: dict[str, list[float]] = {m: [] for m in methods}

    t0 = time.perf_counter()
    for s in seeds:
        w, tr = truths[s]
        for b in range(args.batches):
            seed = s * 10_000 + b * 17
            preds = {
                "plain_mc": estimate_plain_mc(w, k_plain, seed),
                "l1_cv_pooled": estimate_l1_cv(w, k_plain, seed, diag_beta=False),
                "l1_cv_diag": estimate_l1_cv(w, k_plain, seed, diag_beta=True),
                "prod_radial": estimate_prod_radial(w, k_prod, seed),
            }
            for name, pred in preds.items():
                mses[name].append(float(np.mean((pred - tr) ** 2)))
    elapsed = time.perf_counter() - t0
    rm_per_call = elapsed / (len(seeds) * args.batches * len(methods))

    print(f"{'method':>14} {'mean MSE':>12} {'vs plain':>9} {'adj*':>12} {'adj/plain':>10}")
    print("-" * 64)
    plain_mse = float(np.mean(mses["plain_mc"]))
    plain_adj = adj_proxy(plain_mse, f_plain, rm_per_call)
    rows: list[tuple[str, float, float, float]] = []
    for name in methods:
        mu = float(np.mean(mses[name]))
        flops = f_prod if name == "prod_radial" else f_plain
        adj = adj_proxy(mu, flops, rm_per_call)
        base_mse = mu / plain_mse
        base_adj = adj / plain_adj
        rows.append((name, mu, base_mse, base_adj))
        ref = base_mse if name != "prod_radial" else base_adj
        ref_lbl = "vs plain" if name != "prod_radial" else "adj/plain"
        print(
            f"{name:>14} {mu:>12.3e} {base_mse:>9.3f}x {adj:>12.3e} {base_adj:>10.3f}x"
        )
    print("* adj_proxy = MSE × max(0.1, F/B); shared rm_s.\n")

    print("--- Per-seed MSE ratio vs plain_mc (batch mean) ---")
    for s in seeds:
        idx = slice(s * args.batches, (s + 1) * args.batches)
        pm = float(np.mean(mses["plain_mc"][idx]))
        parts = [f"plain={pm:.2e}"]
        for name in methods[1:3]:
            mm = float(np.mean(mses[name][idx]))
            parts.append(f"{name.split('_', 1)[1]}={mm / pm:.3f}x")
        pr = float(np.mean(mses["prod_radial"][idx]))
        parts.append(f"prod_radial={pr / pm:.3f}x")
        print(f"  seed {s:2d}: " + "  ".join(parts))

    best_plain = min((r for r in rows if r[0] != "prod_radial"), key=lambda r: r[1])
    prod_row = next(r for r in rows if r[0] == "prod_radial")

    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    if best_plain[2] < PASS_RATIO:
        print(
            f"  MSE WIN — {best_plain[0]} MSE {best_plain[2]:.3f}x vs plain_mc "
            f"(adj {best_plain[3]:.3f}x at same plain F)."
        )
    elif best_plain[2] <= 1.05:
        print(
            f"  MARGINAL / TIE — best plain arm {best_plain[0]} MSE {best_plain[2]:.3f}x "
            f"(forum post: L1 CV ≈ ×1.0–1.2; matches)."
        )
    else:
        print(
            f"  L1 CV HURTS — best {best_plain[0]} MSE {best_plain[2]:.3f}x vs plain_mc."
        )

    print(
        f"  prod_radial (reference): MSE {prod_row[2]:.3f}x vs plain_mc, "
        f"adj {prod_row[3]:.3f}x vs plain adj."
    )
    if prod_row[3] < PASS_RATIO:
        print("  → Keep prod; exact L1 on plain MC does not close the gap to radial+whiten.")
    print(
        f"\n  Note: forum 'exact L1' paired with RQMC + uses exact row for layer-1 *reporting*; "
        f"this gate isolates L1-as-CV on plain i.i.d. antithetic MC @ k={k_plain}."
    )


if __name__ == "__main__":
    main()
