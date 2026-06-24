"""Gate: L0 radial IS — strata count and i.i.d. mix @ fixed k.

Arms (default hybrid gate):
  radial_is_3           — equal-count χ² tertiles + IS weights (current prod)
  radial_is_3_10iid     — 90% radial_is_3 + 10% i.i.d. antithetic (weights 1 / IS)

Optional (--compare-strata):
  radial_is_5           — quintiles + IS
  iid_prod              — plain i.i.d. baseline

Run: python scripts/gate_radial_strata.py
     python scripts/gate_radial_strata.py --seeds 50 --alpha-iid 0.10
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

from estimator import _sample_count  # noqa: E402
from gate_radial_l0 import fold_w0_from_u, forward_from_x, sample_iid_antithetic  # noqa: E402
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC  # noqa: E402
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
BATCHES = 12
N_TRUTH = 60_000
CHUNK = 4096
PASS_RATIO = 0.97
WIN_BAND = 0.03
MIN_BRANCH_K = 32


def chi2_cutpoints(n_strata: int, width: int = WIDTH) -> np.ndarray:
    return np.array([float(chi2.ppf(i / n_strata, width)) for i in range(1, n_strata)], dtype=np.float64)


def even_k(k: int) -> int:
    k = int(max(0, k))
    return k - (k & 1)


def split_k(k: int, alpha_iid: float) -> tuple[int, int]:
    """Split total even k into (k_iid, k_rad) with both branches even when used."""
    alpha_iid = float(max(0.0, min(1.0, alpha_iid)))
    if alpha_iid <= 0.0:
        return 0, even_k(k)
    if alpha_iid >= 1.0:
        return even_k(k), 0
    k_iid = even_k(int(round(alpha_iid * k)))
    k_iid = min(k_iid, k - MIN_BRANCH_K)
    k_rad = even_k(k - k_iid)
    if k_rad < MIN_BRANCH_K:
        return 0, even_k(k)
    k_iid = k - k_rad
    return even_k(k_iid), k_rad


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def flops_for_k(k: int) -> int:
    from estimator import _WHITEN_FIXED_FLOPS, _cov_einsum_flops  # noqa: E402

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


def sample_radial_antithetic_n(
    rng: np.random.Generator,
    k: int,
    n_strata: int,
    alpha_iid: float = 0.0,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Sample hybrid or pure radial batch.

    When ``alpha_iid == 0``: returns ``(None, None, x_rad, u_rad)`` with ``x_rad`` of
    shape ``(k, w)``. When ``alpha_iid > 0``: splits ``k`` into i.i.d. and radial
    branches; returns ``(x_iid, u_iid, x_rad, u_rad)`` (either branch may be ``None``).
    """
    k_iid, k_rad = split_k(k, alpha_iid)
    x_iid = u_iid = x_rad = u_rad = None

    if k_iid > 0:
        x_iid, u_iid = sample_iid_antithetic(rng, k_iid)

    if k_rad > 0:
        n_pairs = k_rad // 2
        base, rem = divmod(n_pairs, n_strata)
        blocks: list[np.ndarray] = []
        for s in range(n_strata):
            n_s = base + (1 if s < rem else 0)
            if n_s == 0:
                continue
            u_cdf = rng.uniform(s / n_strata, (s + 1) / n_strata, size=n_s)
            r2 = chi2.ppf(u_cdf, WIDTH)
            dirs = rng.standard_normal((n_s, WIDTH))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
            blocks.append(dirs * np.sqrt(r2)[:, None])
        u_rad = np.vstack(blocks)
        rng.shuffle(u_rad)
        x_rad = np.vstack([u_rad, -u_rad])

    return x_iid, u_iid, x_rad, u_rad


def stratum_masks(r2: np.ndarray, cuts: np.ndarray) -> list[np.ndarray]:
    masks: list[np.ndarray] = []
    lo = -np.inf
    for hi in cuts:
        masks.append((r2 > lo) & (r2 <= hi))
        lo = hi
    masks.append(r2 > lo)
    return masks


def radial_is_weights(u: np.ndarray, n_strata: int) -> np.ndarray:
    n = u.shape[0]
    r2 = np.sum(u * u, axis=1)
    cuts = chi2_cutpoints(n_strata)
    pi = 1.0 / n_strata
    w = np.zeros(n, dtype=np.float64)
    for mask in stratum_masks(r2, cuts):
        nh = int(np.count_nonzero(mask))
        if nh > 0:
            w[mask] = pi * n / nh
    return w


def ess(w: np.ndarray) -> float:
    s = float(w.sum())
    if s <= 0:
        return 0.0
    return (s * s) / float(np.sum(w * w))


def weighted_mean_antithetic(y: np.ndarray, w_half: np.ndarray) -> np.ndarray:
    w_full = np.concatenate([w_half, w_half])
    return (y * w_full[:, None]).sum(0) / w_full.sum()


def hybrid_weighted_mean(
    y_iid: np.ndarray | None,
    y_rad: np.ndarray | None,
    w_rad_half: np.ndarray | None,
    k_total: int,
) -> np.ndarray:
    """``mu_hat = (1/k) * (sum y_iid + sum w_rad * y_rad)`` over antithetic rows."""
    acc = np.zeros(WIDTH, dtype=np.float64)
    if y_iid is not None and y_iid.shape[0] > 0:
        acc += y_iid.sum(0)
    if y_rad is not None and y_rad.shape[0] > 0:
        assert w_rad_half is not None
        w_full = np.concatenate([w_rad_half, w_rad_half])
        acc += (y_rad * w_full[:, None]).sum(0)
    return acc / float(k_total)


@dataclass
class RunStats:
    pred: np.ndarray
    ess: float


def estimate_iid_prod(weights: list[np.ndarray], k: int, seed: int) -> RunStats:
    rng = np.random.default_rng(seed)
    x, u = sample_iid_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    y = forward_from_x(weights, x, w0_fold)
    w_half = np.ones(u.shape[0], dtype=np.float64)
    return RunStats(y.mean(0), ess(w_half))


def estimate_radial_is(
    weights: list[np.ndarray],
    k: int,
    seed: int,
    n_strata: int,
    alpha_iid: float = 0.0,
) -> RunStats:
    rng = np.random.default_rng(seed)
    x_iid, u_iid, x_rad, u_rad = sample_radial_antithetic_n(rng, k, n_strata, alpha_iid)

    if alpha_iid <= 0.0:
        assert x_rad is not None and u_rad is not None
        w0_fold = fold_w0_from_u(u_rad, weights[0])
        y = forward_from_x(weights, x_rad, w0_fold)
        w_half = radial_is_weights(u_rad, n_strata)
        return RunStats(weighted_mean_antithetic(y, w_half), ess(w_half))

    y_iid = y_rad = None
    w_half = None
    if x_iid is not None and u_iid is not None:
        w0_iid = fold_w0_from_u(u_iid, weights[0])
        y_iid = forward_from_x(weights, x_iid, w0_iid)
    if x_rad is not None and u_rad is not None:
        w0_rad = fold_w0_from_u(u_rad, weights[0])
        y_rad = forward_from_x(weights, x_rad, w0_rad)
        w_half = radial_is_weights(u_rad, n_strata)

    pred = hybrid_weighted_mean(y_iid, y_rad, w_half, k)

    w_parts: list[np.ndarray] = []
    if y_iid is not None and y_iid.shape[0] > 0:
        w_parts.append(np.ones(y_iid.shape[0], dtype=np.float64))
    if y_rad is not None and y_rad.shape[0] > 0:
        assert w_half is not None
        w_parts.append(np.concatenate([w_half, w_half]))
    w_all = np.concatenate(w_parts) if w_parts else np.ones(1)
    return RunStats(pred, ess(w_all))


def print_per_seed_summary(
    label: str,
    ratios: np.ndarray,
    seeds: list[int],
    ref_name: str,
    cand_name: str,
) -> None:
    wins = int(np.sum(ratios < 1.0 - WIN_BAND))
    losses = int(np.sum(ratios > 1.0 + WIN_BAND))
    ties = len(seeds) - wins - losses
    print(f"--- Per-seed {cand_name} / {ref_name} ({label}) ---")
    print(
        f"  n={len(seeds)}  median={np.median(ratios):.3f}x  "
        f"p25={np.percentile(ratios, 25):.3f}x  p75={np.percentile(ratios, 75):.3f}x  "
        f"min={ratios.min():.3f}x  max={ratios.max():.3f}x"
    )
    print(f"  clear wins (<{1 - WIN_BAND:.2f}x): {wins}  ties: {ties}  clear losses: {losses}")
    best_s = int(seeds[int(np.argmin(ratios))])
    worst_s = int(seeds[int(np.argmax(ratios))])
    print(f"  best seed for {cand_name}: {best_s} ({ratios.min():.3f}x)  worst: {worst_s} ({ratios.max():.3f}x)\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="L0 radial IS strata / i.i.d. mix gate")
    parser.add_argument("--seeds", type=int, default=50, help="build_mlp seeds 0..n-1")
    parser.add_argument("--alpha-iid", type=float, default=0.10, help="i.i.d. fraction for hybrid arm")
    parser.add_argument(
        "--compare-strata",
        action="store_true",
        help="also run radial_is_5 and iid_prod (legacy 3 vs 5 gate)",
    )
    parser.add_argument("--show-seeds", type=int, default=0, help="print first N per-seed lines")
    args = parser.parse_args()
    seeds = list(range(args.seeds))

    k = _sample_count(BUDGET, WIDTH, DEPTH)
    f_k = flops_for_k(k)
    k_iid, k_rad = split_k(k, args.alpha_iid)
    hybrid_label = f"radial_is_3_{int(round(args.alpha_iid * 100))}iid"

    estimators: dict[str, object] = {
        "radial_is_3": lambda w, s: estimate_radial_is(w, k, s, 3, alpha_iid=0.0),
        hybrid_label: lambda w, s: estimate_radial_is(w, k, s, 3, alpha_iid=args.alpha_iid),
    }
    if args.compare_strata:
        estimators["iid_prod"] = lambda w, s: estimate_iid_prod(w, k, s)
        estimators["radial_is_5"] = lambda w, s: estimate_radial_is(w, k, s, 5, alpha_iid=0.0)

    print("=" * 78)
    print("L0 radial IS gate — hybrid i.i.d. mix + optional strata compare")
    print("=" * 78)
    print(
        f"k={k}  F/B={f_k / BUDGET:.4f}  seeds={len(seeds)}  batches={BATCHES}  "
        f"hybrid split: k_iid={k_iid} k_rad={k_rad} (alpha_iid={args.alpha_iid})"
    )
    print(f"χ² cuts n=3: {chi2_cutpoints(3)}")
    if args.compare_strata:
        print(f"χ² cuts n=5: {chi2_cutpoints(5)}")
    print()

    truths: dict[int, tuple[list[np.ndarray], np.ndarray]] = {}
    for s in seeds:
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = (w, truth_final(w, s))

    mses: dict[str, list[float]] = {m: [] for m in estimators}
    ess_vals: dict[str, list[float]] = {m: [] for m in estimators}
    per_seed_hybrid: list[float] = []
    per_seed_is5: list[float] = []

    t0 = time.perf_counter()
    for s in seeds:
        w, tr = truths[s]
        seed_mse_3: list[float] = []
        seed_mse_h: list[float] = []
        seed_mse_5: list[float] = []
        for b in range(BATCHES):
            batch_seed = s * 10_000 + b * 17
            for name, fn in estimators.items():
                st = fn(w, batch_seed)
                mse = float(np.mean((st.pred - tr) ** 2))
                mses[name].append(mse)
                ess_vals[name].append(st.ess)
                if name == "radial_is_3":
                    seed_mse_3.append(mse)
                elif name == hybrid_label:
                    seed_mse_h.append(mse)
                elif name == "radial_is_5":
                    seed_mse_5.append(mse)
        r3 = float(np.mean(seed_mse_3))
        rh = float(np.mean(seed_mse_h))
        per_seed_hybrid.append(rh / r3 if r3 else float("nan"))
        if args.compare_strata and seed_mse_5:
            r5 = float(np.mean(seed_mse_5))
            per_seed_is5.append(r5 / r3 if r3 else float("nan"))
    elapsed = time.perf_counter() - t0
    rm_per_call = elapsed / (len(seeds) * BATCHES * len(estimators))

    ref = "radial_is_3"
    ref_mse = float(np.mean(mses[ref]))
    ref_adj = adj_proxy(ref_mse, f_k, rm_per_call)

    print(f"{'method':>20} {'MSE':>12} {'vs is_3':>9} {'adj*':>12} {'adj/is_3':>9} {'ESS/n':>7}")
    print("-" * 76)
    rows: list[tuple[str, float, float, float]] = []
    for name in estimators:
        mu = float(np.mean(mses[name]))
        adj = adj_proxy(mu, f_k, rm_per_call)
        ess_med = float(np.median(ess_vals[name])) / max(k // 2, 1)
        ratio_mse = mu / ref_mse
        ratio_adj = adj / ref_adj
        rows.append((name, mu, ratio_mse, ratio_adj))
        print(
            f"{name:>20} {mu:12.3e} {ratio_mse:9.3f}x {adj:12.3e} "
            f"{ratio_adj:9.3f}x {ess_med:7.3f}"
        )
    print("* adj_proxy: same F for all arms.\n")

    ratios_h = np.array(per_seed_hybrid, dtype=np.float64)
    print_per_seed_summary("hybrid", ratios_h, seeds, ref, hybrid_label)

    if args.compare_strata and per_seed_is5:
        ratios_5 = np.array(per_seed_is5, dtype=np.float64)
        print_per_seed_summary("strata", ratios_5, seeds, ref, "radial_is_5")

    show = args.show_seeds if args.show_seeds > 0 else min(len(seeds), 10)
    if show > 0:
        print(f"--- Per-seed detail (first {show} of {len(seeds)}) — hybrid ---")
        for i, s in enumerate(seeds[:show]):
            idx = slice(i * BATCHES, (i + 1) * BATCHES)
            r3 = float(np.mean(mses[ref][idx]))
            rh = float(np.mean(mses[hybrid_label][idx]))
            ratio = rh / r3 if r3 else float("nan")
            mark = ""
            if ratio < 1.0 - WIN_BAND:
                mark = f"  ← {hybrid_label} win"
            elif ratio > 1.0 + WIN_BAND:
                mark = f"  ← {hybrid_label} lose"
            print(f"  seed {s:3d}: is_3={r3:.2e}  hybrid/is_3={ratio:.3f}x{mark}")
        if len(seeds) > show:
            print(f"  ... ({len(seeds) - show} more seeds)\n")

    print("=" * 78)
    print("VERDICT (hybrid vs radial_is_3)")
    print("=" * 78)
    h_row = next(r for r in rows if r[0] == hybrid_label)
    if h_row[3] < PASS_RATIO:
        print(
            f"  PASS — {hybrid_label} adj {h_row[3]:.3f}x vs radial_is_3 "
            f"(MSE {h_row[2]:.3f}x). Next: fnp prod + whest paired + grader A/B."
        )
    elif h_row[3] > 1.0 / PASS_RATIO:
        print(
            f"  CLOSED — {hybrid_label} worse adj {h_row[3]:.3f}x vs radial_is_3 "
            f"(MSE {h_row[2]:.3f}x). Keep pure radial_is_3."
        )
    else:
        print(
            f"  MARGINAL — {hybrid_label} adj {h_row[3]:.3f}x vs radial_is_3 "
            f"(MSE {h_row[2]:.3f}x). Grader A/B only if aggregate win ≥3%."
        )

    if args.compare_strata and per_seed_is5:
        r5_row = next(r for r in rows if r[0] == "radial_is_5")
        print("\nVERDICT (radial_is_5 vs radial_is_3)")
        if r5_row[3] < PASS_RATIO:
            print(f"  PASS — radial_is_5 adj {r5_row[3]:.3f}x (MSE {r5_row[2]:.3f}x).")
        elif r5_row[3] > 1.0 / PASS_RATIO:
            print(f"  CLOSED — radial_is_5 adj {r5_row[3]:.3f}x (MSE {r5_row[2]:.3f}x).")
        else:
            print(f"  MARGINAL — radial_is_5 adj {r5_row[3]:.3f}x (MSE {r5_row[2]:.3f}x).")


if __name__ == "__main__":
    main()
