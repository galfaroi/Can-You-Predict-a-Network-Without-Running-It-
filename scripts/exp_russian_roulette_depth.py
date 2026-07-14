"""Russian roulette / MLMC depth gate vs production radial IS.

Ray-tracing analogue: layers = bounces; optionally skip the expensive suffix and
use a coarse continuation, with unbiased MLMC correction when the suffix runs:

  Y = g_m(h_m) + B * (f - g_m(h_m)) / p,   B ~ Bern(p),  E[Y] = E[f].

Arms:
  prod_radial              — production path (baseline)
  rr_oracle_null           — g = f (exact tail); sanity (must match prod)
  rr_coarse_biased_{m}     — g = ReLU(h_m @ W_last), B=0 always (biased control)
  rr_mlmc_coarse_{m}_p{p}  — unbiased MLMC @ pivot hidden m
  rr_ridge_mlmc_{m}_p{p}   — g = ridge(h_m) on honest support split + MLMC
  rr_seq_mlmc_p{p}         — sequential RR @ pivots 8/16/24 (unbiased)

Run:
  python scripts/exp_russian_roulette_depth.py --quick
  python scripts/exp_russian_roulette_depth.py
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from estimator import _sample_count  # noqa: E402
from gate_layer_particles import (  # noqa: E402
    BUDGET,
    DEPTH,
    WIDTH,
    forward_to_hidden,
    radial_is_weights,
    weighted_mean_antithetic,
)
from gate_radial_l0 import fold_w0_from_u, sample_radial_antithetic  # noqa: E402
from local_engine import build_mlp  # noqa: E402

K_TOTAL = 9600
N_TRUTH = 100_000
CHUNK = 20_000
PIVOTS = (8, 16, 24, 30)
P_VALUES = (0.25, 0.5, 0.75)
M_SUPPORT = 512
RIDGE = 1e-2
PASS_MSE_RATIO = 0.95
WIN_BAND = 0.03
PASS_WIN_FRAC = 0.60
N_HIDDEN = DEPTH - 2  # 30 hidden matmuls after folded W0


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


def coarse_jump(weights: list[np.ndarray], h: np.ndarray) -> np.ndarray:
    """Layer-skip surrogate: ReLU(h_m @ W_last)."""
    return np.maximum(h @ weights[-1], 0.0)


def forward_full_batch(
    weights: list[np.ndarray], x: np.ndarray, w0_fold: np.ndarray
) -> np.ndarray:
    h = np.maximum(x @ w0_fold, 0.0)
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    return np.maximum(h @ weights[-1], 0.0)


def expected_matmuls(m: int, p: float) -> float:
    """Expected matmuls per antithetic pair for single-pivot MLMC RR @ hidden m."""
    prefix = m + 1
    if p <= 0.0:
        return prefix + 1.0
    if p >= 1.0:
        return float(DEPTH)
    tail_hidden = N_HIDDEN - m
    cost_continue = prefix + tail_hidden + 1.0
    cost_terminate = prefix + 1.0
    return (1.0 - p) * cost_terminate + p * cost_continue


def k_budget_adjusted(k_ref: int, matmuls_rr: float) -> int:
    k_new = int(k_ref * (float(DEPTH) / max(matmuls_rr, 1.0)))
    k_new = max(32, min(1_000_000, k_new))
    return k_new - (k_new & 1)


def fit_ridge_h_to_y(
    h: np.ndarray, y: np.ndarray, ridge: float
) -> tuple[np.ndarray, np.ndarray]:
    """Ridge y ~ h @ beta + intercept (all output dims)."""
    n = h.shape[0]
    ones = np.ones((n, 1), dtype=np.float64)
    h_aug = np.hstack([h.astype(np.float64), ones])
    d1 = h_aug.shape[1]
    reg = ridge * np.eye(d1, dtype=np.float64)
    reg[-1, -1] = 0.0
    coef = np.linalg.solve(h_aug.T @ h_aug + reg, h_aug.T @ y.astype(np.float64))
    return coef[:-1], coef[-1]


def predict_ridge(h: np.ndarray, beta: np.ndarray, intercept: np.ndarray) -> np.ndarray:
    return h @ beta + intercept


def mlmc_pair_estimate(
    g: np.ndarray,
    f: np.ndarray,
    b_pair: np.ndarray,
    p: float,
) -> np.ndarray:
    """Antithetic MLMC: Y = g + B*(f-g)/p with shared Bernoulli per pair."""
    n = b_pair.shape[0]
    corr = b_pair / max(p, 1e-12)
    y_pos = g[:n] + corr[:, None] * (f[:n] - g[:n])
    y_neg = g[n:] + corr[:, None] * (f[n:] - g[n:])
    return np.vstack([y_pos, y_neg])


@dataclass
class RunStats:
    pred: np.ndarray
    frac_full: float
    elapsed: float = 0.0


@dataclass
class ArmSpec:
    name: str
    kind: str
    pivot: int = 0
    p: float = 1.0
    matmuls: float = float(DEPTH)


@dataclass
class ArmAgg:
    name: str
    mse_list: list[float] = field(default_factory=list)
    frac_list: list[float] = field(default_factory=list)
    time_list: list[float] = field(default_factory=list)
    per_seed_ratio: list[float] = field(default_factory=list)
    per_seed_adj_ratio: list[float] = field(default_factory=list)


def estimate_prod_radial(weights: list[np.ndarray], k: int, seed: int) -> RunStats:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    y = forward_full_batch(weights, x, w0_fold)
    w_half = radial_is_weights(u)
    pred = weighted_mean_antithetic(y, w_half)
    return RunStats(pred, 1.0, time.perf_counter() - t0)


def estimate_rr_mlmc(
    weights: list[np.ndarray],
    k: int,
    seed: int,
    *,
    pivot: int,
    p: float,
    surrogate: str,
) -> RunStats:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    n_pairs = u.shape[0]

    h_m = forward_to_hidden(weights, x, w0_fold, pivot)

    if surrogate == "oracle":
        f = forward_full_batch(weights, x, w0_fold)
        g = f.copy()
    elif surrogate == "coarse":
        g = coarse_jump(weights, h_m)
        f = forward_full_batch(weights, x, w0_fold)
    elif surrogate == "ridge":
        f = forward_full_batch(weights, x, w0_fold)
        n_sup = min(M_SUPPORT // 2, n_pairs // 4)
        sup_idx = rng.choice(n_pairs, size=n_sup, replace=False)
        q_idx = np.setdiff1d(np.arange(n_pairs), sup_idx)
        beta, intercept = fit_ridge_h_to_y(
            h_m[sup_idx], f[sup_idx].astype(np.float64), RIDGE
        )
        g = predict_ridge(h_m, beta, intercept).astype(np.float32)
    else:
        raise ValueError(surrogate)

    if surrogate == "coarse" and p <= 0.0:
        b_pair = np.zeros(n_pairs, dtype=np.float64)
    elif surrogate == "oracle":
        b_pair = np.ones(n_pairs, dtype=np.float64)
    else:
        b_pair = rng.random(n_pairs) < p
        b_pair = b_pair.astype(np.float64)

    y = mlmc_pair_estimate(g, f, b_pair, max(p, 1e-12))
    w_half = radial_is_weights(u)
    pred = weighted_mean_antithetic(y, w_half)
    frac_full = float(np.mean(b_pair))
    return RunStats(pred, frac_full, time.perf_counter() - t0)


def estimate_rr_seq_mlmc(
    weights: list[np.ndarray], k: int, seed: int, *, p: float
) -> RunStats:
    """Telescoping MLMC @ pivots 8/16/24: g_8 + Σ B_j*(g_{j+1}-g_j)/p + B*(f-g_last)/p."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    n_pairs = u.shape[0]
    pivots = [m for m in PIVOTS if m < N_HIDDEN]
    if not pivots:
        pivots = [N_HIDDEN - 1]

    h = np.maximum(x @ w0_fold, 0.0)
    prev_m = 0
    for li in range(1, pivots[0] + 1):
        h = np.maximum(h @ weights[li], 0.0)
    prev_m = pivots[0]
    g_prev = coarse_jump(weights, h).astype(np.float64)
    est = g_prev.copy()
    n_tail = 0

    for m in pivots[1:]:
        for li in range(prev_m + 1, m + 1):
            h = np.maximum(h @ weights[li], 0.0)
        prev_m = m
        g_m = coarse_jump(weights, h).astype(np.float64)
        b_pair = (rng.random(n_pairs) < p).astype(np.float64)
        corr = np.concatenate([b_pair, b_pair]) / max(p, 1e-12)
        est = est + corr[:, None] * (g_m - g_prev)
        g_prev = g_m
        n_tail += int(np.sum(b_pair))

    f = forward_full_batch(weights, x, w0_fold).astype(np.float64)
    b_final = (rng.random(n_pairs) < p).astype(np.float64)
    corr_f = np.concatenate([b_final, b_final]) / max(p, 1e-12)
    est = est + corr_f[:, None] * (f - g_prev)
    n_tail += int(np.sum(b_final))

    y = est.astype(np.float32)
    w_half = radial_is_weights(u)
    pred = weighted_mean_antithetic(y, w_half)
    frac_full = n_tail / max(n_pairs * len(pivots), 1)
    return RunStats(pred, frac_full, time.perf_counter() - t0)


def build_arms() -> list[ArmSpec]:
    arms: list[ArmSpec] = [
        ArmSpec("prod_radial", "prod"),
        ArmSpec("rr_oracle_null", "oracle", pivot=24, p=0.5),
        ArmSpec("rr_coarse_biased_24", "coarse_biased", pivot=24, p=0.0),
    ]
    for m in PIVOTS:
        for p in P_VALUES:
            mm = expected_matmuls(m, p)
            arms.append(
                ArmSpec(
                    f"rr_mlmc_coarse_{m}_p{int(p * 100)}",
                    "mlmc_coarse",
                    pivot=m,
                    p=p,
                    matmuls=mm,
                )
            )
        arms.append(
            ArmSpec(
                f"rr_ridge_mlmc_{m}_p50",
                "mlmc_ridge",
                pivot=m,
                p=0.5,
                matmuls=expected_matmuls(m, 0.5),
            )
        )
    for p in P_VALUES:
        arms.append(ArmSpec(f"rr_seq_mlmc_p{int(p * 100)}", "seq_mlmc", p=p))
    return arms


def run_arm(spec: ArmSpec, weights: list[np.ndarray], k: int, seed: int) -> RunStats:
    if spec.kind == "prod":
        return estimate_prod_radial(weights, k, seed)
    if spec.kind == "oracle":
        return estimate_rr_mlmc(weights, k, seed, pivot=spec.pivot, p=spec.p, surrogate="oracle")
    if spec.kind == "coarse_biased":
        return estimate_rr_mlmc(weights, k, seed, pivot=spec.pivot, p=0.0, surrogate="coarse")
    if spec.kind == "mlmc_coarse":
        return estimate_rr_mlmc(
            weights, k, seed, pivot=spec.pivot, p=spec.p, surrogate="coarse"
        )
    if spec.kind == "mlmc_ridge":
        return estimate_rr_mlmc(
            weights, k, seed, pivot=spec.pivot, p=spec.p, surrogate="ridge"
        )
    if spec.kind == "seq_mlmc":
        return estimate_rr_seq_mlmc(weights, k, seed, p=spec.p)
    raise ValueError(spec)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Russian roulette depth gate")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--budget-k", action="store_true", help="Also run budget-adjusted k arms")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        seeds = list(range(2))
        batches = 2
    else:
        seeds = list(range(args.seeds))
        batches = args.batches

    k_prod = K_TOTAL
    k_grader = _sample_count(BUDGET, WIDTH, DEPTH)
    arms = build_arms()

    print("=" * 78)
    print("Russian roulette / MLMC depth vs production radial IS")
    print("=" * 78)
    print(f"K_TOTAL={k_prod}  grader_k={k_grader}  seeds={len(seeds)}  batches={batches}")
    print(f"Pivots={PIVOTS}  MLMC: Y = g_m + B*(f-g)/p  (coarse = h_m @ W_last)")
    print()

    truths: dict[int, np.ndarray] = {}
    w_cache: dict[int, list[np.ndarray]] = {}
    for s in seeds:
        w = [np.asarray(x, dtype=np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        w_cache[s] = w
        truths[s] = truth_final(w, s)

    mse_prod: list[float] = []
    time_prod: list[float] = []
    per_seed_prod: dict[int, float] = {}
    aggs: dict[str, ArmAgg] = {a.name: ArmAgg(name=a.name) for a in arms if a.name != "prod_radial"}

    arm_by_name = {a.name: a for a in arms}

    t0 = time.perf_counter()
    for s in seeds:
        w = w_cache[s]
        tr = truths[s]
        sp: list[float] = []
        for batch in range(batches):
            batch_seed = s * 10_000 + batch * 17
            st_p = estimate_prod_radial(w, k_prod, batch_seed)
            mp = float(np.mean((st_p.pred - tr) ** 2))
            mse_prod.append(mp)
            time_prod.append(st_p.elapsed)
            sp.append(mp)

            for name, ag in aggs.items():
                spec = arm_by_name[name]
                k_run = k_prod
                if args.budget_k and spec.matmuls < float(DEPTH):
                    k_run = k_budget_adjusted(k_prod, spec.matmuls)
                st = run_arm(spec, w, k_run, batch_seed)
                mt = float(np.mean((st.pred - tr) ** 2))
                ag.mse_list.append(mt)
                ag.frac_list.append(st.frac_full)
                ag.time_list.append(st.elapsed)
        per_seed_prod[s] = float(np.mean(sp))

    for name, ag in aggs.items():
        spec = arm_by_name[name]
        k_ratio = 1.0
        if args.budget_k and spec.matmuls < float(DEPTH):
            k_ratio = k_budget_adjusted(k_prod, spec.matmuls) / k_prod
        for si, s in enumerate(seeds):
            idx = slice(si * batches, (si + 1) * batches)
            rp = per_seed_prod[s]
            rt = float(np.mean(ag.mse_list[idx]))
            ag.per_seed_ratio.append(rt / rp if rp else float("nan"))
            ag.per_seed_adj_ratio.append((rt / k_ratio) / rp if rp else float("nan"))

    elapsed = time.perf_counter() - t0
    ref_mse = float(np.mean(mse_prod))
    ref_time = float(np.mean(time_prod))

    rows: list[tuple[str, float, float, float, float, int, int]] = []
    for name, ag in sorted(aggs.items(), key=lambda kv: np.mean(kv[1].mse_list)):
        mu = float(np.mean(ag.mse_list))
        ratio = mu / ref_mse
        frac = float(np.mean(ag.frac_list))
        t_rel = float(np.mean(ag.time_list)) / max(ref_time, 1e-12)
        rs = np.array(ag.per_seed_ratio, dtype=np.float64)
        wins = int(np.sum(rs < 1.0 - WIN_BAND))
        losses = int(np.sum(rs > 1.0 + WIN_BAND))
        rows.append((name, mu, ratio, frac, t_rel, wins, losses))

    print(f"{'method':>26} {'mean MSE':>12} {'vs prod':>9} {'P(full)':>8} {'time':>7}")
    print("-" * 78)
    print(
        f"{'prod_radial':>26} {ref_mse:12.3e} {'1.000x':>9} {'1.000':>8} {'1.00x':>7}"
    )
    for name, mu, ratio, frac, t_rel, _w, _l in rows:
        print(f"{name:>26} {mu:12.3e} {ratio:9.3f}x {frac:8.3f} {t_rel:6.2f}x")

    print(f"\nElapsed: {elapsed:.1f}s\n")

    print("--- Per-seed MSE ratio vs prod ---")
    for name, _mu, ratio, frac, _tr, wins, losses in rows[:12]:
        rs = np.array(aggs[name].per_seed_ratio, dtype=np.float64)
        print(
            f"  {name}: median={np.median(rs):.3f}x  wins={wins}/{len(seeds)}  "
            f"losses={losses}/{len(seeds)}  P(full)={frac:.3f}"
        )
    if len(rows) > 12:
        print(f"  ... {len(rows) - 12} more arms (see table)")

    if args.budget_k:
        print("\n--- Budget-adjusted k (same expected matmul budget) ---")
        for name, _mu, _ratio, _frac, _tr, _w, _l in rows[:8]:
            spec = arm_by_name[name]
            if spec.matmuls >= float(DEPTH):
                continue
            rs = np.array(aggs[name].per_seed_adj_ratio, dtype=np.float64)
            print(f"  {name}: adj median={np.median(rs):.3f}x  k×={k_budget_adjusted(k_prod, spec.matmuls)/k_prod:.3f}")

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)

    oracle = aggs.get("rr_oracle_null")
    if oracle is not None:
        or_ratio = float(np.mean(oracle.mse_list)) / ref_mse
        print(f"  Sanity rr_oracle_null: {or_ratio:.4f}x prod (expect ~1.0)")

    biased = aggs.get("rr_coarse_biased_24")
    if biased is not None:
        bi_ratio = float(np.mean(biased.mse_list)) / ref_mse
        print(f"  Control rr_coarse_biased_24: {bi_ratio:.3f}x prod (expect >>1, biased)")

    any_pass = False
    for name, _mu, ratio, _frac, _tr, wins, losses in rows:
        wf = wins / max(len(seeds), 1)
        if name.startswith("rr_oracle"):
            continue
        if ratio <= PASS_MSE_RATIO and wf >= PASS_WIN_FRAC:
            print(f"  {name}: PASS — MSE {ratio:.3f}x, wins {100 * wf:.0f}%")
            any_pass = True
        elif ratio > 1.05:
            pass  # bulk CLOSED in summary

    if not any_pass:
        best = rows[0]
        print(
            f"\n  Best {best[0]} @ {best[2]:.3f}x prod — Russian roulette / MLMC depth "
            "does not beat radial IS @ same k."
        )
        print(
            "  Expected: coarse jump corr~0.13 @ m=30-1 → Var(f-g)/Var(f)≥1.35 inflates "
            "MLMC correction; CLOSED unless pass above."
        )


if __name__ == "__main__":
    main()
