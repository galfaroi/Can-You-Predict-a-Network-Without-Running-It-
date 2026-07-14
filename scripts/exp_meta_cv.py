"""Meta-learning control variates (Sun et al. UAI 2023) vs production radial IS.

Polynomial Stein CV on pre-whiten inputs u ~ N(0,I) with E[phi]=0 features:
  g_j(u) = gamma_j0 + phi(u) @ beta_j,  E[g_j] = gamma_j0 under N(0,I).

Meta phase (offline in-script): fit task-specific ridge coefs on support batches
from many MLP seeds; meta prior = median coef across meta tasks. Gate phase:
honest split — support m pairs fit gamma_t (warm-started from meta); query pairs
apply weighted CV + prod IS weights on antithetic y.

Reference: https://github.com/jz-fun/Meta_Control_Variates (polynomial Stein lite).

Run:
  python scripts/exp_meta_cv.py --quick
  python scripts/exp_meta_cv.py
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import flopscope.numpy as fnp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from estimator import (  # noqa: E402
    _radial_is_weights,
    _sample_radial_antithetic,
    _weighted_mean_antithetic,
    _whiten_fold,
)
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
K_TOTAL = 9600
N_TRUTH = 100_000
CHUNK = 20_000
M_SUPPORT = 512
META_SEED_BASE = 10_000
N_FEAT_COORD = 32
RIDGE = 1e-2
META_INNER_L = 3
PASS_MSE_RATIO = 0.95
WIN_BAND = 0.03
PASS_WIN_FRAC = 0.60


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


def stein_features(u: np.ndarray) -> np.ndarray:
    """Zero-mean under N(0,I): [||u||^2-d, u_i^2-1 for i in 0..N_FEAT_COORD-1]."""
    r2 = np.sum(u * u, axis=1, keepdims=True)
    cols = [r2 - float(WIDTH)]
    for i in range(N_FEAT_COORD):
        cols.append(np.square(u[:, i : i + 1]) - 1.0)
    return np.hstack(cols).astype(np.float64)


def design_matrix(u: np.ndarray) -> np.ndarray:
    return np.hstack([np.ones((u.shape[0], 1), dtype=np.float64), stein_features(u)])


def ridge_fit(
    u: np.ndarray,
    y: np.ndarray,
    anchor: np.ndarray,
    ridge: float,
) -> np.ndarray:
    """Ridge toward fixed anchor: min ||y - Xc||^2 + ridge||c - anchor||^2."""
    x = design_matrix(u)
    n_feat = x.shape[1]
    reg = ridge * np.eye(n_feat, dtype=np.float64)
    xtx = x.T @ x + reg
    coef = np.empty((WIDTH, n_feat), dtype=np.float64)
    xtx_inv = np.linalg.inv(xtx)
    for j in range(WIDTH):
        rhs = x.T @ y[:, j] + ridge * anchor[j]
        coef[j] = xtx_inv @ rhs
    return coef


def inner_adapt(
    u: np.ndarray,
    y: np.ndarray,
    anchor: np.ndarray,
    ridge: float,
    steps: int,
) -> np.ndarray:
    """L repeated ridge solves with anchor fixed at meta (not iterative OLS)."""
    coef = anchor.copy()
    for _ in range(max(steps, 1)):
        coef = ridge_fit(u, y, anchor=anchor, ridge=ridge)
    return coef


def pair_targets(y: np.ndarray) -> np.ndarray:
    n = y.shape[0] // 2
    return 0.5 * (np.asarray(y[:n], dtype=np.float64) + np.asarray(y[n:], dtype=np.float64))


def weighted_mean_rows(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    sw = float(w.sum())
    if sw <= 0:
        return y.mean(0)
    return (w[:, None] * y).sum(0) / sw


def cv_predict(
    u_query: np.ndarray,
    f_query: np.ndarray,
    w_query: np.ndarray,
    coef: np.ndarray,
) -> np.ndarray:
    """Weighted CV: gamma0 + W*(f - g); matches prod IS weights on pair means."""
    z = stein_features(u_query)
    pred = np.empty(WIDTH, dtype=np.float64)
    for j in range(WIDTH):
        g0 = coef[j, 0]
        g = g0 + z @ coef[j, 1:]
        # prod uses sum(w * (y+ + y-)) / (2 sum w); f = (y+ + y-)/2 => same as sum(w*f)/sum(w)
        pred[j] = g0 + weighted_mean_rows((f_query[:, j] - g)[:, None], w_query)[0]
    return pred


def support_rho(u: np.ndarray, f: np.ndarray, coef: np.ndarray) -> float:
    z = stein_features(u)
    g = np.empty_like(f)
    for j in range(WIDTH):
        g[:, j] = coef[j, 0] + z @ coef[j, 1:]
    c = np.corrcoef(f.ravel(), g.ravel())[0, 1]
    return float(c) if np.isfinite(c) else 0.0


def n_coef_feats() -> int:
    return 1 + 1 + N_FEAT_COORD


def meta_train(
    meta_seeds: list[int],
    ridge: float,
    inner_l: int,
    batch_seed_fn: object,
) -> np.ndarray:
    coefs: list[np.ndarray] = []
    for ms in meta_seeds:
        wf = to_fnp_weights(
            [np.asarray(w, dtype=np.float64) for w in build_mlp(WIDTH, DEPTH, ms).weights]
        )
        rng = fnp.random.default_rng(int(batch_seed_fn(ms)))
        x = _sample_radial_antithetic(rng, K_TOTAL, WIDTH)
        y = np.asarray(forward_final_y(wf, x), dtype=np.float64)
        u = np.asarray(x[: K_TOTAL // 2], dtype=np.float64)
        f = pair_targets(y)
        u_s = u[:M_SUPPORT]
        f_s = f[:M_SUPPORT]
        c = inner_adapt(
            u_s,
            f_s,
            anchor=np.zeros((WIDTH, n_coef_feats()), dtype=np.float64),
            ridge=ridge,
            steps=inner_l,
        )
        coefs.append(c)
    stack = np.stack(coefs, axis=0)
    return np.median(stack, axis=0)


def self_test_cv_unbiased() -> None:
    """Sanity: CV with exact linear g should recover E[f] on query."""
    rng = np.random.default_rng(0)
    n_s, n_q = 400, 2000
    u_s = rng.standard_normal((n_s, WIDTH))
    u_q = rng.standard_normal((n_q, WIDTH))
    x_s = design_matrix(u_s)
    x_q = design_matrix(u_q)
    c_true = rng.standard_normal(x_s.shape[1]) * 0.05
    c_true[0] = 0.5
    f_s = x_s @ c_true + rng.standard_normal(n_s) * 0.01
    f_q = x_q @ c_true + rng.standard_normal(n_q) * 0.01
    reg = 1e-4
    c_hat = np.linalg.solve(x_s.T @ x_s + reg * np.eye(x_s.shape[1]), x_s.T @ f_s)
    est = c_hat[0] + float(np.mean(f_q - x_q @ c_hat))
    err = abs(est - c_true[0])
    print(f"  linear CV: E_hat={est:.4f} target={c_true[0]:.4f} abs_err={err:.4e}")


@dataclass
class BatchEstimates:
    prod: np.ndarray
    prod_query: np.ndarray
    meta_cv: np.ndarray
    ridge_cv: np.ndarray
    rho_meta: float
    rho_ridge: float


def run_paired_batch(
    wf: list[fnp.ndarray],
    seed: int,
    coef_meta: np.ndarray,
    ridge: float,
    inner_l: int,
) -> BatchEstimates:
    """Single RNG draw shared across all arms."""
    rng = fnp.random.default_rng(seed)
    x = _sample_radial_antithetic(rng, K_TOTAL, WIDTH)
    y = np.asarray(forward_final_y(wf, x), dtype=np.float64)
    w_full = np.asarray(_radial_is_weights(x[: K_TOTAL // 2]), dtype=np.float64)
    n = K_TOTAL // 2
    u = np.asarray(x[:n], dtype=np.float64)
    f = pair_targets(y)

    w_half_f = fnp.asarray(w_full, dtype=fnp.float32)
    pred_prod = np.asarray(_weighted_mean_antithetic(y, w_half_f), dtype=np.float64)

    w_q = fnp.asarray(w_full[M_SUPPORT:], dtype=fnp.float32)
    y_q = fnp.concatenate([y[M_SUPPORT:n], y[n + M_SUPPORT :]], axis=0)
    pred_pq = np.asarray(_weighted_mean_antithetic(y_q, w_q), dtype=np.float64)

    u_s, f_s = u[:M_SUPPORT], f[:M_SUPPORT]
    u_q, f_q = u[M_SUPPORT:], f[M_SUPPORT:]
    w_q64 = w_full[M_SUPPORT:]

    zero = np.zeros((WIDTH, n_coef_feats()), dtype=np.float64)
    coef_r = inner_adapt(u_s, f_s, anchor=zero, ridge=ridge, steps=inner_l)
    coef_m = inner_adapt(u_s, f_s, anchor=coef_meta, ridge=ridge, steps=inner_l)
    pred_r = cv_predict(u_q, f_q, w_q64, coef_r)
    pred_m = cv_predict(u_q, f_q, w_q64, coef_m)
    rho_m = support_rho(u_s, f_s, coef_m)
    rho_r = support_rho(u_s, f_s, coef_r)

    return BatchEstimates(pred_prod, pred_pq, pred_m, pred_r, rho_m, rho_r)


@dataclass
class ArmAgg:
    name: str
    mse_list: list[float] = field(default_factory=list)
    rho_list: list[float] = field(default_factory=list)
    per_seed_ratio: list[float] = field(default_factory=list)
    per_seed_ratio_q: list[float] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--self-test", action="store_true", help="Linear CV unbiasedness check")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--meta-tasks", type=int, default=32)
    p.add_argument("--support", type=int, default=M_SUPPORT)
    p.add_argument("--ridge", type=float, default=RIDGE)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        print("CV self-test (linear g, scalar):")
        self_test_cv_unbiased()
        return

    global M_SUPPORT  # noqa: PLW0603
    M_SUPPORT = int(args.support)
    if args.quick:
        seeds = list(range(2))
        batches = 2
        meta_tasks = 8
    else:
        seeds = list(range(args.seeds))
        batches = args.batches
        meta_tasks = args.meta_tasks

    print("=" * 78)
    print("Meta-learning control variates vs production radial IS")
    print("=" * 78)
    print(
        f"K_TOTAL={K_TOTAL}  support={M_SUPPORT}  meta_tasks={meta_tasks}  "
        f"ridge={args.ridge}  seeds={len(seeds)}  batches={batches}"
    )
    print()

    meta_seeds = [META_SEED_BASE + i for i in range(meta_tasks)]
    print(f"Meta-training on {meta_tasks} tasks (seeds {meta_seeds[0]}..{meta_seeds[-1]})...")
    t_meta = time.perf_counter()
    coef_meta = meta_train(
        meta_seeds,
        ridge=args.ridge,
        inner_l=META_INNER_L,
        batch_seed_fn=lambda ms: ms * 10_000 + 3,
    )
    print(f"Meta-training done in {time.perf_counter() - t_meta:.1f}s\n")

    truths: dict[int, np.ndarray] = {}
    wf_cache: dict[int, list[fnp.ndarray]] = {}
    for s in seeds:
        w = [np.asarray(x, dtype=np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = truth_final(w, s)
        wf_cache[s] = to_fnp_weights(w)

    arms = ["meta_cv", "ridge_cv", "prod_query"]
    mse_prod: list[float] = []
    mse_prod_q: list[float] = []
    per_seed_prod: dict[int, float] = {}
    per_seed_prod_q: dict[int, float] = {}
    aggs = {a: ArmAgg(name=a) for a in arms}

    t0 = time.perf_counter()
    for s in seeds:
        wf = wf_cache[s]
        tr = truths[s]
        sp: list[float] = []
        spq: list[float] = []
        for batch in range(batches):
            batch_seed = s * 10_000 + batch * 17
            bt = run_paired_batch(wf, batch_seed, coef_meta, args.ridge, META_INNER_L)
            mp = float(np.mean((bt.prod - tr) ** 2))
            mpq = float(np.mean((bt.prod_query - tr) ** 2))
            mse_prod.append(mp)
            mse_prod_q.append(mpq)
            sp.append(mp)
            spq.append(mpq)
            preds = {
                "meta_cv": (bt.meta_cv, bt.rho_meta),
                "ridge_cv": (bt.ridge_cv, bt.rho_ridge),
                "prod_query": (bt.prod_query, 0.0),
            }
            for name, (pred, rho) in preds.items():
                ag = aggs[name]
                ag.mse_list.append(float(np.mean((pred - tr) ** 2)))
                ag.rho_list.append(rho)
        per_seed_prod[s] = float(np.mean(sp))
        per_seed_prod_q[s] = float(np.mean(spq))

    for name in arms:
        ag = aggs[name]
        for si, s in enumerate(seeds):
            idx = slice(si * batches, (si + 1) * batches)
            rp = per_seed_prod[s]
            rpq = per_seed_prod_q[s]
            rt = float(np.mean(ag.mse_list[idx]))
            ag.per_seed_ratio.append(rt / rp if rp else float("nan"))
            ag.per_seed_ratio_q.append(rt / rpq if rpq else float("nan"))

    elapsed = time.perf_counter() - t0
    ref_mse = float(np.mean(mse_prod))
    ref_mse_q = float(np.mean(mse_prod_q))

    rows: list[tuple[str, float, float, float, float, int, int, int, int]] = []
    for name in arms:
        ag = aggs[name]
        mu = float(np.mean(ag.mse_list))
        ratio = mu / ref_mse
        ratio_q = mu / max(ref_mse_q, 1e-30)
        rho_m = float(np.mean(ag.rho_list)) if name != "prod_query" else 0.0
        rs = np.array(ag.per_seed_ratio, dtype=np.float64)
        rsq = np.array(ag.per_seed_ratio_q, dtype=np.float64)
        wins = int(np.sum(rs < 1.0 - WIN_BAND))
        wins_q = int(np.sum(rsq < 1.0 - WIN_BAND))
        losses = int(np.sum(rs > 1.0 + WIN_BAND))
        rows.append((name, mu, ratio, ratio_q, rho_m, wins, wins_q, losses))
    rows.sort(key=lambda r: r[1])

    print(
        f"{'method':>14} {'mean MSE':>12} {'vs prod':>9} {'vs qprod':>9} "
        f"{'rho':>7} {'wins_q':>7}"
    )
    print("-" * 78)
    print(
        f"{'prod_radial':>14} {ref_mse:12.3e} {'1.000x':>9} "
        f"{ref_mse / max(ref_mse_q, 1e-30):9.3f}x {'—':>7} {'—':>7}"
    )
    print(
        f"{'prod_query':>14} {ref_mse_q:12.3e} {ref_mse_q / ref_mse:9.3f}x {'1.000x':>9} "
        f"{'—':>7} {'—':>7}"
    )
    for name, mu, ratio, ratio_q, rho_m, _w, wins_q, _l in rows:
        if name == "prod_query":
            continue
        print(
            f"{name:>14} {mu:12.3e} {ratio:9.3f}x {ratio_q:9.3f}x "
            f"{rho_m:7.3f} {wins_q:7d}/{len(seeds)}"
        )
    print(f"\nQuery pairs per batch: {K_TOTAL // 2 - M_SUPPORT} (prod uses {K_TOTAL // 2})")
    print(f"Elapsed (gate): {elapsed:.1f}s\n")

    print("--- Per-seed vs prod / matched prod ---")
    for name, _mu, ratio, ratio_q, _rm, _w, wins_q, _l in rows:
        if name == "prod_query":
            continue
        rs = np.array(aggs[name].per_seed_ratio, dtype=np.float64)
        rsq = np.array(aggs[name].per_seed_ratio_q, dtype=np.float64)
        print(
            f"  {name}: median={np.median(rs):.3f}x prod  median_q={np.median(rsq):.3f}x  "
            f"wins_q={wins_q}/{len(seeds)}  mean_rho={float(np.mean(aggs[name].rho_list)):.3f}"
        )

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    any_pass = False
    for name, _mu, ratio, ratio_q, rho_m, _w, wins_q, _l in rows:
        if name == "prod_query":
            continue
        wf_q = wins_q / max(len(seeds), 1)
        if ratio_q <= PASS_MSE_RATIO and wf_q >= PASS_WIN_FRAC:
            print(
                f"  {name}: PASS vs matched prod — MSE {ratio_q:.3f}x, "
                f"wins_q {100 * wf_q:.0f}%, rho={rho_m:.3f}"
            )
            any_pass = True
        else:
            print(
                f"  {name}: CLOSED — {ratio:.3f}x full prod, {ratio_q:.3f}x matched prod, "
                f"wins_q {wins_q}/{len(seeds)}, rho={rho_m:.3f}"
            )
    if not any_pass:
        best = next(r for r in rows if r[0] != "prod_query")
        print(
            f"\n  Best {best[0]} @ {best[3]:.3f}x matched prod — Meta-CV does not beat radial IS."
        )


if __name__ == "__main__":
    main()
