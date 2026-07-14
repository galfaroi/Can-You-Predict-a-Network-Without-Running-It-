#!/usr/bin/env python3
"""Streaming telemetry during prod radial-IS — hunt feedback signals.

Runs the production path (full-batch fold-whiten + radial IS), forwards in
chunks, and every ``--chunk`` samples records observables from the **prefix**
seen so far:

  - mu_hat_n          running weighted mean @ L31
  - mu_drift_n        ||mu_hat_n - mu_hat_final||  (deployable mid-run)
  - ess_n             effective sample size of IS weights
  - sigma_lam1_tr     λ_max / tr(Σ_n) on input Gram Σ_n = uᵀu/n
  - sigma_entrank     entropy rank of Σ_n spectrum
  - sigma_cond        condition number λ_max/λ_min of Σ_n
  - y_var_n           mean per-neuron var(y_prefix)
  - y_norm_n          mean ||y_i|| on prefix

After the full run, compares each observable at each checkpoint to **final MSE**
vs MC truth (and to adj proxy). Reports R² = pearson² and Spearman.

If max R² ≲ 0.1 across honest deployable observables → adaptive feedback
likely closed; strong R² > 0.3 → candidate actuator signal.

Run:
  .venv/bin/python scripts/diag_feedback_telemetry.py --quick
  .venv/bin/python scripts/diag_feedback_telemetry.py --seeds 80 --chunk 500
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.stats import chi2, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from estimator import (  # noqa: E402
    _WHITEN_FIXED_FLOPS,
    _cov_einsum_flops,
    _sample_count,
)
from gate_radial_l0 import (  # noqa: E402
    fold_w0_from_u,
    forward_from_x,
    sample_radial_antithetic,
)
from gate_radial_strata import truth_final  # noqa: E402
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
FRAC = 0.155
N_TRUTH = 60_000
STRONG_R2 = 0.30
WEAK_R2 = 0.10


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def flops_for_k(k: int) -> int:
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def flops_for_prefix(n: int) -> int:
    """FLOPs if run stopped after n antithetic samples (same fold-whiten overhead)."""
    n = int(max(2, min(n, 1_000_000)))
    n -= n & 1
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(n, WIDTH) + n * per_sample_flops()


def adj_from_mse(mse: float, flops: int) -> float:
    return mse * max(0.1, flops / BUDGET)


def entropy_rank(eigs: np.ndarray) -> float:
    e = np.maximum(eigs, 0.0)
    s = float(e.sum())
    if s <= 0:
        return float("nan")
    p = e / s
    p = p[p > 1e-30]
    return float(np.exp(-np.sum(p * np.log(p))))


def ess_from_weights(w_half: np.ndarray) -> float:
    w_full = np.concatenate([w_half, w_half])
    s = float(w_full.sum())
    if s <= 0:
        return 0.0
    n = w_full.shape[0]
    return (s * s) / float(np.sum(w_full * w_full)) / n


def sigma_observables(u_half: np.ndarray) -> dict[str, float]:
    n = u_half.shape[0]
    if n < 2:
        return {
            "sigma_lam1_tr": float("nan"),
            "sigma_entrank": float("nan"),
            "sigma_cond": float("nan"),
            "sigma_trace": float("nan"),
        }
    cov = (u_half.T @ u_half) / float(n)
    e = np.linalg.eigvalsh(cov)
    e = np.maximum(e, 1e-12)
    tr = float(np.sum(e))
    return {
        "sigma_lam1_tr": float(e[-1] / tr),
        "sigma_entrank": entropy_rank(e),
        "sigma_cond": float(e[-1] / e[0]),
        "sigma_trace": tr,
    }


def weighted_mean_rows(y: np.ndarray, w_half: np.ndarray) -> np.ndarray:
    w_full = np.concatenate([w_half, w_half])
    denom = float(w_full.sum())
    if denom <= 0:
        return y.mean(0)
    return (y * w_full[:, None]).sum(0) / denom


@dataclass
class Checkpoint:
    n: int
    mu_hat_norm: float
    mu_drift: float
    mse_vs_truth: float
    ess: float
    sigma_lam1_tr: float
    sigma_entrank: float
    sigma_cond: float
    sigma_trace: float
    y_var: float
    y_norm: float


@dataclass
class RunRecord:
    seed: int
    batch_id: int
    final_mse: float
    final_adj: float
    flops_full: int
    checkpoints: list[Checkpoint]


def run_streaming_telemetry(
    weights: list[np.ndarray],
    truth: np.ndarray,
    k: int,
    seed: int,
    chunk: int,
) -> RunRecord:
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    y_all = forward_from_x(weights, x, w0_fold)
    n_half = u.shape[0]
    w_all = np.zeros(n_half, dtype=np.float64)
    r2_u = np.sum(u * u, axis=1)
    q1 = float(chi2.ppf(1 / 3, WIDTH))
    q2 = float(chi2.ppf(2 / 3, WIDTH))
    pi = 1.0 / 3.0
    for mask in (r2_u <= q1, (r2_u > q1) & (r2_u <= q2), r2_u > q2):
        nh = int(np.count_nonzero(mask))
        if nh > 0:
            w_all[mask] = pi * n_half / nh

    mu_final = weighted_mean_rows(y_all, w_all)
    final_mse = float(np.mean((mu_final - truth) ** 2))
    flops_full = flops_for_k(k)
    final_adj = adj_from_mse(final_mse, flops_full)

    checkpoints: list[Checkpoint] = []
    pair_chunk = max(1, chunk // 2)
    for end_pairs in range(pair_chunk, n_half + 1, pair_chunk):
        n = end_pairs * 2
        u_p = u[:end_pairs]
        w_p = w_all[:end_pairs]
        y_p = y_all[:n]
        mu_n = weighted_mean_rows(y_p, w_p)
        sig = sigma_observables(u_p)
        y64 = y_p.astype(np.float64)
        checkpoints.append(
            Checkpoint(
                n=n,
                mu_hat_norm=float(np.linalg.norm(mu_n)),
                mu_drift=float(np.linalg.norm(mu_n - mu_final)),
                mse_vs_truth=float(np.mean((mu_n - truth) ** 2)),
                ess=ess_from_weights(w_p),
                sigma_lam1_tr=sig["sigma_lam1_tr"],
                sigma_entrank=sig["sigma_entrank"],
                sigma_cond=sig["sigma_cond"],
                sigma_trace=sig["sigma_trace"],
                y_var=float(np.mean(np.var(y64, axis=0))),
                y_norm=float(np.mean(np.linalg.norm(y64, axis=1))),
            )
        )
    if not checkpoints or checkpoints[-1].n != k:
        u_p = u
        w_p = w_all
        y_p = y_all
        mu_n = mu_final
        sig = sigma_observables(u_p)
        y64 = y_p.astype(np.float64)
        checkpoints.append(
            Checkpoint(
                n=k,
                mu_hat_norm=float(np.linalg.norm(mu_n)),
                mu_drift=0.0,
                mse_vs_truth=final_mse,
                ess=ess_from_weights(w_p),
                sigma_lam1_tr=sig["sigma_lam1_tr"],
                sigma_entrank=sig["sigma_entrank"],
                sigma_cond=sig["sigma_cond"],
                sigma_trace=sig["sigma_trace"],
                y_var=float(np.mean(np.var(y64, axis=0))),
                y_norm=float(np.mean(np.linalg.norm(y64, axis=1))),
            )
        )
    return RunRecord(
        seed=seed,
        batch_id=0,
        final_mse=final_mse,
        final_adj=final_adj,
        flops_full=flops_full,
        checkpoints=checkpoints,
    )


def corr_stats(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 5 or np.std(x) < 1e-30 or np.std(y) < 1e-30:
        return {"pearson": float("nan"), "spearman": float("nan"), "r2": float("nan"), "n": int(x.size)}
    pr = float(pearsonr(x, y)[0])
    sr = float(spearmanr(x, y)[0])
    return {"pearson": pr, "spearman": sr, "r2": pr * pr, "n": int(x.size)}


def aggregate_correlations(
    records: list[RunRecord],
    *,
    target: str,
) -> dict[str, dict[str, dict[str, float]]]:
    """Per checkpoint n and observable → correlation with run target."""
    if target not in ("mse", "adj", "adj_prefix"):
        raise ValueError(target)
    obs_keys = [
        "mu_hat_norm",
        "mu_drift",
        "mse_vs_truth",
        "ess",
        "sigma_lam1_tr",
        "sigma_entrank",
        "sigma_cond",
        "sigma_trace",
        "y_var",
        "y_norm",
    ]
    deployable = {
        "mu_hat_norm",
        "mu_drift",
        "ess",
        "sigma_lam1_tr",
        "sigma_entrank",
        "sigma_cond",
        "sigma_trace",
        "y_var",
        "y_norm",
    }

    out: dict[str, dict[str, dict[str, float]]] = {}
    ns = sorted({cp.n for r in records for cp in r.checkpoints})
    for n in ns:
        out[str(n)] = {}
        xs_map: dict[str, list[float]] = {k: [] for k in obs_keys}
        ys: list[float] = []
        for r in records:
            cp = next(c for c in r.checkpoints if c.n == n)
            if target == "mse":
                ys.append(r.final_mse)
            elif target == "adj":
                ys.append(r.final_adj)
            else:
                ys.append(adj_from_mse(cp.mse_vs_truth, flops_for_prefix(n)))
            for k in obs_keys:
                xs_map[k].append(getattr(cp, k))
        y_arr = np.array(ys)
        for k in obs_keys:
            stats = corr_stats(np.array(xs_map[k]), y_arr)
            stats["deployable"] = k in deployable
            out[str(n)][k] = stats
    return out


def r2_curve(
    corrs: dict[str, dict[str, dict[str, float]]],
    observable: str,
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for n_str in sorted(corrs, key=lambda s: int(s)):
        stats = corrs[n_str].get(observable, {})
        r2 = stats.get("r2", float("nan"))
        if not np.isfinite(r2):
            continue
        rows.append(
            {
                "n": int(n_str),
                "r2": float(r2),
                "pearson": float(stats.get("pearson", float("nan"))),
                "spearman": float(stats.get("spearman", float("nan"))),
            }
        )
    return rows


def classify_temporal_curve(curve: list[dict[str, float]]) -> dict[str, object]:
    """Case A: R² grows with n (accumulated info). Case B: R² plateaus early."""
    if len(curve) < 3:
        return {"case": "insufficient", "reason": "fewer than 3 checkpoints"}
    r2s = [c["r2"] for c in curve]
    ns = [c["n"] for c in curve]
    r2_first, r2_mid, r2_last = r2s[0], r2s[len(r2s) // 2], r2s[-1]
    r2_max = max(r2s)
    idx_max = r2s.index(r2_max)
    n_at_max = ns[idx_max]
    growth = r2_last - r2_first
    early_frac = r2_first / r2_max if r2_max > 1e-12 else float("nan")
    mid_frac = r2_mid / r2_max if r2_max > 1e-12 else float("nan")

    # Case B: ≥85% of max R² already at first checkpoint, or max at ≤25% of k
    k_ref = ns[-1]
    if early_frac >= 0.85 or (n_at_max <= 0.25 * k_ref and r2_max >= WEAK_R2):
        case = "B"
        reason = (
            f"R² plateaus early: r2@n={ns[0]}={r2_first:.3f} is {early_frac:.0%} of "
            f"max={r2_max:.3f} @ n={n_at_max}"
        )
    elif growth >= 0.12 and r2_last > r2_first + 0.05:
        case = "A"
        reason = (
            f"R² grows with n: {r2_first:.3f} @ n={ns[0]} → {r2_last:.3f} @ n={ns[-1]} "
            f"(Δ={growth:+.3f}) — mostly accumulated information"
        )
    else:
        case = "mixed"
        reason = (
            f"Partial growth: {r2_first:.3f} → {r2_mid:.3f} → {r2_last:.3f}; "
            f"max={r2_max:.3f} @ n={n_at_max}"
        )
    return {
        "case": case,
        "reason": reason,
        "r2_first": r2_first,
        "r2_mid": r2_mid,
        "r2_last": r2_last,
        "r2_max": r2_max,
        "n_first": ns[0],
        "n_mid": ns[len(ns) // 2],
        "n_last": ns[-1],
        "n_at_max": n_at_max,
        "early_frac_of_max": early_frac,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Feedback telemetry vs final MSE")
    parser.add_argument("--seeds", type=int, default=80)
    parser.add_argument("--batches", type=int, default=1, help="RNG replicates per seed")
    parser.add_argument("--chunk", type=int, default=500, help="Checkpoint every N antithetic samples")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "artifacts" / "feedback_telemetry.json",
    )
    args = parser.parse_args()
    if args.quick:
        args.seeds = 20
        args.batches = 2

    k = _sample_count(BUDGET, WIDTH, DEPTH)
    print("=" * 72)
    print("Feedback telemetry — prod path, prefix observables vs final MSE")
    print("=" * 72)
    print(f"k={k}  chunk={args.chunk}  seeds={args.seeds}  batches={args.batches}\n")

    records: list[RunRecord] = []
    t0 = time.perf_counter()
    for s in range(args.seeds):
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truth = truth_final(w, s)
        for b in range(args.batches):
            rec = run_streaming_telemetry(w, truth, k, s * 10_000 + b * 17, args.chunk)
            rec.seed = s
            rec.batch_id = b
            records.append(rec)
        if (s + 1) % 10 == 0:
            print(f"  seed {s + 1}/{args.seeds} done", flush=True)
    elapsed = time.perf_counter() - t0
    print(f"\nCollected {len(records)} runs in {elapsed:.1f}s\n")

    corrs_mse = aggregate_correlations(records, target="mse")
    corrs_adj = aggregate_correlations(records, target="adj")
    corrs_adj_prefix = aggregate_correlations(records, target="adj_prefix")

    curve_cond_mse = r2_curve(corrs_mse, "sigma_cond")
    curve_cond_adj = r2_curve(corrs_adj, "sigma_cond")
    classification = classify_temporal_curve(curve_cond_mse)

    final_mses = np.array([r.final_mse for r in records])
    final_adjs = np.array([r.final_adj for r in records])
    util = flops_for_k(k) / BUDGET

    # Best deployable signals across all checkpoints (MSE target)
    candidates: list[tuple[float, int, str, dict[str, float]]] = []
    for n_str, obs_map in corrs_mse.items():
        n = int(n_str)
        for obs, stats in obs_map.items():
            if not stats.get("deployable") or obs == "mse_vs_truth":
                continue
            r2 = stats.get("r2", float("nan"))
            if np.isfinite(r2):
                candidates.append((r2, n, obs, stats))

    candidates.sort(key=lambda t: -t[0])

    print("--- R² temporal curve: sigma_cond → final MSE ---")
    print(f"{'n':>6} {'R²(mse)':>9} {'ρ':>8} {'R²(adj)':>9} {'ρ_adj':>8}")
    print("-" * 44)
    adj_by_n = {int(n): corrs_adj[n]["sigma_cond"] for n in corrs_adj}
    for row in curve_cond_mse:
        n = int(row["n"])
        adj_s = adj_by_n.get(n, {})
        print(
            f"{n:>6} {row['r2']:>9.3f} {row['pearson']:>+8.3f} "
            f"{adj_s.get('r2', float('nan')):>9.3f} {adj_s.get('pearson', float('nan')):>+8.3f}"
        )

    print(f"\nNote: at fixed k={k}, util={util:.4f} → final_adj = {util:.4f}×MSE (constant scale).")
    print("      R²(cond→adj) equals R²(cond→mse) for full-run targets.")
    print("      adj_prefix = mse(n)×util(n) if stopped at n (different target).\n")

    print("--- R² temporal curve: sigma_cond → adj_prefix (stop-at-n score) ---")
    curve_cond_ap = r2_curve(corrs_adj_prefix, "sigma_cond")
    for row in curve_cond_ap[:8]:
        print(f"  n={row['n']:>5}  R²={row['r2']:.3f}  ρ={row['pearson']:+.3f}")
    if len(curve_cond_ap) > 8:
        print("  ...")
        row = curve_cond_ap[-1]
        print(f"  n={row['n']:>5}  R²={row['r2']:.3f}  ρ={row['pearson']:+.3f}")

    print(f"\nTemporal classification (sigma_cond → final MSE): **Case {classification['case']}**")
    print(f"  {classification['reason']}\n")

    print(f"{'n':>6} {'observable':>18} {'R²':>8} {'ρ':>8} {'ρ_sp':>8}  deployable")
    print("-" * 62)
    for r2, n, obs, stats in candidates[:15]:
        tag = "★" if r2 >= STRONG_R2 else ("~" if r2 >= WEAK_R2 else " ")
        print(
            f"{n:>6} {obs:>18} {stats['r2']:>8.3f} {stats['pearson']:>+8.3f} "
            f"{stats['spearman']:>+8.3f}  {tag}"
        )

    best = candidates[0] if candidates else None
    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    if best is None:
        print("  No valid correlations computed.")
    elif best[0] >= STRONG_R2:
        print(
            f"  STRONG signal: {best[2]} @ n={best[1]}  R²={best[0]:.3f}  "
            f"→ worth a feedback gate using this observable."
        )
    elif best[0] >= WEAK_R2:
        print(
            f"  WEAK signal: best deployable R²={best[0]:.3f} ({best[2]} @ n={best[1]}). "
            f"Temporal case {classification['case']}: "
            + ("early plateau → feedback plausible" if classification["case"] == "B" else
               "late growth → cond reflects accumulated info, not control")
        )
    else:
        print(
            f"  CLOSED — best deployable R²={best[0]:.3f} ({best[2]} @ n={best[1]}). "
            f"No mid-run observable predicts final error; adaptive feedback probably dead."
        )

    oracle_best = max(
        (
            (stats["r2"], int(n_str), obs, stats)
            for n_str, obs_map in corrs_mse.items()
            for obs, stats in obs_map.items()
            if obs == "mse_vs_truth" and np.isfinite(stats.get("r2", float("nan")))
        ),
        key=lambda t: t[0],
        default=None,
    )
    if oracle_best:
        print(
            f"  Oracle ceiling: mse_vs_truth @ n={oracle_best[1]} R²={oracle_best[0]:.3f} "
            f"(uses truth mid-run — not deployable)."
        )

    summary = {
        "meta": {
            "k": k,
            "chunk": args.chunk,
            "n_runs": len(records),
            "seeds": args.seeds,
            "batches": args.batches,
            "elapsed_s": elapsed,
            "util_full": util,
        },
        "final_mse": {
            "mean": float(np.mean(final_mses)),
            "p50": float(np.quantile(final_mses, 0.5)),
            "p90": float(np.quantile(final_mses, 0.9)),
        },
        "final_adj": {
            "mean": float(np.mean(final_adjs)),
            "p50": float(np.quantile(final_adjs, 0.5)),
            "p90": float(np.quantile(final_adjs, 0.9)),
        },
        "correlations_by_n_mse": corrs_mse,
        "correlations_by_n_adj": corrs_adj,
        "correlations_by_n_adj_prefix": corrs_adj_prefix,
        "r2_curve_sigma_cond_mse": curve_cond_mse,
        "r2_curve_sigma_cond_adj": curve_cond_adj,
        "r2_curve_sigma_cond_adj_prefix": curve_cond_ap,
        "sigma_cond_temporal_classification": classification,
        "top_deployable_mse": [
            {"n": n, "observable": obs, **stats} for _, n, obs, stats in candidates[:20]
        ],
        "thresholds": {"strong_r2": STRONG_R2, "weak_r2": WEAK_R2},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
