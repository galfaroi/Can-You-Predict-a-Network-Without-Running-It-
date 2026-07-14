"""Student-t input proposal vs production radial IS @ k=9600.

Evaluates multivariate Student-t sampling z = u / sqrt(v/ν) with importance
weights toward N(0,I), fold-whiten + antithetic, vs prod radial IS (no pilot).

Run:
  python scripts/exp_student_t_proposal.py
  python scripts/exp_student_t_proposal.py --quick
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import flopscope.numpy as fnp
import numpy as np
from scipy.special import gammaln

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
NU_VALUES = [3, 4, 5, 6, 10, 30]
PASS_MSE_RATIO = 0.95  # ≥5% mean MSE win
MARGINAL_MSE_RATIO = 0.98  # 2–5%
WIN_BAND = 0.03
PASS_WIN_FRAC = 0.60
ESS_COLLAPSE = 0.5
LOG_W_CLIP = 40.0  # exp(log_w) stability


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


def sample_student_t_antithetic(
    rng: fnp.random.Generator,
    k: int,
    nu: float,
    width: int,
) -> fnp.ndarray:
    """Antithetic batch z = u / sqrt(v/ν), u~N(0,I), v~χ²(ν)."""
    n_pairs = k // 2
    u = rng.standard_normal((n_pairs, width), dtype=fnp.float32)
    v = rng.chisquare(float(nu), size=n_pairs).astype(fnp.float32)
    scale = fnp.sqrt(fnp.maximum(v / fnp.float32(nu), fnp.float32(1e-12)))
    z = u / scale[:, None]
    return fnp.concatenate([z, -z], axis=0)


def log_is_weights_student_t(z_half: fnp.ndarray, nu: float, width: int) -> np.ndarray:
    """log w = log p_normal(z) - log p_t(z; ν) on antithetic half (per pair)."""
    z = np.asarray(z_half, dtype=np.float64)
    r2 = np.sum(z * z, axis=1)
    d = float(width)
    nu_f = float(nu)
    log_p_norm = -0.5 * d * math.log(2.0 * math.pi) - 0.5 * r2
    log_p_t = (
        gammaln((nu_f + d) * 0.5)
        - gammaln(nu_f * 0.5)
        - 0.5 * d * math.log(nu_f * math.pi)
        - 0.5 * (nu_f + d) * np.log1p(r2 / nu_f)
    )
    log_w = log_p_norm - log_p_t
    log_w = np.clip(log_w, -LOG_W_CLIP, LOG_W_CLIP)
    log_w -= float(np.max(log_w))
    return np.exp(log_w)


def ess_normalized(w_half: fnp.ndarray, k: int) -> float:
    """(Σ w)² / (Σ w² · k) — in [0, 1] when weights are equal."""
    w = np.asarray(w_half, dtype=np.float64)
    sw = float(w.sum())
    sw2 = float(np.sum(w * w))
    if sw2 <= 0 or k <= 0:
        return 0.0
    return (sw * sw) / (sw2 * float(k))


@dataclass
class RunStats:
    pred: np.ndarray
    ess: float
    elapsed: float = 0.0


@dataclass
class NuAgg:
    nu: float
    mse_list: list[float] = field(default_factory=list)
    ess_list: list[float] = field(default_factory=list)
    time_list: list[float] = field(default_factory=list)
    per_seed_ratio: list[float] = field(default_factory=list)


def estimate_prod(wf: list[fnp.ndarray], seed: int) -> RunStats:
    t0 = time.perf_counter()
    rng = fnp.random.default_rng(seed)
    x = _sample_radial_antithetic(rng, K_TOTAL, WIDTH)
    y = forward_final_y(wf, x)
    w_half = _radial_is_weights(x[: K_TOTAL // 2])
    pred = np.asarray(_weighted_mean_antithetic(y, w_half), dtype=np.float64)
    elapsed = time.perf_counter() - t0
    return RunStats(pred, ess_normalized(w_half, K_TOTAL), elapsed)


def estimate_student_t(wf: list[fnp.ndarray], seed: int, nu: float) -> RunStats:
    t0 = time.perf_counter()
    rng = fnp.random.default_rng(seed)
    x = sample_student_t_antithetic(rng, K_TOTAL, nu, WIDTH)
    z_half = x[: K_TOTAL // 2]
    w_np = log_is_weights_student_t(z_half, nu, WIDTH)
    w_half = fnp.asarray(w_np, dtype=fnp.float32)
    y = forward_final_y(wf, x)
    pred = np.asarray(_weighted_mean_antithetic(y, w_half), dtype=np.float64)
    elapsed = time.perf_counter() - t0
    return RunStats(pred, ess_normalized(w_half, K_TOTAL), elapsed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="2 seeds × 2 batches")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--batches", type=int, default=20)
    p.add_argument(
        "--nu",
        type=float,
        nargs="*",
        default=None,
        help="override ν list (default: 3 4 5 6 10 30)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        seeds = list(range(2))
        batches = 2
    else:
        seeds = list(range(args.seeds))
        batches = args.batches
    nu_list = list(args.nu) if args.nu else list(NU_VALUES)

    print("=" * 78)
    print("Student-t input proposal vs production radial IS")
    print("=" * 78)
    print(f"K_TOTAL={K_TOTAL}  ν sweep={nu_list}  seeds={len(seeds)}  batches={batches}")
    print(f"n_truth={N_TRUTH}  gate: mean MSE ≤{PASS_MSE_RATIO:.2f}× prod, ESS≥{ESS_COLLAPSE}")
    print()

    truths: dict[int, np.ndarray] = {}
    wf_cache: dict[int, list[fnp.ndarray]] = {}
    for s in seeds:
        w = [np.asarray(x, dtype=np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = truth_final(w, s)
        wf_cache[s] = to_fnp_weights(w)

    mse_prod: list[float] = []
    ess_prod: list[float] = []
    time_prod: list[float] = []
    per_seed_prod_mse: dict[int, float] = {}

    nu_aggs: dict[float, NuAgg] = {nu: NuAgg(nu=nu) for nu in nu_list}

    t0 = time.perf_counter()
    for s in seeds:
        wf = wf_cache[s]
        tr = truths[s]
        sp: list[float] = []
        for b in range(batches):
            batch_seed = s * 10_000 + b * 17
            st_p = estimate_prod(wf, batch_seed)
            mp = float(np.mean((st_p.pred - tr) ** 2))
            mse_prod.append(mp)
            ess_prod.append(st_p.ess)
            time_prod.append(st_p.elapsed)
            sp.append(mp)
            for nu in nu_list:
                st_t = estimate_student_t(wf, batch_seed, nu)
                mt = float(np.mean((st_t.pred - tr) ** 2))
                agg = nu_aggs[nu]
                agg.mse_list.append(mt)
                agg.ess_list.append(st_t.ess)
                agg.time_list.append(st_t.elapsed)
        per_seed_prod_mse[s] = float(np.mean(sp))

    for nu in nu_list:
        agg = nu_aggs[nu]
        per_seed: list[float] = []
        for si, s in enumerate(seeds):
            idx = slice(si * batches, (si + 1) * batches)
            rp = per_seed_prod_mse[s]
            rt = float(np.mean(agg.mse_list[idx]))
            per_seed.append(rt / rp if rp else float("nan"))
        agg.per_seed_ratio = per_seed

    elapsed = time.perf_counter() - t0

    ref_mse = float(np.mean(mse_prod))
    ref_time = float(np.mean(time_prod))
    worst_prod = float(np.max(mse_prod))

    rows: list[tuple[float, float, float, float, float, int, int, int]] = []
    for nu in nu_list:
        agg = nu_aggs[nu]
        mu = float(np.mean(agg.mse_list))
        ratio = mu / ref_mse
        ess_m = float(np.mean(agg.ess_list))
        ess_min = float(np.min(agg.ess_list))
        t_rel = float(np.mean(agg.time_list)) / max(ref_time, 1e-12)
        ratios = np.array(agg.per_seed_ratio, dtype=np.float64)
        wins = int(np.sum(ratios < 1.0 - WIN_BAND))
        losses = int(np.sum(ratios > 1.0 + WIN_BAND))
        rows.append((mu, ratio, ess_m, ess_min, t_rel, wins, losses, nu))

    rows.sort(key=lambda r: r[0])

    print(f"{'method':>14} {'mean MSE':>12} {'worst MSE':>12} {'vs prod':>9} {'ESS':>7} {'ESS_min':>8} {'time':>7}")
    print("-" * 78)
    print(
        f"{'prod_radial':>14} {ref_mse:12.3e} {worst_prod:12.3e} {'1.000x':>9} "
        f"{float(np.mean(ess_prod)):7.3f} {float(np.min(ess_prod)):8.3f} {'1.00x':>7}"
    )
    for mu, ratio, ess_m, ess_min, t_rel, wins, losses, nu in rows:
        print(
            f"{f't_nu={int(nu) if nu==int(nu) else nu}':>14} {mu:12.3e} "
            f"{float(np.max(nu_aggs[nu].mse_list)):12.3e} {ratio:9.3f}x "
            f"{ess_m:7.3f} {ess_min:8.3f} {t_rel:6.2f}x"
        )
    print(f"\nTotal elapsed: {elapsed:.1f}s  (prod mean batch time {ref_time*1000:.1f} ms)\n")

    print("--- Per-seed vs prod (MSE ratio, sorted by ν MSE) ---")
    for _mu, ratio, _em, _emin, _tr, wins, losses, nu in rows:
        rs = np.array(nu_aggs[nu].per_seed_ratio, dtype=np.float64)
        print(
            f"  ν={nu:>5}: median={np.median(rs):.3f}x  wins={wins}/{len(seeds)}  "
            f"losses={losses}/{len(seeds)}  ESS_min={float(np.min(nu_aggs[nu].ess_list)):.3f}"
        )

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    best = rows[0] if rows else None
    any_pass = False
    for mu, ratio, ess_m, ess_min, t_rel, wins, losses, nu in rows:
        win_frac = wins / max(len(seeds), 1)
        if ess_min < ESS_COLLAPSE:
            status = f"CLOSED (ESS_min={ess_min:.3f} < {ESS_COLLAPSE})"
        elif ratio <= PASS_MSE_RATIO and win_frac >= PASS_WIN_FRAC:
            status = f"PASS — promote candidate (MSE {ratio:.3f}x, wins {100*win_frac:.0f}%)"
            any_pass = True
        elif ratio <= MARGINAL_MSE_RATIO:
            status = f"MARGINAL — MSE {ratio:.3f}x ({(1-ratio)*100:.1f}% win), wins {100*win_frac:.0f}%"
        else:
            status = f"CLOSED — MSE {ratio:.3f}x vs prod"
        print(f"  ν={nu:>5}: {status}")

    if not any_pass and best:
        print(
            f"\n  Best ν={best[7]} @ {best[1]:.3f}x prod MSE "
            f"(need ≤{PASS_MSE_RATIO:.2f}× and ≥{100*PASS_WIN_FRAC:.0f}% seed wins)."
        )
        if best[3] < ESS_COLLAPSE:
            print(f"  ESS collapse on best ν (min={best[3]:.3f}) — document CLOSED in EXPERIMENTS.md.")
        else:
            print("  No ν passes gate — document CLOSED in EXPERIMENTS.md.")


if __name__ == "__main__":
    main()
