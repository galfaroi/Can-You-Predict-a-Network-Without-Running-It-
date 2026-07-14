"""Kotz multivariate Laplace radial proposal vs production @ k=9600.

Scale mixture: z = u / sqrt(y), u~N(0,I), y~Exp(1/b²) → Kotz MVL with Σ=I.
Importance weights toward N(0,I); fold-whiten + antithetic; no strata / pilot.

Sanity gate (same family as Student-t failure mode: heavy radial tails + IS).

Run:
  python scripts/exp_laplace_radial.py
  python scripts/exp_laplace_radial.py --quick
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
B_VALUES = [0.5, 1.0, 2.0]
PASS_MSE_RATIO = 0.95
WIN_BAND = 0.03
PASS_WIN_FRAC = 0.60
ESS_COLLAPSE = 0.5
LOG_W_CLIP = 40.0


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


def sample_laplace_antithetic(
    rng: fnp.random.Generator,
    k: int,
    width: int,
    scale_b: float,
) -> fnp.ndarray:
    """Kotz Laplace: z = u / sqrt(y), y ~ Exp(1/b²)."""
    n_pairs = k // 2
    u = rng.standard_normal((n_pairs, width), dtype=fnp.float32)
    b2 = fnp.float32(scale_b * scale_b)
    y = rng.exponential(scale=b2, size=n_pairs).astype(fnp.float32)
    z = u / fnp.sqrt(fnp.maximum(y, fnp.float32(1e-12)))[:, None]
    return fnp.concatenate([z, -z], axis=0)


def log_p_laplace(r2: np.ndarray, width: int, scale_b: float) -> np.ndarray:
    """Log Kotz MVL density (μ=0, Σ=I, scale b)."""
    d = float(width)
    b2 = scale_b * scale_b
    return (
        math.log(2.0)
        + gammaln((d + 1.0) * 0.5)
        - gammaln(d)
        - 0.5 * (d + 1.0) * math.log(2.0 * math.pi * b2)
        - 0.5 * (d + 1.0) * np.log1p(r2 / b2)
    )


def log_is_weights_laplace(z_half: fnp.ndarray, width: int, scale_b: float) -> np.ndarray:
    z = np.asarray(z_half, dtype=np.float64)
    r2 = np.sum(z * z, axis=1)
    d = float(width)
    log_p_norm = -0.5 * d * math.log(2.0 * math.pi) - 0.5 * r2
    log_w = log_p_norm - log_p_laplace(r2, width, scale_b)
    log_w = np.clip(log_w, -LOG_W_CLIP, LOG_W_CLIP)
    log_w -= float(np.max(log_w))
    return np.exp(log_w)


def ess_normalized(w_half: fnp.ndarray, k: int) -> float:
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
class ScaleAgg:
    scale_b: float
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
    return RunStats(pred, ess_normalized(w_half, K_TOTAL), time.perf_counter() - t0)


def estimate_laplace(wf: list[fnp.ndarray], seed: int, scale_b: float) -> RunStats:
    t0 = time.perf_counter()
    rng = fnp.random.default_rng(seed)
    x = sample_laplace_antithetic(rng, K_TOTAL, WIDTH, scale_b)
    w_np = log_is_weights_laplace(x[: K_TOTAL // 2], WIDTH, scale_b)
    w_half = fnp.asarray(w_np, dtype=fnp.float32)
    y = forward_final_y(wf, x)
    pred = np.asarray(_weighted_mean_antithetic(y, w_half), dtype=np.float64)
    return RunStats(pred, ess_normalized(w_half, K_TOTAL), time.perf_counter() - t0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="2 seeds × 2 batches")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--batches", type=int, default=20)
    p.add_argument(
        "--b",
        type=float,
        nargs="*",
        default=None,
        help="Laplace scale b (default: 0.5 1.0 2.0)",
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
    b_list = list(args.b) if args.b else list(B_VALUES)

    print("=" * 78)
    print("Kotz Laplace radial proposal vs production radial IS")
    print("=" * 78)
    print(f"K_TOTAL={K_TOTAL}  b sweep={b_list}  seeds={len(seeds)}  batches={batches}")
    print("Sample: z = u/sqrt(y), y~Exp(1/b²).  Target: N(0,I) via IS weights.")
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
    per_seed_prod: dict[int, float] = {}
    aggs: dict[float, ScaleAgg] = {b: ScaleAgg(scale_b=b) for b in b_list}

    t0 = time.perf_counter()
    for s in seeds:
        wf = wf_cache[s]
        tr = truths[s]
        sp: list[float] = []
        for batch in range(batches):
            batch_seed = s * 10_000 + batch * 17
            st_p = estimate_prod(wf, batch_seed)
            mp = float(np.mean((st_p.pred - tr) ** 2))
            mse_prod.append(mp)
            ess_prod.append(st_p.ess)
            time_prod.append(st_p.elapsed)
            sp.append(mp)
            for b in b_list:
                st_l = estimate_laplace(wf, batch_seed, b)
                mt = float(np.mean((st_l.pred - tr) ** 2))
                ag = aggs[b]
                ag.mse_list.append(mt)
                ag.ess_list.append(st_l.ess)
                ag.time_list.append(st_l.elapsed)
        per_seed_prod[s] = float(np.mean(sp))

    for b in b_list:
        ag = aggs[b]
        for si, s in enumerate(seeds):
            idx = slice(si * batches, (si + 1) * batches)
            rp = per_seed_prod[s]
            rt = float(np.mean(ag.mse_list[idx]))
            ag.per_seed_ratio.append(rt / rp if rp else float("nan"))

    elapsed = time.perf_counter() - t0
    ref_mse = float(np.mean(mse_prod))
    ref_time = float(np.mean(time_prod))
    worst_prod = float(np.max(mse_prod))

    rows: list[tuple[float, float, float, float, float, int, int, float]] = []
    for b in b_list:
        ag = aggs[b]
        mu = float(np.mean(ag.mse_list))
        ratio = mu / ref_mse
        ess_m = float(np.mean(ag.ess_list))
        ess_min = float(np.min(ag.ess_list))
        t_rel = float(np.mean(ag.time_list)) / max(ref_time, 1e-12)
        rs = np.array(ag.per_seed_ratio, dtype=np.float64)
        wins = int(np.sum(rs < 1.0 - WIN_BAND))
        losses = int(np.sum(rs > 1.0 + WIN_BAND))
        rows.append((mu, ratio, ess_m, ess_min, t_rel, wins, losses, b))
    rows.sort(key=lambda r: r[0])

    print(f"{'method':>14} {'mean MSE':>12} {'worst MSE':>12} {'vs prod':>9} {'ESS':>7} {'ESS_min':>8} {'time':>7}")
    print("-" * 78)
    print(
        f"{'prod_radial':>14} {ref_mse:12.3e} {worst_prod:12.3e} {'1.000x':>9} "
        f"{float(np.mean(ess_prod)):7.3f} {float(np.min(ess_prod)):8.3f} {'1.00x':>7}"
    )
    for mu, ratio, ess_m, ess_min, t_rel, _w, _l, b in rows:
        ag = aggs[b]
        print(
            f"{f'laplace_b={b:g}':>14} {mu:12.3e} {float(np.max(ag.mse_list)):12.3e} "
            f"{ratio:9.3f}x {ess_m:7.3f} {ess_min:8.3f} {t_rel:6.2f}x"
        )
    print(f"\nElapsed: {elapsed:.1f}s\n")

    print("--- Per-seed vs prod ---")
    for _mu, ratio, _em, ess_min, _tr, wins, losses, b in rows:
        rs = np.array(aggs[b].per_seed_ratio, dtype=np.float64)
        print(
            f"  b={b:g}: median={np.median(rs):.3f}x  wins={wins}/{len(seeds)}  "
            f"losses={losses}/{len(seeds)}  ESS_min={ess_min:.3f}"
        )

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    best = rows[0] if rows else None
    any_pass = False
    for _mu, ratio, _em, ess_min, _tr, wins, losses, b in rows:
        wf = wins / max(len(seeds), 1)
        if ess_min < ESS_COLLAPSE:
            print(f"  b={b:g}: CLOSED — ESS_min={ess_min:.3f} < {ESS_COLLAPSE}")
        elif ratio <= PASS_MSE_RATIO and wf >= PASS_WIN_FRAC:
            print(f"  b={b:g}: PASS — MSE {ratio:.3f}x, wins {100*wf:.0f}%")
            any_pass = True
        else:
            print(f"  b={b:g}: CLOSED — MSE {ratio:.3f}x vs prod, wins {wins}/{len(seeds)}")
    if not any_pass and best:
        print(
            f"\n  Best b={best[7]:g} @ {best[1]:.3f}x prod — same failure mode as Student-t. "
            "Document CLOSED in EXPERIMENTS.md."
        )


if __name__ == "__main__":
    main()
