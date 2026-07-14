"""Walk-on-spheres (WoS) MC input proposal vs production radial IS @ k=9600.

Two WoS families for target N(0,I) with unbiased importance weights:
  wos_ray_K   — 1D WoS on [0,R]: r = R(1 - prod U_i), u uniform on S^{d-1}
  wos_ball_K  — d-D WoS in B(0,R): uniform start + (K-1) inscribed-sphere steps

Fold-whiten + antithetic; no pilot / strata (except optional tertile-R arm).

Run:
  python scripts/exp_wos_mc.py --quick
  python scripts/exp_wos_mc.py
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
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from estimator import (  # noqa: E402
    _N_STRATA,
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
RAY_STEPS = [1, 2, 4]
# Full d-D ball WoS kept for diagnostics only (--with-ball); path IS density is biased
# (surface-measure transitions ≠ Lebesgue density on R^d).
BALL_STEPS = [2, 4, 8]
PASS_MSE_RATIO = 0.95
WIN_BAND = 0.03
PASS_WIN_FRAC = 0.60
ESS_COLLAPSE = 0.5
LOG_W_CLIP = 40.0
_WOS_EPS = 1e-7
_CHI2_Q1 = float(chi2.ppf(1.0 / 3.0, WIDTH))
_CHI2_Q2 = float(chi2.ppf(2.0 / 3.0, WIDTH))


def chi_radius_quantile(p: float) -> float:
    return float(math.sqrt(chi2.ppf(p, WIDTH)))


R_MAX = chi_radius_quantile(1.0 - 1e-6)
R_TERT = (
    chi_radius_quantile(1.0 / 3.0),
    chi_radius_quantile(2.0 / 3.0),
    chi_radius_quantile(1.0 - 1e-9),
)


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


def _unit_dirs(rng: fnp.random.Generator, n: int, width: int) -> fnp.ndarray:
    dirs = rng.standard_normal((n, width), dtype=fnp.float32)
    norms = fnp.sqrt(fnp.sum(dirs * dirs, axis=1, keepdims=True) + fnp.float32(1e-12))
    return dirs / norms


def log_p_gaussian_r(r: np.ndarray, width: int) -> np.ndarray:
    d = float(width)
    return (
        (d - 1.0) * np.log(np.maximum(r, _WOS_EPS))
        - 0.5 * r * r
        - 0.5 * d * math.log(2.0)
        - gammaln(0.5 * d)
    )


def log_q_ray(r: np.ndarray, r_max: float, n_steps: int) -> np.ndarray:
    """Density of 1D WoS on [0,R] after n_steps from 0: r/R = 1 - prod W_i, W~U[0,1]."""
    t = np.clip(r / max(r_max, _WOS_EPS), 0.0, 1.0 - 1e-15)
    z = np.clip(1.0 - t, _WOS_EPS, 1.0)
    k = max(n_steps, 1)
    log_fz = (k - 1.0) * np.log(-np.log(z)) - math.lgamma(k) - np.log(z)
    return log_fz - math.log(r_max)


def log_is_weights_ray(
    z_half: fnp.ndarray,
    width: int,
    n_steps: int,
    r_max: float,
) -> np.ndarray:
    z = np.asarray(z_half, dtype=np.float64)
    r = np.sqrt(np.sum(z * z, axis=1))
    log_w = log_p_gaussian_r(r, width) - log_q_ray(r, r_max, n_steps)
    log_w = np.clip(log_w, -LOG_W_CLIP, LOG_W_CLIP)
    log_w -= float(np.max(log_w))
    return np.exp(log_w)


def sample_wos_ray_antithetic(
    rng: fnp.random.Generator,
    k: int,
    width: int,
    n_steps: int,
    r_max: float,
) -> fnp.ndarray:
    n_pairs = k // 2
    u = _unit_dirs(rng, n_pairs, width)
    r = np.zeros(n_pairs, dtype=np.float64)
    r_max_f = float(r_max)
    for _ in range(n_steps):
        step = np.asarray(
            rng.uniform(fnp.float32(0.0), fnp.float32(1.0), size=n_pairs).astype(fnp.float32),
            dtype=np.float64,
        )
        r = r + (r_max_f - r) * step
    z = u * fnp.asarray(r, dtype=fnp.float32)[:, None]
    return fnp.concatenate([z, -z], axis=0)


def log_uniform_ball_r(r: np.ndarray, r_max: float, width: int) -> np.ndarray:
    d = float(width)
    return (d - 1.0) * np.log(np.maximum(r, _WOS_EPS)) + math.log(d) - d * math.log(r_max)


def log_surface_step(x: np.ndarray, x_next: np.ndarray, width: int) -> float:
    diff = x_next - x
    s = float(np.linalg.norm(diff))
    if s <= _WOS_EPS:
        return -math.inf
    d = float(width)
    return gammaln(0.5 * d) - 0.5 * d * math.log(math.pi) - (d - 1.0) * math.log(2.0) - (d - 1.0) * math.log(s)


def log_is_weights_ball(
    z_half: fnp.ndarray,
    width: int,
    log_q_path: np.ndarray,
) -> np.ndarray:
    z = np.asarray(z_half, dtype=np.float64)
    r = np.sqrt(np.sum(z * z, axis=1))
    log_p = log_p_gaussian_r(r, width)
    log_w = log_p - log_q_path
    log_w = np.clip(log_w, -LOG_W_CLIP, LOG_W_CLIP)
    log_w -= float(np.max(log_w))
    return np.exp(log_w)


def sample_wos_ball_antithetic(
    rng: fnp.random.Generator,
    k: int,
    width: int,
    n_steps: int,
    r_max: float,
) -> tuple[fnp.ndarray, np.ndarray]:
    n_pairs = k // 2
    z_pos, log_q = wos_ball_paths_batch(rng, n_pairs, width, n_steps, r_max)
    z_pos_f = fnp.asarray(z_pos, dtype=fnp.float32)
    x = fnp.concatenate([z_pos_f, -z_pos_f], axis=0)
    log_q_full = np.concatenate([log_q, log_q])
    return x, log_q_full


def sample_wos_ray_tert_antithetic(
    rng: fnp.random.Generator,
    k: int,
    width: int,
    n_steps: int,
) -> fnp.ndarray:
    n_pairs = k // 2
    base = n_pairs // _N_STRATA
    rem = n_pairs % _N_STRATA
    blocks: list[fnp.ndarray] = []
    for s in range(_N_STRATA):
        n_s = base + (1 if s < rem else 0)
        if n_s == 0:
            continue
        u = _unit_dirs(rng, n_s, width)
        r = np.zeros(n_s, dtype=np.float64)
        r_cap = float(R_TERT[s])
        for _ in range(n_steps):
            step = np.asarray(
                rng.uniform(fnp.float32(0.0), fnp.float32(1.0), size=n_s).astype(fnp.float32),
                dtype=np.float64,
            )
            r = r + (r_cap - r) * step
        blocks.append(u * fnp.asarray(r, dtype=fnp.float32)[:, None])
    z = fnp.concatenate(blocks, axis=0)
    z = z[rng.permutation(n_pairs)]
    return fnp.concatenate([z, -z], axis=0)


def log_is_weights_ray_tert(z_half: fnp.ndarray, width: int, n_steps: int) -> np.ndarray:
    z = np.asarray(z_half, dtype=np.float64)
    r2 = np.sum(z * z, axis=1)
    r = np.sqrt(r2)
    log_w = np.empty(r.shape[0], dtype=np.float64)
    bounds = (0.0, _CHI2_Q1, _CHI2_Q2, float("inf"))
    for s in range(_N_STRATA):
        mask = (r2 > bounds[s]) & (r2 <= bounds[s + 1])
        if not np.any(mask):
            continue
        r_s = r[mask]
        log_w_s = log_p_gaussian_r(r_s, width) - log_q_ray(r_s, R_TERT[s], n_steps)
        log_w_s -= math.log(_N_STRATA)
        log_w[mask] = log_w_s
    log_w = np.clip(log_w, -LOG_W_CLIP, LOG_W_CLIP)
    log_w -= float(np.max(log_w))
    return np.exp(log_w)


def wos_ball_paths_batch(
    rng: fnp.random.Generator,
    n: int,
    width: int,
    n_steps: int,
    r_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized WoS in B(0,R): uniform start + (n_steps-1) inscribed-sphere hops."""
    d = width
    u0 = np.asarray(_unit_dirs(rng, n, width), dtype=np.float64)
    u_r = np.asarray(
        rng.uniform(fnp.float32(0.0), fnp.float32(1.0), size=n).astype(fnp.float32),
        dtype=np.float64,
    )
    r0 = r_max * np.power(u_r, 1.0 / d)
    x = u0 * r0[:, None]
    log_q = log_uniform_ball_r(r0, r_max, width)
    for _ in range(max(n_steps - 1, 0)):
        norms = np.linalg.norm(x, axis=1)
        s = np.maximum(r_max - norms, 0.0)
        active = s > _WOS_EPS
        if not np.any(active):
            break
        eta = np.asarray(_unit_dirs(rng, n, width), dtype=np.float64)
        x_next = x + s[:, None] * eta
        for i in np.where(active)[0]:
            log_q[i] += log_surface_step(x[i], x_next[i], width)
        x = x_next
    return x, log_q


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
class ArmAgg:
    name: str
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


def estimate_wos_ray(wf: list[fnp.ndarray], seed: int, n_steps: int, r_max: float) -> RunStats:
    t0 = time.perf_counter()
    rng = fnp.random.default_rng(seed)
    x = sample_wos_ray_antithetic(rng, K_TOTAL, WIDTH, n_steps, r_max)
    w_np = log_is_weights_ray(x[: K_TOTAL // 2], WIDTH, n_steps, r_max)
    w_half = fnp.asarray(w_np, dtype=fnp.float32)
    y = forward_final_y(wf, x)
    pred = np.asarray(_weighted_mean_antithetic(y, w_half), dtype=np.float64)
    return RunStats(pred, ess_normalized(w_half, K_TOTAL), time.perf_counter() - t0)


def estimate_wos_ball(wf: list[fnp.ndarray], seed: int, n_steps: int, r_max: float) -> RunStats:
    t0 = time.perf_counter()
    rng = fnp.random.default_rng(seed)
    x, log_q = sample_wos_ball_antithetic(rng, K_TOTAL, WIDTH, n_steps, r_max)
    w_np = log_is_weights_ball(x[: K_TOTAL // 2], WIDTH, log_q[: K_TOTAL // 2])
    w_half = fnp.asarray(w_np, dtype=fnp.float32)
    y = forward_final_y(wf, x)
    pred = np.asarray(_weighted_mean_antithetic(y, w_half), dtype=np.float64)
    return RunStats(pred, ess_normalized(w_half, K_TOTAL), time.perf_counter() - t0)


def estimate_wos_ray_tert(wf: list[fnp.ndarray], seed: int, n_steps: int) -> RunStats:
    t0 = time.perf_counter()
    rng = fnp.random.default_rng(seed)
    x = sample_wos_ray_tert_antithetic(rng, K_TOTAL, WIDTH, n_steps)
    w_np = log_is_weights_ray_tert(x[: K_TOTAL // 2], WIDTH, n_steps)
    w_half = fnp.asarray(w_np, dtype=fnp.float32)
    y = forward_final_y(wf, x)
    pred = np.asarray(_weighted_mean_antithetic(y, w_half), dtype=np.float64)
    return RunStats(pred, ess_normalized(w_half, K_TOTAL), time.perf_counter() - t0)


def self_test_unbiasedness() -> None:
    rng = fnp.random.default_rng(0)
    width = 32
    r_max = chi_radius_quantile(0.999)
    n = 50_000
    print("  ray WoS (correct 1D [0,R] kernel):")
    for n_steps in (1, 2, 4, 8):
        x = sample_wos_ray_antithetic(rng, 2 * n, width, n_steps, r_max)
        w = log_is_weights_ray(x[:n], width, n_steps, r_max)
        z = np.asarray(x[:n], dtype=np.float64)
        r2_mean = float(np.average(np.sum(z * z, axis=1), weights=w))
        target = float(width)
        err = abs(r2_mean - target) / target
        ess = (w.sum() ** 2) / (np.sum(w * w) * n)
        print(f"    K={n_steps}: E_w[||z||²]={r2_mean:.3f} target={target:.0f} rel_err={err:.4f} ESS={ess:.3f}")
    print("  ball WoS path IS (approximate surface density — expect bias):")
    for n_steps in (2, 4, 8):
        x, log_q = sample_wos_ball_antithetic(rng, 2 * n, width, n_steps, r_max)
        w = log_is_weights_ball(x[:n], width, log_q[:n])
        z = np.asarray(x[:n], dtype=np.float64)
        r2_mean = float(np.average(np.sum(z * z, axis=1), weights=w))
        err = abs(r2_mean - float(width)) / float(width)
        print(f"    K={n_steps}: E_w[||z||²]={r2_mean:.1f} rel_err={err:.2f} (biased if >>0)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="2 seeds × 2 batches + self-test")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--with-ball", action="store_true", help="Include biased ball-WoS arms (slow)")
    p.add_argument("--self-test", action="store_true", help="Check ray WoS IS unbiasedness")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        print("WoS ray IS self-test (E_w[||z||²] ≈ d):")
        self_test_unbiasedness()
        return
    if args.quick:
        seeds = list(range(2))
        batches = 2
    else:
        seeds = list(range(args.seeds))
        batches = args.batches

    arms: list[tuple[str, object]] = [("prod_radial", ("prod",))]
    for ks in RAY_STEPS:
        arms.append((f"wos_ray_{ks}", ("ray", ks, R_MAX)))
    if args.with_ball:
        for ks in BALL_STEPS:
            arms.append((f"wos_ball_{ks}", ("ball", ks, R_MAX)))
    arms.append(("wos_ray_tert_4", ("tert", 4)))

    print("=" * 78)
    print("Walk-on-spheres MC vs production radial IS")
    print("=" * 78)
    print(f"K_TOTAL={K_TOTAL}  R_MAX={R_MAX:.3f}  seeds={len(seeds)}  batches={batches}")
    print("Target N(0,I) via IS; fold-whiten + antithetic.")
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
    aggs: dict[str, ArmAgg] = {name: ArmAgg(name=name) for name, _ in arms if name != "prod_radial"}

    def run_arm(kind: object, wf: list[fnp.ndarray], batch_seed: int) -> RunStats:
        if kind == ("prod",):
            return estimate_prod(wf, batch_seed)
        tag = kind[0]
        if tag == "prod":
            return estimate_prod(wf, batch_seed)
        if tag == "ray":
            _, ks, r_max = kind  # type: ignore[misc]
            return estimate_wos_ray(wf, batch_seed, int(ks), float(r_max))
        if tag == "ball":
            _, ks, r_max = kind  # type: ignore[misc]
            return estimate_wos_ball(wf, batch_seed, int(ks), float(r_max))
        if tag == "tert":
            _, ks = kind  # type: ignore[misc]
            return estimate_wos_ray_tert(wf, batch_seed, int(ks))
        raise ValueError(kind)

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
            for name, spec in arms:
                if name == "prod_radial":
                    continue
                st = run_arm(spec, wf, batch_seed)
                mt = float(np.mean((st.pred - tr) ** 2))
                ag = aggs[name]
                ag.mse_list.append(mt)
                ag.ess_list.append(st.ess)
                ag.time_list.append(st.elapsed)
        per_seed_prod[s] = float(np.mean(sp))

    for name in aggs:
        ag = aggs[name]
        for si, s in enumerate(seeds):
            idx = slice(si * batches, (si + 1) * batches)
            rp = per_seed_prod[s]
            rt = float(np.mean(ag.mse_list[idx]))
            ag.per_seed_ratio.append(rt / rp if rp else float("nan"))

    elapsed = time.perf_counter() - t0
    ref_mse = float(np.mean(mse_prod))
    ref_time = float(np.mean(time_prod))
    worst_prod = float(np.max(mse_prod))

    rows: list[tuple[str, float, float, float, float, float, int, int]] = []
    for name, ag in sorted(aggs.items(), key=lambda kv: np.mean(kv[1].mse_list)):
        mu = float(np.mean(ag.mse_list))
        ratio = mu / ref_mse
        ess_m = float(np.mean(ag.ess_list))
        ess_min = float(np.min(ag.ess_list))
        t_rel = float(np.mean(ag.time_list)) / max(ref_time, 1e-12)
        rs = np.array(ag.per_seed_ratio, dtype=np.float64)
        wins = int(np.sum(rs < 1.0 - WIN_BAND))
        losses = int(np.sum(rs > 1.0 + WIN_BAND))
        rows.append((name, mu, ratio, ess_m, ess_min, t_rel, wins, losses))

    print(f"{'method':>16} {'mean MSE':>12} {'worst MSE':>12} {'vs prod':>9} {'ESS':>7} {'ESS_min':>8} {'time':>7}")
    print("-" * 82)
    print(
        f"{'prod_radial':>16} {ref_mse:12.3e} {worst_prod:12.3e} {'1.000x':>9} "
        f"{float(np.mean(ess_prod)):7.3f} {float(np.min(ess_prod)):8.3f} {'1.00x':>7}"
    )
    for name, mu, ratio, ess_m, ess_min, t_rel, _w, _l in rows:
        ag = aggs[name]
        print(
            f"{name:>16} {mu:12.3e} {float(np.max(ag.mse_list)):12.3e} "
            f"{ratio:9.3f}x {ess_m:7.3f} {ess_min:8.3f} {t_rel:6.2f}x"
        )
    print(f"\nElapsed: {elapsed:.1f}s\n")

    print("--- Per-seed vs prod ---")
    for name, _mu, ratio, _em, ess_min, _tr, wins, losses in rows:
        rs = np.array(aggs[name].per_seed_ratio, dtype=np.float64)
        print(
            f"  {name}: median={np.median(rs):.3f}x  wins={wins}/{len(seeds)}  "
            f"losses={losses}/{len(seeds)}  ESS_min={ess_min:.3f}"
        )

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    any_pass = False
    for name, _mu, ratio, _em, ess_min, _tr, wins, losses in rows:
        wf = wins / max(len(seeds), 1)
        if ess_min < ESS_COLLAPSE:
            print(f"  {name}: CLOSED — ESS_min={ess_min:.3f} < {ESS_COLLAPSE}")
        elif ratio <= PASS_MSE_RATIO and wf >= PASS_WIN_FRAC:
            print(f"  {name}: PASS — MSE {ratio:.3f}x, wins {100 * wf:.0f}%")
            any_pass = True
        else:
            print(f"  {name}: CLOSED — MSE {ratio:.3f}x vs prod, wins {wins}/{len(seeds)}")
    if not any_pass and rows:
        best = rows[0]
        print(
            f"\n  Best {best[0]} @ {best[2]:.3f}x prod — WoS proposals + IS do not beat tertile radial."
        )


if __name__ == "__main__":
    main()
