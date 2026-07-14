"""Experiment C — Neyman-optimal L0 radial stratum allocation (adaptive feedback).

STRUCTURAL RISK: this gate only changes *how many* radial samples fall in each χ²
stratum and IS weights. It never computes ReLU(linear_combo(z)) or PC projections
before the nonlinearity — safe vs closed Experiment B.

Arms @ production k (~9942):
  prod_equal          — current prod: equal pair counts per stratum, full k
  oracle_neyman_S     — Neyman counts from TRUE σ_h (large MC ref, no pilot tax)
  honest_neyman_S     — pilot fraction estimates σ_h; main Neyman @ remaining k
  split_equal_S       — pilot discarded + equal main (pilot tax control)

Oracle first: if oracle_neyman does not beat prod by ≥10% mean MSE, honest arm is
not worth grader promotion.

Run:
  python scripts/gate_neyman_experiment_c.py --quick
  python scripts/gate_neyman_experiment_c.py --seeds 20 --batches 20 --strata 3 5
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import flopscope.numpy as fnp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from estimator import (  # noqa: E402
    _WHITEN_FIXED_FLOPS,
    _chi2_ppf,
    _cov_einsum_flops,
    _radial_is_weights,
    _sample_count,
    _sample_radial_antithetic,
    _weighted_mean_antithetic,
    _whiten_fold,
)
from gate_radial_strata import adj_proxy, chi2_cutpoints, stratum_masks, truth_final  # noqa: E402
from local_engine import build_mlp  # noqa: E402

PROD_STRATA = 3
WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
N_TRUTH = 100_000
CHUNK = 20_000
WIN_BAND = 0.03
ORACLE_PASS = 0.90  # oracle must reach ≤90% mean MSE vs prod
HONEST_PASS = 0.97
MIN_PAIRS = 2


def even_k(k: int) -> int:
    k = int(max(32, min(1_000_000, k)))
    return k - (k & 1)


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def flops_for_k(k: int) -> int:
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def to_fnp_weights(weights: list[np.ndarray]) -> list[fnp.ndarray]:
    return [fnp.asarray(w, dtype=fnp.float32) for w in weights]


def forward_final_y(wf: list[fnp.ndarray], x: fnp.ndarray) -> fnp.ndarray:
    h = _whiten_fold(x, wf[0])
    for w in wf[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
    return fnp.maximum(h @ wf[-1], 0.0)


def pair_scalar_y(y: fnp.ndarray) -> np.ndarray:
    """Scalar output per antithetic pair: mean of final ReLU coords."""
    n = y.shape[0] // 2
    return np.asarray(fnp.mean(y[:n] + y[n:], axis=1), dtype=np.float64)


def stratum_sigmas(y: fnp.ndarray, u_half: fnp.ndarray, n_strata: int) -> np.ndarray:
    r2 = np.sum(np.asarray(u_half, dtype=np.float64) ** 2, axis=1)
    scalars = pair_scalar_y(y)
    cuts = chi2_cutpoints(n_strata)
    sigmas = np.zeros(n_strata, dtype=np.float64)
    for h, mask in enumerate(stratum_masks(r2, cuts)):
        vals = scalars[np.asarray(mask, dtype=bool)]
        if vals.size >= 2:
            sigmas[h] = float(np.std(vals, ddof=1))
        elif vals.size == 1:
            sigmas[h] = float(abs(vals[0]))
    return np.maximum(sigmas, 1e-12)


def neyman_pair_counts(sigmas: np.ndarray, n_pairs: int, n_strata: int) -> np.ndarray:
    pi = np.full(n_strata, 1.0 / n_strata, dtype=np.float64)
    w = pi * np.maximum(sigmas, 1e-12)
    w /= w.sum()
    raw = w * n_pairs
    counts = np.floor(raw).astype(int)
    remainder = n_pairs - int(counts.sum())
    frac = raw - counts
    for _ in range(max(0, remainder)):
        j = int(np.argmax(frac))
        counts[j] += 1
        frac[j] = -1.0
    if n_pairs >= n_strata * MIN_PAIRS:
        for _ in range(n_strata * n_pairs):
            if counts.min() >= MIN_PAIRS:
                break
            donor = int(np.argmax(counts))
            if counts[donor] <= MIN_PAIRS:
                break
            recv = int(np.argmin(counts))
            if counts[recv] >= MIN_PAIRS:
                break
            counts[donor] -= 1
            counts[recv] += 1
    assert int(counts.sum()) == n_pairs
    return counts


def sample_radial_stratified(
    rng: fnp.random.Generator,
    pair_counts: np.ndarray,
    n_strata: int,
) -> fnp.ndarray:
    inv = fnp.float32(1.0 / fnp.float32(n_strata))
    blocks: list[fnp.ndarray] = []
    for s, n_s in enumerate(pair_counts):
        n_s = int(n_s)
        if n_s <= 0:
            continue
        lo = fnp.float32(s) * inv
        hi = fnp.float32(s + 1) * inv
        u_cdf = rng.uniform(lo, hi, size=n_s).astype(fnp.float32)
        r2 = _chi2_ppf(u_cdf, WIDTH)
        dirs = rng.standard_normal((n_s, WIDTH), dtype=fnp.float32)
        norms = fnp.sqrt(fnp.sum(dirs * dirs, axis=1, keepdims=True) + fnp.float32(1e-12))
        blocks.append(dirs / norms * fnp.sqrt(r2)[:, None])
    u = fnp.concatenate(blocks, axis=0)
    u = u[rng.permutation(int(u.shape[0]))]
    return fnp.concatenate([u, -u], axis=0)


def radial_is_weights_general(u_half: fnp.ndarray, n_strata: int) -> fnp.ndarray:
    n = u_half.shape[0]
    r2 = np.sum(np.asarray(u_half, dtype=np.float64) ** 2, axis=1)
    cuts = chi2_cutpoints(n_strata)
    pi = 1.0 / n_strata
    w = np.zeros(n, dtype=np.float64)
    for mask in stratum_masks(r2, cuts):
        nh = int(np.count_nonzero(mask))
        if nh > 0:
            w[mask] = pi * n / nh
    return fnp.asarray(w, dtype=fnp.float32)


def reference_sigmas(
    wf: list[fnp.ndarray],
    seed: int,
    n_ref_pairs: int,
    n_strata: int,
) -> np.ndarray:
    """Oracle σ_h from a large balanced radial MC (separate RNG stream)."""
    rng = fnp.random.default_rng(seed + 777_001)
    k_ref = even_k(n_ref_pairs * 2)
    base, rem = divmod(k_ref // 2, n_strata)
    counts = np.array([base + (1 if s < rem else 0) for s in range(n_strata)], dtype=int)
    x = sample_radial_stratified(rng, counts, n_strata)
    y = forward_final_y(wf, x)
    return stratum_sigmas(y, x[: k_ref // 2], n_strata)


@dataclass
class EstResult:
    pred: np.ndarray
    flops: int


def run_prod_equal(wf: list[fnp.ndarray], k: int, seed: int, n_strata: int) -> EstResult:
    rng = fnp.random.default_rng(seed)
    if n_strata == PROD_STRATA:
        x = _sample_radial_antithetic(rng, k, WIDTH)
    else:
        n_pairs = k // 2
        base, rem = divmod(n_pairs, n_strata)
        counts = np.array([base + (1 if s < rem else 0) for s in range(n_strata)], dtype=int)
        x = sample_radial_stratified(rng, counts, n_strata)
    y = forward_final_y(wf, x)
    u_half = x[: k // 2]
    if n_strata == PROD_STRATA:
        w = _radial_is_weights(u_half)
    else:
        w = radial_is_weights_general(u_half, n_strata)
    pred = np.asarray(_weighted_mean_antithetic(y, w), dtype=np.float64)
    return EstResult(pred, flops_for_k(k))


def run_oracle_neyman(
    wf: list[fnp.ndarray],
    k: int,
    batch_seed: int,
    n_strata: int,
    sigmas_ref: np.ndarray,
) -> EstResult:
    rng = fnp.random.default_rng(batch_seed)
    counts = neyman_pair_counts(sigmas_ref, k // 2, n_strata)
    x = sample_radial_stratified(rng, counts, n_strata)
    y = forward_final_y(wf, x)
    u_half = x[: k // 2]
    w = radial_is_weights_general(u_half, n_strata) if n_strata != PROD_STRATA else _radial_is_weights(u_half)
    pred = np.asarray(_weighted_mean_antithetic(y, w), dtype=np.float64)
    return EstResult(pred, flops_for_k(k))


def run_honest_neyman(
    wf: list[fnp.ndarray],
    k_total: int,
    k_pilot: int,
    seed: int,
    n_strata: int,
) -> EstResult:
    rng = fnp.random.default_rng(seed)
    k_main = even_k(k_total - k_pilot)
    x_p = _sample_radial_antithetic(rng, k_pilot, WIDTH)
    y_p = forward_final_y(wf, x_p)
    sigmas = stratum_sigmas(y_p, x_p[: k_pilot // 2], n_strata)
    counts = neyman_pair_counts(sigmas, k_main // 2, n_strata)
    x_m = sample_radial_stratified(rng, counts, n_strata)
    y_m = forward_final_y(wf, x_m)
    u_half = x_m[: k_main // 2]
    w = radial_is_weights_general(u_half, n_strata) if n_strata != PROD_STRATA else _radial_is_weights(u_half)
    pred = np.asarray(_weighted_mean_antithetic(y_m, w), dtype=np.float64)
    flops = flops_for_k(k_pilot) - _cov_einsum_flops(k_pilot, WIDTH) + flops_for_k(k_main)
    return EstResult(pred, flops)


def run_split_equal(
    wf: list[fnp.ndarray],
    k_total: int,
    k_pilot: int,
    seed: int,
    n_strata: int,
) -> EstResult:
    rng = fnp.random.default_rng(seed)
    k_main = even_k(k_total - k_pilot)
    _ = _sample_radial_antithetic(rng, k_pilot, WIDTH)  # pilot tax
    return run_prod_equal(wf, k_main, seed + 1, n_strata)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--strata", type=int, nargs="+", default=[3, 5])
    p.add_argument("--pilot-frac", type=float, default=0.10)
    p.add_argument("--ref-pairs", type=int, default=8000, help="oracle MC pairs per seed")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seeds = list(range(3 if args.quick else args.seeds))
    batches = 3 if args.quick else args.batches
    k_total = _sample_count(BUDGET, WIDTH, DEPTH)
    k_pilot = even_k(int(round(args.pilot_frac * k_total)))
    k_pilot = max(k_pilot, even_k(200))
    if k_pilot >= k_total - 200:
        k_pilot = even_k(k_total // 10)

    print("=" * 88)
    print("Experiment C — Neyman radial allocation (no ReLU/PC projection risk)")
    print("=" * 88)
    print(
        f"k_total={k_total}  k_pilot={k_pilot}  k_main≈{k_total - k_pilot}  "
        f"ref_pairs={args.ref_pairs}  seeds={len(seeds)}  batches={batches}"
    )
    print(f"χ² cuts S=3: {chi2_cutpoints(3)}")
    print(f"χ² cuts S=5: {chi2_cutpoints(5)}\n")

    truths: dict[int, np.ndarray] = {}
    wf_cache: dict[int, list[fnp.ndarray]] = {}
    sigma_ref: dict[tuple[int, int], np.ndarray] = {}
    for s in seeds:
        w = [np.asarray(x, dtype=np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = truth_final(w, s)
        wf = to_fnp_weights(w)
        wf_cache[s] = wf
        for ns in args.strata:
            sigma_ref[(s, ns)] = reference_sigmas(wf, s, args.ref_pairs, ns)

    arm_names = []
    for ns in args.strata:
        arm_names.extend(
            [
                f"prod_equal_{ns}",
                f"oracle_neyman_{ns}",
                f"honest_neyman_{ns}",
                f"split_equal_{ns}",
            ]
        )
    results = {a: [] for a in arm_names}
    flops_acc = {a: [] for a in arm_names}
    per_seed_oracle: dict[int, list[float]] = {ns: [] for ns in args.strata}

    t0 = time.perf_counter()
    for ns in args.strata:
        ref_name = f"prod_equal_{ns}"
        for s in seeds:
            wf = wf_cache[s]
            tr = truths[s]
            sig_ref = sigma_ref[(s, ns)]
            mse_prod: list[float] = []
            mse_oracle: list[float] = []
            for b in range(batches):
                batch_seed = s * 10_000 + b * 17
                st = run_prod_equal(wf, k_total, batch_seed, ns)
                mse = float(np.mean((st.pred - tr) ** 2))
                results[ref_name].append(mse)
                flops_acc[ref_name].append(st.flops)
                mse_prod.append(mse)

                st = run_oracle_neyman(wf, k_total, batch_seed, ns, sig_ref)
                mse = float(np.mean((st.pred - tr) ** 2))
                results[f"oracle_neyman_{ns}"].append(mse)
                flops_acc[f"oracle_neyman_{ns}"].append(st.flops)
                mse_oracle.append(mse)

                for name, runner in (
                    (f"honest_neyman_{ns}", lambda: run_honest_neyman(wf, k_total, k_pilot, batch_seed, ns)),
                    (f"split_equal_{ns}", lambda: run_split_equal(wf, k_total, k_pilot, batch_seed, ns)),
                ):
                    st = runner()
                    mse = float(np.mean((st.pred - tr) ** 2))
                    results[name].append(mse)
                    flops_acc[name].append(st.flops)

            mp, mo = float(np.mean(mse_prod)), float(np.mean(mse_oracle))
            per_seed_oracle[ns].append(mo / mp if mp else float("nan"))

        print(f"--- S={ns} stratum summary ---")
        ref_mse = float(np.mean(results[ref_name]))
        ref_flops = float(np.mean(flops_acc[ref_name]))
        ref_adj = adj_proxy(ref_mse, int(ref_flops), 0.0)
        print(f"{'arm':>22} {'MSE':>12} {'MSE/prod':>9} {'adj':>12} {'adj/prod':>9} {'worst':>12}")
        for suffix in (f"prod_equal_{ns}", f"oracle_neyman_{ns}", f"honest_neyman_{ns}", f"split_equal_{ns}"):
            mu = float(np.mean(results[suffix]))
            wf_mean = float(np.mean(flops_acc[suffix]))
            adj = adj_proxy(mu, int(wf_mean), 0.0)
            worst = float(np.max(results[suffix]))
            print(
                f"{suffix:>22} {mu:12.3e} {mu/ref_mse:9.3f}x {adj:12.3e} "
                f"{adj/ref_adj:9.3f}x {worst:12.3e}"
            )
        sig = sigma_ref[(seeds[0], ns)]
        parts = ", ".join(f"{v:.4f}" for v in sig)
        print(f"  ref σ_h seed0: [{parts}]")
        print()

    elapsed = time.perf_counter() - t0
    print(f"Elapsed {elapsed:.1f}s\n")
    print("=" * 88)
    print("VERDICT (oracle must clear ≤0.90× mean MSE before honest promotion)")
    print("=" * 88)
    for ns in args.strata:
        ref = f"prod_equal_{ns}"
        oracle = f"oracle_neyman_{ns}"
        honest = f"honest_neyman_{ns}"
        r_o = float(np.mean(results[oracle])) / float(np.mean(results[ref]))
        r_h = float(np.mean(results[honest])) / float(np.mean(results[ref]))
        ratios = np.array(per_seed_oracle[ns], dtype=np.float64)
        wins = int(np.sum(ratios < 1.0 - WIN_BAND))
        print(f"S={ns}: oracle {r_o:.3f}x  honest {r_h:.3f}x  oracle wins {wins}/{len(seeds)}")
        if r_o <= ORACLE_PASS:
            print(f"  ORACLE PASS — build honest/grader path for S={ns}")
        else:
            print(f"  ORACLE FAIL — do not promote Neyman S={ns} (incl. honest)")


if __name__ == "__main__":
    main()
