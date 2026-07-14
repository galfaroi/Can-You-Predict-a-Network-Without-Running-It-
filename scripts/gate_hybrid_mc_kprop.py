#!/usr/bin/env python3
"""Hybrid MC ⊕ kprop gate — Gram-Charlier readout at final pre-ReLU.

Pure kprop @ 256×32 depth fails (~62× worse than prod @ K=3). This gate tests
whether kprop still helps as a **skew provider** while MC supplies μ, σ from the
same prod batch (fold-whiten + radial IS + antithetic):

  E[relu(Z)] ≈ GC( μ_batch, var_batch, skew_source, exkurt_source )

Arms @ fixed prod k:
  prod                 stratified mean(ReLU(z)) — production path
  mc_gc4               GC with batch (μ, σ², skew, exkurt) — 4-moment MC ceiling
  mc_gc3               GC with batch (μ, σ², skew), exkurt=0
  gc_k3_skew           batch μ,σ² + kprop K=3 skew (per-seed, deterministic)
  gc_k3_sk025/050/100  same, shrink kprop skew by λ
  gc_k3_resid050/100   batch skew + λ·(kprop_skew − batch_skew)
  kprop_gc3            kprop μ,σ²,skew only (no MC moments — ablation)
  g1_k3_mean           full-stack kprop mean (G1 baseline, per seed)
  oracle_gc3           GC with high-N truth moments (ceiling)

Run:
  .venv-kprop/bin/python scripts/gate_hybrid_mc_kprop.py --quick
  .venv-kprop/bin/python scripts/gate_hybrid_mc_kprop.py
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent.parent
KPROP_SRC = ROOT / "vendor/mlp_cumulant_propagation/src"
sys.path.insert(0, str(KPROP_SRC))

from mlp_kprop.kprop_harmonic import mlp_kprop, nonlin_kprop  # noqa: E402
from mlp_kprop.mlp import MLP  # noqa: E402
from mlp_kprop.wick import relu_wick_coef  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
N_TRUTH = 60_000
N_ORACLE = 200_000
CHUNK = 4096
PASS_RATIO = 0.97
DTYPE = torch.float32

_BUDGET_FRACTION = 0.155
_WHITEN_FIXED_FLOPS = 50_397_439
_MIN_SAMPLES = 32
_MAX_SAMPLES = 1_000_000
_ARRAY_BYTES_LIMIT = 100 * 1024 * 1024
_WORST_CASE_ITEMSIZE = 8

torch.set_grad_enabled(False)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_N_STRATA = 3
_STRAT_PI = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
_CHI2_Q1 = float(chi2.ppf(1 / 3, WIDTH))
_CHI2_Q2 = float(chi2.ppf(2 / 3, WIDTH))

_erf = np.vectorize(math.erf)
_XI = np.linspace(-14.0, 14.0, 6001)
_DXI = _XI[1] - _XI[0]
_PHI = np.exp(-0.5 * _XI * _XI) / math.sqrt(2.0 * math.pi)
_HE3 = _XI**3 - 3.0 * _XI
_HE4 = _XI**4 - 6.0 * _XI**2 + 3.0


@dataclass(frozen=True)
class PreactMoments:
    mu: np.ndarray
    var: np.ndarray
    skew: np.ndarray
    exkurt: np.ndarray


def build_mlp_weights(width: int, depth: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    scale = (2.0 / width) ** 0.5
    return [
        (rng.standard_normal((width, width)) * scale).astype(np.float64)
        for _ in range(depth)
    ]


def _cov_einsum_flops(k: int, width: int) -> int:
    return (k // 2) * width * width


def _sample_count(budget: int, width: int, depth: int) -> int:
    per_sample = depth * (2 * width * width + width)
    flop_budget = int(_BUDGET_FRACTION * budget)
    k = (flop_budget - _WHITEN_FIXED_FLOPS) // max(per_sample, 1)
    for _ in range(6):
        cov = _cov_einsum_flops(k, width)
        k_new = (flop_budget - _WHITEN_FIXED_FLOPS - cov) // max(per_sample, 1)
        k_new = int(max(_MIN_SAMPLES, min(_MAX_SAMPLES, k_new)))
        k_new -= k_new & 1
        if k_new == k:
            break
        k = k_new
    max_k_by_bytes = _ARRAY_BYTES_LIMIT // max(width * _WORST_CASE_ITEMSIZE, 1)
    k = min(k, max_k_by_bytes)
    k = int(max(_MIN_SAMPLES, min(_MAX_SAMPLES, k)))
    return k - (k & 1)


def _norm_pdf(a: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi)


def _norm_cdf(a: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + _erf(a / math.sqrt(2.0)))


def _relu_gc(mu: np.ndarray, var: np.ndarray, skew: np.ndarray, exkurt: np.ndarray) -> np.ndarray:
    sigma = np.sqrt(np.maximum(var, 1e-30))
    alpha = mu / sigma
    corr = 1.0 + (skew[:, None] / 6.0) * _HE3[None, :] + (exkurt[:, None] / 24.0) * _HE4[None, :]
    f = _PHI[None, :] * corr
    relu = np.maximum(_XI[None, :] + alpha[:, None], 0.0)
    return sigma * (relu * f).sum(axis=1) * _DXI


def _batch_moments(z: np.ndarray) -> PreactMoments:
    mu = z.mean(0)
    d = z - mu
    var = (d * d).mean(0)
    sd = np.sqrt(np.maximum(var, 1e-30))
    ds = d / sd
    skew = (ds**3).mean(0)
    exkurt = (ds**4).mean(0) - 3.0
    return PreactMoments(mu=mu, var=var, skew=skew, exkurt=exkurt)


def fold_w0_from_u(u: np.ndarray, w0: np.ndarray) -> np.ndarray:
    cov = (u.T @ u) / float(u.shape[0])
    w = cov.shape[0]
    L = np.linalg.cholesky(cov + np.eye(w, dtype=np.float64) * 1e-6)
    return np.linalg.solve(L.T, w0)


def sample_radial_antithetic(rng: np.random.Generator, k: int) -> tuple[np.ndarray, np.ndarray]:
    n_pairs = k // 2
    base, rem = divmod(n_pairs, _N_STRATA)
    counts = [base + (1 if s < rem else 0) for s in range(_N_STRATA)]
    blocks: list[np.ndarray] = []
    for s, n_s in enumerate(counts):
        if n_s == 0:
            continue
        u_cdf = rng.uniform(s / _N_STRATA, (s + 1) / _N_STRATA, size=n_s)
        r2 = chi2.ppf(u_cdf, WIDTH)
        dirs = rng.standard_normal((n_s, WIDTH))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
        blocks.append(dirs * np.sqrt(r2)[:, None])
    u = np.vstack(blocks)
    rng.shuffle(u)
    return np.vstack([u, -u]), u


def _chi2_tertile_masks(r2: np.ndarray) -> list[np.ndarray]:
    return [r2 <= _CHI2_Q1, (r2 > _CHI2_Q1) & (r2 <= _CHI2_Q2), r2 > _CHI2_Q2]


def aggregate_stratified(y: np.ndarray, u: np.ndarray) -> np.ndarray:
    n = u.shape[0]
    r2 = np.sum(u * u, axis=1)
    out = np.zeros(WIDTH, dtype=np.float64)
    for pi, mask in zip(_STRAT_PI, _chi2_tertile_masks(r2)):
        if not np.any(mask):
            continue
        idx = np.concatenate([np.where(mask)[0], np.where(mask)[0] + n])
        out += pi * y[idx].mean(0)
    return out


def truth_final(weights: list[np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 9000)
    acc = np.zeros(WIDTH, dtype=np.float64)
    done = 0
    while done < N_TRUTH:
        b = min(CHUNK, N_TRUTH - done)
        x = rng.standard_normal((b, WIDTH))
        h = np.maximum(x @ weights[0], 0.0)
        for wt in weights[1:]:
            h = np.maximum(h @ wt, 0.0)
        acc += h.sum(0)
        done += b
    return acc / N_TRUTH


def forward_preact_batch(
    weights: list[np.ndarray], k: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prod path: return (stratified mean relu(z), z_pre batch, u for stratification)."""
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    h = np.maximum(x @ w0_fold, 0.0)
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    z_pre = h @ weights[-1]
    z_relu = np.maximum(z_pre, 0.0)
    return aggregate_stratified(z_relu, u), z_pre.astype(np.float64), u


def oracle_preact_moments(weights: list[np.ndarray], seed: int) -> PreactMoments:
    rng = np.random.default_rng(seed + 7777)
    acc_z = np.zeros(WIDTH, dtype=np.float64)
    acc_z2 = np.zeros(WIDTH, dtype=np.float64)
    acc_z3 = np.zeros(WIDTH, dtype=np.float64)
    acc_z4 = np.zeros(WIDTH, dtype=np.float64)
    done = 0
    while done < N_ORACLE:
        b = min(CHUNK, N_ORACLE - done)
        x = rng.standard_normal((b, WIDTH))
        h = np.maximum(x @ weights[0], 0.0)
        for w in weights[1:-1]:
            h = np.maximum(h @ w, 0.0)
        z = h @ weights[-1]
        acc_z += z.sum(0)
        acc_z2 += (z * z).sum(0)
        acc_z3 += (z**3).sum(0)
        acc_z4 += (z**4).sum(0)
        done += b
    n = float(N_ORACLE)
    mu = acc_z / n
    m2 = acc_z2 / n - mu * mu
    m3 = acc_z3 / n - 3 * mu * (acc_z2 / n) + 2 * mu**3
    m4 = acc_z4 / n - 4 * mu * (acc_z3 / n) + 6 * mu**2 * (acc_z2 / n) - 3 * mu**4
    var = np.maximum(m2, 1e-30)
    sd = np.sqrt(var)
    skew = m3 / (sd**3 + 1e-30)
    exkurt = m4 / (var**2 + 1e-30) - 3.0
    return PreactMoments(mu=mu, var=var, skew=skew, exkurt=exkurt)


def load_vendor_mlp(weights: list[np.ndarray], num_layers: int) -> MLP:
    mlp = MLP(
        input_dim=WIDTH,
        hidden_dim=WIDTH,
        output_dim=WIDTH,
        num_layers=num_layers,
        nonlin="relu",
        init_kind="manual",
        w_var=1.0,
        b_var=0.0,
    ).to(DEVICE, dtype=DTYPE)
    for i, W_mod in enumerate(mlp.Ws):
        W_mod.weight.data.copy_(torch.from_numpy(weights[i].T).to(DEVICE))
        if W_mod.bias is not None:
            W_mod.bias.zero_()
    return mlp


def _htensor_to_numpy(t) -> np.ndarray:
    if hasattr(t, "to_tensor"):
        t = t.to_tensor()
    return t.detach().cpu().numpy().astype(np.float64)


def _moments_from_kprop_tower(K: dict) -> PreactMoments:
    """Extract per-neuron μ, var, skew without materializing full n^d tensors."""
    k1 = K[1]
    if hasattr(k1, "core") and k1.r == 0:
        mu = k1.core.detach().cpu().numpy().astype(np.float64)
    else:
        mu = _htensor_to_numpy(k1)

    k2 = K[2]
    if hasattr(k2, "get_dslice"):
        var = k2.get_dslice((2,)).detach().cpu().numpy().astype(np.float64)
    else:
        cov = _htensor_to_numpy(k2)
        var = np.diag(cov)
    var = np.maximum(var, 1e-30)

    if 3 in K:
        k3 = K[3]
        if hasattr(k3, "get_dslice"):
            kappa3 = k3.get_dslice((3,)).detach().cpu().numpy().astype(np.float64)
        else:
            t3 = _htensor_to_numpy(k3)
            kappa3 = np.array([t3[i, i, i] for i in range(WIDTH)])
        skew = kappa3 / (var**1.5 + 1e-30)
    else:
        skew = np.zeros(WIDTH, dtype=np.float64)
    return PreactMoments(mu=mu, var=var, skew=skew, exkurt=np.zeros(WIDTH))


def kprop_preact_moments(weights: list[np.ndarray], k_max: int = 3) -> PreactMoments:
    """Analytic cumulants at final pre-ReLU (pre{D-1}) via full-stack kprop."""
    mlp = load_vendor_mlp(weights, DEPTH)
    z = torch.zeros(WIDTH, device=DEVICE, dtype=DTYPE)
    eye = torch.eye(WIDTH, device=DEVICE, dtype=DTYPE)
    K_in = {1: z, 2: eye}
    factor = k_max >= 3
    K = mlp_kprop(
        mlp,
        K_in,
        k_max=k_max,
        up_to_layer=f"pre{DEPTH - 1}",
        use_avg_metric=False,
        factor=factor,
    )
    return _moments_from_kprop_tower(K)


def g1_k3_full_mean(weights: list[np.ndarray]) -> np.ndarray:
    """Full-stack kprop mean E[relu(Z)] (G1 baseline)."""
    mlp = load_vendor_mlp(weights, DEPTH)
    z = torch.zeros(WIDTH, device=DEVICE, dtype=DTYPE)
    eye = torch.eye(WIDTH, device=DEVICE, dtype=DTYPE)
    K_in = {1: z, 2: eye}
    K = mlp_kprop(mlp, K_in, k_max=3, use_avg_metric=False, factor=True)
    K = nonlin_kprop(K, relu_wick_coef, k_max=3, factor=True)
    return _htensor_to_numpy(K[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="1 seed x 2 batches")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--batches", type=int, default=None)
    parser.add_argument("--skip-g1", action="store_true", default=True, help="Skip full-stack kprop baseline (default)")
    parser.add_argument("--with-g1", action="store_true", help="Include g1_k3_mean baseline (slow, ~10s/seed)")
    args = parser.parse_args()

    if args.seeds is not None:
        seeds = args.seeds
    elif args.quick:
        seeds = [0]
    else:
        seeds = list(range(5))
    batches = args.batches if args.batches is not None else (2 if args.quick else 8)
    k = _sample_count(BUDGET, WIDTH, DEPTH)

    arms = [
        "prod",
        "mc_gc4",
        "mc_gc3",
        "gc_k3_skew",
        "gc_k3_sk025",
        "gc_k3_sk050",
        "gc_k3_sk100",
        "gc_k3_resid050",
        "gc_k3_resid100",
        "kprop_gc3",
        "oracle_gc3",
    ]
    if not args.skip_g1 or args.with_g1:
        arms.append("g1_k3_mean")

    mses: dict[str, list[float]] = {n: [] for n in arms}

    print("=" * 72)
    print("Hybrid MC ⊕ kprop — Gram-Charlier @ final pre-ReLU")
    print("=" * 72)
    print(f"device={DEVICE}  k={k}  seeds={len(seeds)}  batches={batches}\n")

    truths: dict[int, tuple[list[np.ndarray], np.ndarray]] = {}
    kprop_m: dict[int, PreactMoments] = {}
    oracle_m: dict[int, PreactMoments] = {}
    g1_cache: dict[int, np.ndarray] = {}

    for s in seeds:
        w = build_mlp_weights(WIDTH, DEPTH, s)
        truths[s] = (w, truth_final(w, s))
        t0 = time.perf_counter()
        kprop_m[s] = kprop_preact_moments(w, k_max=3)
        print(f"seed {s}: kprop preact moments {time.perf_counter() - t0:.1f}s")
        oracle_m[s] = oracle_preact_moments(w, s)
        if not args.skip_g1 or args.with_g1:
            t0 = time.perf_counter()
            g1_cache[s] = g1_k3_full_mean(w)
            print(f"         g1_k3_full {time.perf_counter() - t0:.1f}s")

    for s in seeds:
        w, tr = truths[s]
        km = kprop_m[s]
        om = oracle_m[s]
        for b in range(batches):
            seed = s * 10_000 + b * 17
            prod_mean, z_pre, _u = forward_preact_batch(w, k, seed)
            bm = _batch_moments(z_pre)

            mses["prod"].append(float(np.mean((prod_mean - tr) ** 2)))
            mses["mc_gc4"].append(
                float(np.mean((_relu_gc(bm.mu, bm.var, bm.skew, bm.exkurt) - tr) ** 2))
            )
            mses["mc_gc3"].append(
                float(np.mean((_relu_gc(bm.mu, bm.var, bm.skew, np.zeros(WIDTH)) - tr) ** 2))
            )
            mses["gc_k3_skew"].append(
                float(np.mean((_relu_gc(bm.mu, bm.var, km.skew, np.zeros(WIDTH)) - tr) ** 2))
            )
            for lam, tag in ((0.25, "gc_k3_sk025"), (0.50, "gc_k3_sk050"), (1.00, "gc_k3_sk100")):
                mses[tag].append(
                    float(
                        np.mean(
                            (_relu_gc(bm.mu, bm.var, lam * km.skew, np.zeros(WIDTH)) - tr) ** 2
                        )
                    )
                )
            for lam, tag in ((0.50, "gc_k3_resid050"), (1.00, "gc_k3_resid100")):
                skew = bm.skew + lam * (km.skew - bm.skew)
                mses[tag].append(
                    float(np.mean((_relu_gc(bm.mu, bm.var, skew, np.zeros(WIDTH)) - tr) ** 2))
                )
            mses["kprop_gc3"].append(
                float(np.mean((_relu_gc(km.mu, km.var, km.skew, np.zeros(WIDTH)) - tr) ** 2))
            )
            mses["oracle_gc3"].append(
                float(np.mean((_relu_gc(om.mu, om.var, om.skew, np.zeros(WIDTH)) - tr) ** 2))
            )
            if not args.skip_g1 or args.with_g1:
                mses["g1_k3_mean"].append(float(np.mean((g1_cache[s] - tr) ** 2)))

    prod_mean = float(np.mean(mses["prod"]))
    oracle_mean = float(np.mean(mses["oracle_gc3"]))

    print(f"\n{'method':>18} {'mean MSE':>12} {'vs prod':>10} {'vs oracle':>10}")
    print("-" * 54)
    for name in arms:
        m = float(np.mean(mses[name]))
        print(f"{name:>18} {m:>12.3e} {m / prod_mean:>10.3f}x {m / oracle_mean:>10.3f}x")

    hybrid_arms = [
        n
        for n in arms
        if n.startswith("gc_k3_") or n in ("mc_gc3", "mc_gc4", "kprop_gc3")
    ]
    best_hybrid = min(float(np.mean(mses[n])) for n in hybrid_arms)
    best_name = min(hybrid_arms, key=lambda n: float(np.mean(mses[n])))

    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    print(f"  oracle_gc3 (truth μ,σ,skew): {oracle_mean:.3e}  ({oracle_mean / prod_mean:.3f}x prod)")
    if best_hybrid < PASS_RATIO * prod_mean:
        print(f"  OPEN — best hybrid {best_name}: {best_hybrid:.3e} ({best_hybrid / prod_mean:.3f}x prod)")
        print("  → consider submit estimator with GC readout + kprop skew cache.")
    else:
        print(
            f"  CLOSED — MC⊕kprop GC does not beat prod "
            f"(best {best_name} {best_hybrid / prod_mean:.3f}x prod)."
        )
        if oracle_mean < PASS_RATIO * prod_mean:
            print(
                "  Note: oracle_gc3 beats prod → skew *route* has headroom, "
                "but kprop skew estimate is too weak."
            )
        else:
            print("  Note: even oracle_gc3 loses to prod → 3-moment GC closed at this budget.")


if __name__ == "__main__":
    main()
