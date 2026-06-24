"""Full Sobol / QMC ablation vs production Gaussian MC.

Mirrors the LHS gate suite:
  A) Variance ladder @ k=1024 (Gaussian vs Sobol samplers)
  B) Pipeline ablation @ k=4096 (15 seeds × 24 batches)
  C) Production k≈9826 subset (seeds 0..4)
  D) Wall-time R_m + budget-adjusted k + adj_proxy
  E) Exclusive VR choice @ k_prod (whitening fixed): anti vs Sobol vs LHS

Pipeline order for QMC paths:
  Sobol → Acklam Φ^{-1} → antithetic [u;-u] → fold-whiten @ W0

Run: python scripts/diag_sobol_ablation.py
"""

from __future__ import annotations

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

from estimator import _BUDGET_FRACTION, _sample_count, _whiten_fold  # noqa: E402
from qmc_helpers import (  # noqa: E402
    _LAMBDA_FLOPS_PER_SEC,
    _acklam_ppf,
    _eigh_flops,
    _lhs_normal_fast,
)
from local_engine import build_mlp  # noqa: E402
from sobol_fnp import sobol_normal_fnp  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
LAM = _LAMBDA_FLOPS_PER_SEC
FRAC = _BUDGET_FRACTION

# Part A — variance ladder
LADDER_SEEDS = [0, 1, 2]
LADDER_K = 1024
LADDER_B = 160

# Part B — pipeline ablation
SEEDS = list(range(15))
K = 4096
B = 24
N_TRUTH = 80_000
CHUNK = 4096

# Part C/E @ production k
K_PROD_SEEDS = SEEDS[:5]
EXCL_B = 20


@dataclass(frozen=True)
class DrawSpec:
    family: str  # gaussian | sobol | lhs
    anti: bool
    whiten: bool


def per_sample_flops(width: int = WIDTH, depth: int = DEPTH) -> int:
    return depth * (2 * width * width + width) + width * width


def fixed_flops(width: int = WIDTH) -> int:
    return _eigh_flops(width) + 2 * (2 * width**3)


def flops_for_k(k: int) -> int:
    return fixed_flops() + k * per_sample_flops()


def prod_k() -> int:
    return _sample_count(BUDGET, WIDTH, DEPTH)


def k_budget_minus_rm(rm_extra_s: float) -> int:
    flop_budget = int(FRAC * BUDGET) - int(LAM * rm_extra_s)
    k = (flop_budget - fixed_flops()) // max(per_sample_flops(), 1)
    max_k = (100 * 1024 * 1024) // (WIDTH * 8)
    k = min(k, max_k)
    k = int(max(32, min(1_000_000, k)))
    return k - (k & 1)


def whiten_standalone(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(0, keepdims=True)
    cov = (x.T @ x) / x.shape[0]
    w, v = np.linalg.eigh(cov)
    inv = (v / np.sqrt(np.maximum(w, 1e-12))) @ v.T
    return x @ inv


def whiten_fold_np(x: np.ndarray, w0: np.ndarray) -> np.ndarray:
    n = x.shape[0] // 2
    u = x[:n]
    cov = (u.T @ u) / float(n)
    w, v = np.linalg.eigh(cov)
    inv = (v / np.sqrt(np.maximum(w, 1e-12))) @ v.T
    return np.maximum(x @ (inv @ w0), 0.0)


def draw_half(spec: DrawSpec, m: int, rng_np: np.random.Generator, rng_fnp: fnp.random.Generator) -> np.ndarray:
    if spec.family == "gaussian":
        return rng_np.standard_normal((m, WIDTH))
    if spec.family == "sobol":
        return np.asarray(sobol_normal_fnp(rng_fnp, m, WIDTH, _acklam_ppf), dtype=np.float64)
    if spec.family == "lhs":
        return np.asarray(_lhs_normal_fast(rng_fnp, m, WIDTH), dtype=np.float64)
    raise ValueError(spec.family)


def sample_batch(spec: DrawSpec, k: int, rng_np: np.random.Generator, rng_fnp: fnp.random.Generator) -> np.ndarray:
    if spec.anti:
        u = draw_half(spec, k // 2, rng_np, rng_fnp)
        x = np.vstack([u, -u])
    else:
        x = draw_half(spec, k, rng_np, rng_fnp)
    if spec.whiten and not spec.anti:
        return whiten_standalone(x)
    return x


def forward_plain(x: np.ndarray, weights: list[np.ndarray]) -> np.ndarray:
    h = np.maximum(x @ weights[0], 0.0)
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    return np.maximum(h @ weights[-1], 0.0)


def forward_fold(x: np.ndarray, weights: list[np.ndarray]) -> np.ndarray:
    h = whiten_fold_np(x, weights[0])
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    return np.maximum(h @ weights[-1], 0.0)


def estimate(spec: DrawSpec, weights: list[np.ndarray], x: np.ndarray) -> np.ndarray:
    if spec.whiten and spec.anti:
        return forward_fold(x, weights).mean(0)
    return forward_plain(x, weights).mean(0)


def truth_mean(weights: list[np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 9000)
    acc = np.zeros(WIDTH, dtype=np.float64)
    done = 0
    while done < N_TRUTH:
        b = min(CHUNK, N_TRUTH - done)
        x = rng.standard_normal((b, WIDTH))
        acc += forward_plain(x, weights).sum(0)
        done += b
    return acc / N_TRUTH


def run_mse(spec: DrawSpec, weights, truth, seed: int, k: int, batches: int) -> float:
    mses = []
    tag = hash((spec.family, spec.anti, spec.whiten)) % 997
    for b in range(batches):
        rng_np = np.random.default_rng(seed * 10_000 + b * 17 + tag)
        rng_fnp = fnp.random.default_rng(seed * 10_000 + b * 17 + tag + 1)
        x = sample_batch(spec, k, rng_np, rng_fnp)
        est = estimate(spec, weights, x)
        mses.append(float(np.mean((est - truth) ** 2)))
    return float(np.mean(mses))


def adj_proxy(mse: float, k: int, rm_pred: float) -> float:
    return mse * max(0.1, (flops_for_k(k) + LAM * rm_pred) / BUDGET)


def spec_name(spec: DrawSpec) -> str:
    parts = [spec.family]
    if spec.anti:
        parts.append("anti")
    if spec.whiten:
        parts.append("whiten")
    return "+".join(parts)


# --- config tables ---
LADDER_SPECS = [
    DrawSpec("gaussian", False, False),
    DrawSpec("gaussian", True, False),
    DrawSpec("gaussian", False, True),
    DrawSpec("gaussian", True, True),
    DrawSpec("sobol", False, False),
    DrawSpec("sobol", True, False),
    DrawSpec("sobol", False, True),
    DrawSpec("sobol", True, True),
]

PIPELINE_SPECS = [
    ("gaussian_iid", DrawSpec("gaussian", False, False)),
    ("gaussian_anti", DrawSpec("gaussian", True, False)),
    ("gaussian_whiten", DrawSpec("gaussian", False, True)),
    ("prod", DrawSpec("gaussian", True, True)),
    ("sobol_iid", DrawSpec("sobol", False, False)),
    ("sobol_anti", DrawSpec("sobol", True, False)),
    ("sobol_whiten", DrawSpec("sobol", False, True)),
    ("sobol_prod", DrawSpec("sobol", True, True)),
    ("lhs_prod", DrawSpec("lhs", True, True)),
]

EXCLUSIVE_SPECS = [
    ("prod", DrawSpec("gaussian", True, True)),
    ("sobol_prod", DrawSpec("sobol", True, True)),
    ("lhs_prod", DrawSpec("lhs", True, True)),
    ("gauss_whiten_noanti", DrawSpec("gaussian", False, True)),
    ("gauss_anti_nowhiten", DrawSpec("gaussian", True, False)),
]


def measure_sample_ms(family: str, k: int, reps: int = 8) -> float:
    m = k // 2
    spec = DrawSpec(family, True, False)
    for _ in range(2):
        rng_np = np.random.default_rng(0)
        rng_fnp = fnp.random.default_rng(0)
        draw_half(spec, m, rng_np, rng_fnp)
    t0 = time.perf_counter()
    for i in range(reps):
        rng_np = np.random.default_rng(i)
        rng_fnp = fnp.random.default_rng(i)
        u = draw_half(spec, m, rng_np, rng_fnp)
        _ = np.vstack([u, -u])
    return (time.perf_counter() - t0) / reps


def measure_predict_ms(family: str, k: int, reps: int = 5) -> float:
    mlp = build_mlp(WIDTH, DEPTH, 0)
    weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
    spec = DrawSpec(family, True, True)
    for _ in range(2):
        _predict_once(weights, spec, k, 0)
    t0 = time.perf_counter()
    for i in range(reps):
        _predict_once(weights, spec, k, i)
    return (time.perf_counter() - t0) / reps


def _predict_once(weights, spec: DrawSpec, k: int, seed: int) -> None:
    rng_np = np.random.default_rng(seed)
    rng_fnp = fnp.random.default_rng(seed)
    x = sample_batch(spec, k, rng_np, rng_fnp)
    _ = estimate(spec, weights, x)


def part_a_ladder() -> dict[str, float]:
    print("=" * 78)
    print(f"A) Variance ladder @ k={LADDER_K} ({len(LADDER_SEEDS)} seeds × {LADDER_B} batches)")
    print("=" * 78)
    totals: dict[str, list[float]] = {spec_name(s): [] for s in LADDER_SPECS}
    for s in LADDER_SEEDS:
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
        truth = truth_mean(weights, s)
        row = {}
        for spec in LADDER_SPECS:
            name = spec_name(spec)
            row[name] = run_mse(spec, weights, truth, s, LADDER_K, LADDER_B)
            totals[name].append(row[name])
        base = row["gaussian+anti+whiten"]
        print(
            f"seed {s}  "
            + "  ".join(
                f"{n.split('+')[0][:4]}{'+'+n.split('+')[1][0] if len(n.split('+'))>1 else ''}{'+'+n.split('+')[2][0] if len(n.split('+'))>2 else ''}={row[n]/base:.3f}x"
                for n in sorted(row) if n != "gaussian+anti+whiten"
            )
        )
    means = {n: float(np.mean(v)) for n, v in totals.items()}
    prod = means["gaussian+anti+whiten"]
    print(f"\n{'config':>22} {'MSE':>12} {'vs prod':>10}")
    for n in sorted(means, key=lambda x: means[x]):
        print(f"{n:>22} {means[n]:>12.3e} {means[n]/prod:>9.3f}x")
    return means


def part_b_pipeline() -> dict[str, float]:
    print("\n" + "=" * 78)
    print(f"B) Pipeline ablation @ k={K} ({len(SEEDS)} seeds × {B} batches)")
    print("=" * 78)
    totals: dict[str, list[float]] = {n: [] for n, _ in PIPELINE_SPECS}
    for s in SEEDS:
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
        truth = truth_mean(weights, s)
        row = {}
        for name, spec in PIPELINE_SPECS:
            row[name] = run_mse(spec, weights, truth, s, K, B)
            totals[name].append(row[name])
        base = row["prod"]
        print(
            f"seed {s:2d}  "
            + "  ".join(
                f"{n}={row[n]/base:.3f}x" for n, _ in PIPELINE_SPECS if n != "prod"
            )
        )
    return {n: float(np.mean(v)) for n, v in totals.items()}


def part_c_kprod(k_prod: int) -> dict[str, float]:
    print("\n" + "=" * 78)
    print(f"C) Production k={k_prod} (seeds 0..{len(K_PROD_SEEDS)-1})")
    print("=" * 78)
    names = ["prod", "sobol_iid", "sobol_prod", "lhs_prod"]
    spec_map = dict(PIPELINE_SPECS)
    totals = {n: [] for n in names}
    for s in K_PROD_SEEDS:
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
        truth = truth_mean(weights, s)
        row = {n: run_mse(spec_map[n], weights, truth, s, k_prod, B) for n in names}
        totals["prod"].append(row["prod"])
        for n in names:
            totals[n].append(row[n])
        print(f"seed {s}  " + "  ".join(f"{n}={row[n]/row['prod']:.3f}x" for n in names if n != "prod"))
    return {n: float(np.mean(v)) for n, v in totals.items()}


def part_d_timing(k_prod: int) -> dict[str, float]:
    print("\n" + "=" * 78)
    print(f"D) Wall-time + budget @ k={k_prod}")
    print("=" * 78)
    families = ["gaussian", "sobol", "lhs"]
    sample_ms = {f: measure_sample_ms(f, k_prod) * 1000 for f in families}
    predict_ms = {f: measure_predict_ms(f, k_prod) * 1000 for f in families}
    t_g = sample_ms["gaussian"]
    rm_extra = {f: max(0.0, sample_ms[f] - t_g) / 1000.0 for f in families}
    k_adj = {f: k_budget_minus_rm(rm_extra[f]) for f in families}
    print(f"{'family':>10} {'sample ms':>10} {'predict ms':>11} {'ΔR s':>8} {'k_adj':>7}")
    for f in families:
        print(
            f"{f:>10} {sample_ms[f]:9.1f} {predict_ms[f]:10.1f} "
            f"{rm_extra[f]:8.3f} {k_adj[f]:7d}"
        )
    return {"rm_extra": rm_extra, "predict_ms": predict_ms, "k_adj": k_adj}


def part_e_exclusive(k_prod: int, rm_pred: dict[str, float]) -> dict[str, float]:
    print("\n" + "=" * 78)
    print(f"E) Exclusive VR @ k={k_prod} (whitening on/off as labeled)")
    print("=" * 78)
    specs = [
        ("prod (gauss+anti+whiten)", DrawSpec("gaussian", True, True)),
        ("sobol+anti+whiten", DrawSpec("sobol", True, True)),
        ("lhs+anti+whiten", DrawSpec("lhs", True, True)),
        ("gauss+whiten no anti", DrawSpec("gaussian", False, True)),
        ("gauss+anti no whiten", DrawSpec("gaussian", True, False)),
    ]
    totals: dict[str, list[float]] = {n: [] for n, _ in specs}
    adj_totals: dict[str, list[float]] = {n: [] for n, _ in specs}
    rm = {
        "gaussian": rm_pred["gaussian"],
        "sobol": rm_pred["sobol"],
        "lhs": rm_pred["lhs"],
    }
    for s in K_PROD_SEEDS:
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
        truth = truth_mean(weights, s)
        row = {}
        for name, spec in specs:
            m = run_mse(spec, weights, truth, s, k_prod, EXCL_B)
            row[name] = m
            totals[name].append(m)
            adj_totals[name].append(adj_proxy(m, k_prod, rm[spec.family]))
        base = row["prod (gauss+anti+whiten)"]
        print(f"seed {s}  " + "  ".join(f"{n.split()[0]}={row[n]/base:.3f}x" for n, _ in specs[1:]))
    means = {n: float(np.mean(v)) for n, v in totals.items()}
    adjs = {n: float(np.mean(v)) for n, v in adj_totals.items()}
    prod_adj = adjs["prod (gauss+anti+whiten)"]
    print(f"\n{'config':>28} {'MSE':>12} {'adj_proxy':>12} {'vs prod adj':>12}")
    for n in means:
        print(f"{n:>28} {means[n]:>12.3e} {adjs[n]:>12.3e} {adjs[n]/prod_adj:>11.3f}x")
    return adjs


def main() -> None:
    k_prod = prod_k()
    print("Sobol full ablation (Joe-Kuo fnp + Acklam Φ^{-1})")
    print(f"Budget={BUDGET:.2e}  frac={FRAC}  k_prod={k_prod}\n")

    ladder = part_a_ladder()
    pipe = part_b_pipeline()
    kprod = part_c_kprod(k_prod)
    timing = part_d_timing(k_prod)
    exclusive = part_e_exclusive(k_prod, timing["predict_ms"])

    prod_pipe = pipe["prod"]
    prod_adj = exclusive["prod (gauss+anti+whiten)"]
    sobol_adj = exclusive["sobol+anti+whiten"]
    lhs_adj = exclusive["lhs+anti+whiten"]

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    print(f"  B @ k={K}: sobol_prod MSE {pipe['sobol_prod']/prod_pipe:.3f}x vs prod")
    print(f"  C @ k={k_prod}: sobol_prod MSE {kprod['sobol_prod']/kprod['prod']:.3f}x vs prod")
    print(f"  D: sobol sample {timing['rm_extra']['sobol']*1000:.0f} ms slower than gaussian (ΔR)")
    print(f"  E adj_proxy: prod={prod_adj:.3e}  sobol={sobol_adj:.3e} ({sobol_adj/prod_adj:.3f}x)")
    print(f"               lhs={lhs_adj:.3e} ({lhs_adj/prod_adj:.3f}x)")
    ladder_prod = ladder["gaussian+anti+whiten"]
    ladder_sobol = ladder["sobol+anti+whiten"]
    print(f"  A ladder: sobol+anti+whiten {ladder_sobol/ladder_prod:.3f}x vs gaussian prod")

    if sobol_adj < 0.97 * prod_adj:
        print("→ PASS gate (<0.97× adj): consider grader A/B with Sobol sampler.")
    else:
        print("→ FAIL gate: keep _SAMPLER='gaussian'.")
        print("  Whitening supersedes QMC low-order moment matching; ReLU integrand")
        print("  is non-smooth; Sobol R_m cost reduces k at equal budget.")


if __name__ == "__main__":
    main()
