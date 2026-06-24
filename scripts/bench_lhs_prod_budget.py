"""LHS-prod final benchmark: original vs corrected (Acklam / perm ceiling).

Pipeline: LHS → Φ^{-1} → antithetic [u;-u] → fold-whiten @ W0

Configs @ budget=272B:
  prod              Gaussian + anti + whiten
  lhs_prod          original (argsort + flopscope ppf)
  lhs_fast          Acklam ppf (fnp, grader-candidate)
  lhs_ceil          numpy perm + Acklam (engineering ceiling, not grader-safe)

Run: python scripts/bench_lhs_prod_budget.py
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import flopscope as flops
import flopscope.numpy as fnp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from estimator import (  # noqa: E402
    _BUDGET_FRACTION,
    _WHITEN_FIXED_FLOPS,
    _cov_einsum_flops,
    _sample_count,
    _whiten_fold,
)
from qmc_helpers import (  # noqa: E402
    _LAMBDA_FLOPS_PER_SEC,
    _LHS_RM_EXTRA_S,
    _LHS_RM_EXTRA_S_CEIL,
    _LHS_RM_EXTRA_S_FAST,
    _acklam_ppf,
    _eigh_flops,
    _lhs_normal,
    _lhs_normal_fast,
    _lhs_normal_ceil,
    sample_count_qmc,
)
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
SEEDS = list(range(15))
B = 20
N_TRUTH = 80_000
CHUNK = 4096
LAM = _LAMBDA_FLOPS_PER_SEC


@dataclass(frozen=True)
class SamplerSpec:
    name: str
    sampler: str
    draw_fn: object  # (rng, n, w) -> array
    rm_extra_cfg: float  # configured ΔR for k budget


def per_sample_flops(width: int, depth: int) -> int:
    return depth * (2 * width * width + width) + width * width


def fixed_flops(width: int) -> int:
    return _eigh_flops(width) + 2 * (2 * width**3)


def k_for(sampler: str, budget: int = BUDGET) -> int:
    if sampler == "gaussian":
        return _sample_count(budget, WIDTH, DEPTH)
    return sample_count_qmc(
        budget,
        WIDTH,
        DEPTH,
        sampler=sampler,
        whiten_fixed=_WHITEN_FIXED_FLOPS,
        cov_flops_fn=_cov_einsum_flops,
    )


def flops_for_k(k: int) -> int:
    return fixed_flops(WIDTH) + k * per_sample_flops(WIDTH, DEPTH)


def measure_rm_sample(spec: SamplerSpec, k: int, reps: int = 8) -> float:
    m = k // 2
    for _ in range(2):
        rng = fnp.random.default_rng(0)
        u = spec.draw_fn(rng, m, WIDTH)
        _ = fnp.concatenate([u, -u], axis=0)
    t0 = time.perf_counter()
    for _ in range(reps):
        rng = fnp.random.default_rng(0)
        u = spec.draw_fn(rng, m, WIDTH)
        _ = fnp.concatenate([u, -u], axis=0)
    return (time.perf_counter() - t0) / reps


def measure_rm_predict(spec: SamplerSpec, k: int, reps: int = 5) -> float:
    mlp = build_mlp(WIDTH, DEPTH, 0)
    weights = mlp.weights
    for _ in range(2):
        _predict_once(weights, spec, k, 0)
    t0 = time.perf_counter()
    for i in range(reps):
        _predict_once(weights, spec, k, i)
    return (time.perf_counter() - t0) / reps


def _predict_once(weights, spec: SamplerSpec, k: int, seed: int) -> None:
    rng = fnp.random.default_rng(seed)
    u = spec.draw_fn(rng, k // 2, WIDTH)
    x = fnp.concatenate([u, -u], axis=0)
    h = _whiten_fold(x, weights[0])
    for w in weights[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
    z = h @ weights[-1]
    _ = fnp.mean(fnp.maximum(z, 0.0), axis=0)


def forward_fold(x: np.ndarray, weights: list[np.ndarray]) -> np.ndarray:
    h = _whiten_fold(fnp.asarray(x, dtype=fnp.float32), fnp.asarray(weights[0], dtype=fnp.float32))
    h = np.asarray(h, dtype=np.float64)
    for w in weights[1:-1]:
        h = np.maximum(h @ np.asarray(w, dtype=np.float64), 0.0)
    z = h @ np.asarray(weights[-1], dtype=np.float64)
    return np.maximum(z, 0.0)


def truth_mean(weights: list[np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 9000)
    acc = np.zeros(WIDTH, dtype=np.float64)
    done = 0
    while done < N_TRUTH:
        b = min(CHUNK, N_TRUTH - done)
        x = rng.standard_normal((b, WIDTH))
        h = np.maximum(x @ weights[0], 0.0)
        for w in weights[1:-1]:
            h = np.maximum(h @ w, 0.0)
        acc += np.maximum(h @ weights[-1], 0.0).sum(0)
        done += b
    return acc / N_TRUTH


def sample_gaussian(k: int, rng_np: np.random.Generator) -> np.ndarray:
    u = rng_np.standard_normal((k // 2, WIDTH))
    return np.vstack([u, -u])


def sample_lhs(k: int, spec: SamplerSpec, rng_fnp: fnp.random.Generator) -> np.ndarray:
    u = np.asarray(spec.draw_fn(rng_fnp, k // 2, WIDTH), dtype=np.float64)
    return np.vstack([u, -u])


def adj_proxy(mse: float, k: int, rm_pred: float) -> float:
    return mse * max(0.1, (flops_for_k(k) + LAM * rm_pred) / BUDGET)


def ppf_check() -> None:
    rng = fnp.random.default_rng(0)
    p = fnp.clip(rng.random((256, WIDTH)).astype(fnp.float32), 1e-6, 1 - 1e-6)
    ex = flops.stats.norm.ppf(p).astype(fnp.float32)
    ap = _acklam_ppf(p)
    d = fnp.abs(ap - ex)
    print(
        f"Acklam fnp vs flopscope ppf: max|Δ|={float(fnp.max(d)):.3e}  "
        f"mean|Δ|={float(fnp.mean(d)):.3e}"
    )


def main() -> None:
    specs = [
        SamplerSpec("prod", "gaussian", lambda r, n, w: r.standard_normal((n, w), dtype=fnp.float32), 0.0),
        SamplerSpec("lhs_prod", "lhs", _lhs_normal, _LHS_RM_EXTRA_S),
        SamplerSpec("lhs_fast", "lhs_fast", _lhs_normal_fast, _LHS_RM_EXTRA_S_FAST),
        SamplerSpec("lhs_ceil", "lhs_ceil", _lhs_normal_ceil, _LHS_RM_EXTRA_S_CEIL),
    ]
    k_g = k_for("gaussian")
    ps = per_sample_flops(WIDTH, DEPTH)

    print("=" * 78)
    print("LHS-prod FINAL benchmark (original vs corrected)")
    print("=" * 78)
    print(f"Budget={BUDGET:.2e}  frac={_BUDGET_FRACTION}  λ={LAM:.0e}  k_prod={k_g}")
    ppf_check()

    # --- timing ---
    print(f"\n{'sampler':>12} {'sample ms':>10} {'predict ms':>11} {'ΔR sample':>10} {'k_budget':>9}")
    print("-" * 58)
    rm_sample: dict[str, float] = {}
    rm_pred: dict[str, float] = {}
    k_budget: dict[str, int] = {}
    t_g = measure_rm_sample(specs[0], k_g)
    for sp in specs:
        rs = measure_rm_sample(sp, k_g)
        rp = measure_rm_predict(sp, k_g)
        rm_sample[sp.name] = rs
        rm_pred[sp.name] = rp
        k_budget[sp.name] = k_for(sp.sampler)
        delta = rs - t_g
        print(
            f"{sp.name:>12} {rs*1000:9.1f} {rp*1000:10.1f} "
            f"{delta*1000:+9.1f} {k_budget[sp.name]:9d}"
        )

    # --- MSE paired ---
    eval_specs = [
        ("prod @ k_g", specs[0], k_g, rm_pred["prod"]),
        ("lhs_prod @ k_g", specs[1], k_g, rm_pred["lhs_prod"]),
        ("lhs_fast @ k_g", specs[2], k_g, rm_pred["lhs_fast"]),
        ("lhs_ceil @ k_g", specs[3], k_g, rm_pred["lhs_ceil"]),
        ("lhs_prod @ k_budget", specs[1], k_budget["lhs_prod"], rm_pred["lhs_prod"]),
        ("lhs_fast @ k_budget", specs[2], k_budget["lhs_fast"], rm_pred["lhs_fast"]),
        ("lhs_ceil @ k_budget", specs[3], k_budget["lhs_ceil"], rm_pred["lhs_ceil"]),
    ]

    totals: dict[str, list[float]] = {lb: [] for lb, _, _, _ in eval_specs}
    adj_totals: dict[str, list[float]] = {lb: [] for lb, _, _, _ in eval_specs}

    print(f"\nPaired MSE ({len(SEEDS)} seeds × {B} batches)\n")
    for s in SEEDS:
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
        truth = truth_mean(weights, s)
        row: dict[str, float] = {}
        for lb, sp, k, rm in eval_specs:
            mses = []
            tag = hash(lb) % 997
            for b in range(B):
                rng_fnp = fnp.random.default_rng(s * 10_000 + b * 17 + tag)
                if sp.name == "prod":
                    x = sample_gaussian(k, np.random.default_rng(s * 10_000 + b * 17 + tag))
                else:
                    x = sample_lhs(k, sp, rng_fnp)
                mses.append(float(np.mean((forward_fold(x, weights).mean(0) - truth) ** 2)))
            m = float(np.mean(mses))
            totals[lb].append(m)
            adj_totals[lb].append(adj_proxy(m, k, rm))
            row[lb] = m
        base = row["prod @ k_g"]
        print(
            f"seed {s:2d}  "
            + "  ".join(
                f"{lb.split()[0]}={row[lb]/base:.3f}x"
                for lb, _, _, _ in eval_specs
                if lb != "prod @ k_g"
            )
        )

    print("\n" + "-" * 78)
    print(f"{'config':>22} {'k':>6} {'MSE':>12} {'adj_proxy':>12} {'vs prod MSE':>11} {'vs prod adj':>11}")
    base_mse = float(np.mean(totals["prod @ k_g"]))
    base_adj = float(np.mean(adj_totals["prod @ k_g"]))
    for lb, _, k, _ in eval_specs:
        m = float(np.mean(totals[lb]))
        a = float(np.mean(adj_totals[lb]))
        print(
            f"{lb:>22} {k:>6} {m:>12.3e} {a:>12.3e} "
            f"{m/base_mse:>10.3f}x {a/base_adj:>10.3f}x"
        )

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    best = min(
        ((lb, float(np.mean(adj_totals[lb]))) for lb, _, _, _ in eval_specs if lb != "prod @ k_g"),
        key=lambda t: t[1],
    )
    print(f"Best non-prod adj_proxy: {best[0]} = {best[1]:.3e} ({best[1]/base_adj:.3f}x vs prod)")
    if best[1] < 0.97 * base_adj:
        print("→ PASS gate: consider grader A/B with corrected LHS sampler.")
    else:
        print("→ FAIL gate: keep _SAMPLER='gaussian'.")
        print(f"  lhs_fast saves {(rm_sample['lhs_prod']-rm_sample['lhs_fast'])*1000:.0f} ms sample vs lhs_prod")
        print(f"  but still {(rm_sample['lhs_fast']/t_g):.0f}× gaussian sample cost @ k={k_g}.")


if __name__ == "__main__":
    main()
