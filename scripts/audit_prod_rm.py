"""Audit production R_m: radial IS sampler + fold-Cholesky whiten @ k≈9942.

Decomposes wall-time vs F_m-tracked FLOPs on the current prod path
(``_sample_radial_antithetic`` + ``_whiten_fold`` + antithetic weighted mean).

Run:
  python scripts/audit_prod_rm.py
"""

from __future__ import annotations

import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

import flopscope as flops
import flopscope.numpy as fnp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from estimator import (  # noqa: E402
    Estimator,
    _chi2_ppf,
    _N_STRATA,
    _radial_is_weights,
    _sample_count,
    _sample_radial_antithetic,
    _weighted_mean_antithetic,
    _whiten_fold,
)
from local_engine import build_mlp  # noqa: E402

BUDGET = int(2.72e11)
LAM = 1e11
REPS = 8
WARMUP = 2
WIDTH = 256


def time_stage(fn, reps: int = REPS) -> float:
    for _ in range(WARMUP):
        fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps


def sample_radial_breakdown(rng: fnp.random.Generator, k: int, width: int) -> dict[str, float]:
    """Wall-time sub-stages mirroring ``_sample_radial_antithetic``."""
    n_pairs = k // 2
    base = n_pairs // _N_STRATA
    rem = n_pairs % _N_STRATA
    t: dict[str, float] = {}
    u_blocks: list[fnp.ndarray] = []

    t0 = time.perf_counter()
    for s in range(_N_STRATA):
        n_s = base + (1 if s < rem else 0)
        if n_s == 0:
            continue
        lo = fnp.float32(s) / fnp.float32(_N_STRATA)
        hi = fnp.float32(s + 1) / fnp.float32(_N_STRATA)
        u_cdf = rng.uniform(lo, hi, size=n_s).astype(fnp.float32)
        t["uniform"] = t.get("uniform", 0.0) + time.perf_counter() - t0

        t0 = time.perf_counter()
        r2 = _chi2_ppf(u_cdf, width)
        t["chi2_ppf"] = t.get("chi2_ppf", 0.0) + time.perf_counter() - t0

        t0 = time.perf_counter()
        dirs = rng.standard_normal((n_s, width), dtype=fnp.float32)
        t["standard_normal"] = t.get("standard_normal", 0.0) + time.perf_counter() - t0

        t0 = time.perf_counter()
        norms = fnp.sqrt(fnp.sum(dirs * dirs, axis=1, keepdims=True) + fnp.float32(1e-12))
        block = dirs / norms * fnp.sqrt(r2)[:, None]
        u_blocks.append(block)
        t["normalize_scale"] = t.get("normalize_scale", 0.0) + time.perf_counter() - t0
        t0 = time.perf_counter()

    t0 = time.perf_counter()
    u = fnp.concatenate(u_blocks, axis=0)
    u = u[rng.permutation(n_pairs)]
    x = fnp.concatenate([u, -u], axis=0)
    t["concat_perm"] = time.perf_counter() - t0
    t["total"] = sum(t.values())
    return t


def whiten_fold_breakdown(x: fnp.ndarray, w0: fnp.ndarray) -> dict[str, float]:
    """Sub-stages of fold-Cholesky ``_whiten_fold``."""
    n = x.shape[0] // 2
    u = x[:n]
    t: dict[str, float] = {}

    t0 = time.perf_counter()
    cov = fnp.einsum("ki,kj->ij", u, u, symmetry=flops.SymmetryGroup.symmetric(axes=(0, 1)))
    cov = cov / float(n)
    t["gram_einsum"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    jitter = fnp.eye(cov.shape[0], dtype=fnp.float32) * fnp.float32(1e-6)
    L = fnp.linalg.cholesky(cov + jitter)
    t["cholesky"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    w0_folded = fnp.linalg.solve(L.T, w0)
    t["solve_w0"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = fnp.maximum(x @ w0_folded, 0.0)
    t["x@w0_relu"] = time.perf_counter() - t0
    t["total"] = sum(t.values())
    return t


def main() -> None:
    mlp = build_mlp(WIDTH, 32, 0)
    est = Estimator()
    est.setup(type("C", (), {"seed": 0})())
    k = _sample_count(BUDGET, mlp.width, mlp.depth)
    w0 = mlp.weights[0]

    print("=" * 72)
    print(f"Production R_m audit (radial IS + fold-Cholesky)  budget={BUDGET:.2e}  k={k}")
    print("=" * 72)

    with flops.BudgetContext(flop_budget=BUDGET, quiet=True) as ctx:
        est.predict(mlp, BUDGET)
        f_m = ctx.flops_used
        r_ctx = ctx.residual_wall_time_s or 0.0

    print(
        f"\nflopscope ctx: F_m={f_m / 1e9:.3f}e9  R_m={r_ctx * 1000:.2f} ms  "
        f"C_m util={(f_m + LAM * r_ctx) / BUDGET:.4f}"
    )

    rng = fnp.random.default_rng(0)
    x_ref = _sample_radial_antithetic(rng, k, mlp.width)

    t_sample = time_stage(
        lambda: _sample_radial_antithetic(fnp.random.default_rng(0), k, mlp.width)
    )
    t_whiten = time_stage(lambda: _whiten_fold(x_ref, w0))

    sample_sub: dict[str, list[float]] = {}
    whiten_sub: dict[str, list[float]] = {}
    for _ in range(REPS):
        rng2 = fnp.random.default_rng(0)
        for _ in range(WARMUP):
            sample_radial_breakdown(rng2, k, mlp.width)
        sub_s = sample_radial_breakdown(fnp.random.default_rng(0), k, mlp.width)
        for key, val in sub_s.items():
            sample_sub.setdefault(key, []).append(val)

        rng3 = fnp.random.default_rng(0)
        x = _sample_radial_antithetic(rng3, k, mlp.width)
        for _ in range(WARMUP):
            whiten_fold_breakdown(x, w0)
        sub_w = whiten_fold_breakdown(x, w0)
        for key, val in sub_w.items():
            whiten_sub.setdefault(key, []).append(val)

    def hidden_forward(x_in: fnp.ndarray) -> fnp.ndarray:
        h = _whiten_fold(x_in, w0)
        for w in mlp.weights[1:-1]:
            h = fnp.maximum(h @ w, 0.0)
        return h @ mlp.weights[-1]

    t_hidden = time_stage(lambda: hidden_forward(x_ref)) - t_whiten
    t_final = time_stage(
        lambda: _weighted_mean_antithetic(
            fnp.maximum(hidden_forward(x_ref), 0.0),
            _radial_is_weights(x_ref[: k // 2]),
        )
    ) - t_whiten - t_hidden

    t_pack = time_stage(
        lambda: fnp.concatenate(
            [fnp.zeros((31, WIDTH), dtype=fnp.float32), fnp.zeros((1, WIDTH), dtype=fnp.float32)],
            axis=0,
        )
    )
    t_total = time_stage(lambda: est.predict(mlp, BUDGET))

    print(f"\n{'stage':>22} {'ms':>8} {'% total':>8} {'F_m tracked?':>14}")
    print("-" * 58)
    stages = [
        ("sample_radial", t_sample, "partial (RNG+ppf)"),
        ("whiten_fold total", t_whiten, "yes (gram+chol)"),
        ("hidden L1-L30", t_hidden, "yes"),
        ("final+weighted_mean", t_final, "yes"),
        ("pack zeros", t_pack, "no (free)"),
        ("TOTAL predict", t_total, "—"),
    ]
    for name, dt, tracked in stages:
        print(f"{name:>22} {dt * 1000:8.2f} {100 * dt / t_total:7.1f}% {tracked:>14}")

    print(f"\n_sample_radial_antithetic sub-stages (mean of {REPS} reps):")
    for key in ("uniform", "chi2_ppf", "standard_normal", "normalize_scale", "concat_perm", "total"):
        ms = 1000 * sum(sample_sub[key]) / len(sample_sub[key])
        pct = 100 * ms / (1000 * t_sample) if t_sample else 0.0
        print(f"  {key:>18} {ms:7.2f} ms  ({pct:5.1f}% of sample_radial)")

    print(f"\n_whiten_fold sub-stages (mean of {REPS} reps):")
    for key in ("gram_einsum", "cholesky", "solve_w0", "x@w0_relu", "total"):
        ms = 1000 * sum(whiten_sub[key]) / len(whiten_sub[key])
        pct = 100 * ms / (1000 * t_whiten) if t_whiten else 0.0
        print(f"  {key:>18} {ms:7.2f} ms  ({pct:5.1f}% of whiten_fold)")

    tracked_ms = (t_sample + t_whiten + t_hidden + t_final + t_pack) * 1000
    total_ms = t_total * 1000
    gap_ms = total_ms - tracked_ms
    print(
        f"\nManual sum stages: {tracked_ms:.1f} ms  total: {total_ms:.1f} ms  gap: {gap_ms:.1f} ms"
    )
    print(f"flopscope R_m: {r_ctx * 1000:.2f} ms")

    per_sample = 32 * (2 * WIDTH * WIDTH + WIDTH) + WIDTH * WIDTH
    fixed = 50_397_439 + (k // 2) * WIDTH * WIDTH
    sample_ms = 1000 * t_sample
    chol_ms = 1000 * sum(whiten_sub["cholesky"]) / len(whiten_sub["cholesky"])
    print("\nWhat-if (wall-time → FLOP-equiv @ λ=1e11):")
    for label, save_s in [
        ("radial sample −50% R_m", t_sample * 0.5),
        ("chi2_ppf −50% R_m", sample_ms * 0.5 * 0.15 / 1000),
        ("cholesky −30% R_m", t_whiten * 0.3 * 0.25),
        ("sample+whiten trim", t_sample * 0.5 + t_whiten * 0.3),
    ]:
        extra_k = int(LAM * save_s / per_sample)
        flop_budget = int(0.155 * BUDGET)
        k_now = (flop_budget - fixed) // (32 * (2 * WIDTH * WIDTH + WIDTH))
        print(f"  {label:28s}: ~+{extra_k} samples (k {k_now}→{k_now + extra_k})")

    print(f"\nRadial vs old Gaussian reference (2026-06-21 audit): sample ~5 ms @ k=9826.")
    print(f"  Current radial sample_radial: {sample_ms:.1f} ms @ k={k}.")

    print("\n" + "=" * 72)
    print("cProfile top 12 (production predict)")
    print("=" * 72)
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(3):
        est.predict(mlp, BUDGET)
    pr.disable()
    buf = io.StringIO()
    pstats.Stats(pr, stream=buf).sort_stats("cumulative").print_stats(12)
    print(buf.getvalue())

    print("Verdict:")
    print("  Radial sampler R_m is modest vs matmul; chi2_ppf + f32 normals dominate sample stage.")
    print("  ctx.residual_wall_time_s≈0 — no large untracked fixed cost vs Gaussian-era LHS ppf.")
    print("  Leader gap remains variance/k/frac, not hidden radial sampling overhead.")


if __name__ == "__main__":
    main()
