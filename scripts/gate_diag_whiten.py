"""Diagonal vs full Cholesky fold-whiten grader gate.

Validates:
  1. k @ budget (full prod vs diagonal)
  2. flopscope predict profile
  3. L0 activation drift (full vs diagonal)
  4. MSE @ fixed k (fair variance, same k as prod)
  5. paired MSE @ each estimator's max k (10 seeds × 12 batches)
  6. adj_proxy comparison
  7. whest validate on estimator_diag_whiten.py

Run: python scripts/gate_diag_whiten.py
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import time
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
    _sample_inputs,
    _whiten_fold,
)
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC  # noqa: E402
from estimator_diag_whiten import _diag_cov_flops, _sample_count_diag, _whiten_fold_diag  # noqa: E402
from local_engine import build_mlp  # noqa: E402
from whestbench import MLP, SetupContext  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
SEEDS = list(range(10))
B = 12
N_TRUTH = 80_000
CHUNK = 4096
WHEST = ROOT / ".venv" / "bin" / "whest"


def make_ctx() -> SetupContext:
    return SetupContext(width=WIDTH, depth=DEPTH, flop_budget=BUDGET, api_version="1.0")


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def flops_for_k(k: int, *, diag: bool) -> int:
    cov = _diag_cov_flops(k, WIDTH) if diag else _cov_einsum_flops(k, WIDTH)
    fixed = 0 if diag else _WHITEN_FIXED_FLOPS
    return fixed + cov + k * per_sample_flops()


def adj_proxy(mse: float, k: int, rm_s: float, *, diag: bool) -> float:
    f = flops_for_k(k, diag=diag)
    return mse * max(0.1, (f + _LAMBDA_FLOPS_PER_SEC * rm_s) / BUDGET)


def load_estimator(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Estimator()


def predict_once(est, weights, seed: int) -> np.ndarray:
    mlp = MLP(
        width=WIDTH,
        depth=DEPTH,
        seed=seed,
        weights=[fnp.asarray(w, dtype=fnp.float32) for w in weights],
    )
    return np.asarray(est.predict(mlp, BUDGET), dtype=np.float64)[-1]


def truth_mean(weights: list[np.ndarray], seed: int) -> np.ndarray:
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


def measure_predict_rm(est_path: Path, reps: int = 3) -> float:
    est = load_estimator(est_path)
    est.setup(make_ctx())
    weights = [np.asarray(w, dtype=np.float64) for w in build_mlp(WIDTH, DEPTH, 0).weights]
    for _ in range(2):
        predict_once(est, weights, 0)
    t0 = time.perf_counter()
    for i in range(reps):
        predict_once(est, weights, i)
    return (time.perf_counter() - t0) / reps


def paired_mse(est_path: Path) -> list[float]:
    est = load_estimator(est_path)
    est.setup(make_ctx())
    out = []
    for s in SEEDS:
        weights = [np.asarray(w, dtype=np.float64) for w in build_mlp(WIDTH, DEPTH, s).weights]
        truth = truth_mean(weights, s)
        mses = []
        for b in range(B):
            row = predict_once(est, weights, s * 10_000 + b * 17)
            mses.append(float(np.mean((row - truth) ** 2)))
        out.append(float(np.mean(mses)))
    return out


def mse_at_fixed_k(k: int, *, diag: bool) -> float:
    whiten = _whiten_fold_diag if diag else _whiten_fold
    mses = []
    for s in SEEDS:
        weights = [np.asarray(w, dtype=np.float64) for w in build_mlp(WIDTH, DEPTH, s).weights]
        truth = truth_mean(weights, s)
        for b in range(B):
            seed = s * 10_000 + b * 17
            rng = fnp.random.default_rng(seed)
            mlp = MLP(
                width=WIDTH,
                depth=DEPTH,
                seed=seed,
                weights=[fnp.asarray(w, dtype=fnp.float32) for w in weights],
            )
            x = _sample_inputs(rng, k, WIDTH)
            h = whiten(x, mlp.weights[0])
            for w in mlp.weights[1:-1]:
                h = fnp.maximum(h @ w, 0.0)
            z = h @ mlp.weights[-1]
            row = np.asarray(fnp.mean(fnp.maximum(z, 0.0), axis=0), dtype=np.float64)
            mses.append(float(np.mean((row - truth) ** 2)))
    return float(np.mean(mses))


def whiten_drift_stats() -> tuple[float, float]:
    drifts = []
    for s in SEEDS:
        weights = [np.asarray(w, dtype=np.float64) for w in build_mlp(WIDTH, DEPTH, s).weights]
        w0 = fnp.asarray(weights[0], dtype=fnp.float32)
        rng = fnp.random.default_rng(s)
        k = _sample_count(BUDGET, WIDTH, DEPTH)
        u = rng.standard_normal((k // 2, WIDTH), dtype=fnp.float32)
        x = fnp.concatenate([u, -u], axis=0)
        a = np.asarray(_whiten_fold(x, w0), dtype=np.float64)
        b = np.asarray(_whiten_fold_diag(x, w0), dtype=np.float64)
        drifts.append(float(np.max(np.abs(a - b))))
    return float(max(drifts)), float(np.mean(drifts))


def profile_predict_flops(est_path: Path) -> int:
    est = load_estimator(est_path)
    est.setup(make_ctx())
    mlp = build_mlp(WIDTH, DEPTH, 0)
    weights = [fnp.asarray(w, dtype=fnp.float32) for w in mlp.weights]
    m = MLP(width=WIDTH, depth=DEPTH, seed=0, weights=weights)
    with flops.BudgetContext(flop_budget=10**15) as b:
        est.predict(m, BUDGET)
    return int(b.flops_used)


def run_whest(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([str(WHEST), *args], cwd=ROOT, capture_output=True, text=True)


def main() -> None:
    prod_path = ROOT / "estimator.py"
    diag_path = ROOT / "estimator_diag_whiten.py"

    k_full = _sample_count(BUDGET, WIDTH, DEPTH)
    k_diag = _sample_count_diag(BUDGET, WIDTH, DEPTH)

    print("=" * 72)
    print("Diagonal vs full Cholesky fold-whiten gate")
    print("=" * 72)
    print(f"Budget={BUDGET:.2e}  frac={_BUDGET_FRACTION}")
    print(f"k_full={k_full}  k_diag={k_diag}  (Δk={k_diag - k_full:+d})")
    print(
        f"whiten FLOPs @ k_full: full≈{_WHITEN_FIXED_FLOPS + _cov_einsum_flops(k_full, WIDTH):,}  "
        f"diag≈{_diag_cov_flops(k_full, WIDTH):,}"
    )

    print("\n--- flopscope predict profile ---")
    f_full = profile_predict_flops(prod_path)
    f_diag = profile_predict_flops(diag_path)
    print(f"  full predict: {f_full:,} FLOPs")
    print(f"  diag predict: {f_diag:,} FLOPs  (Δ={f_diag - f_full:+,})")

    print("\n--- L0 whitening drift (full vs diagonal) ---")
    drift_max, drift_mean = whiten_drift_stats()
    print(f"  max |Δ| over {len(SEEDS)} seeds: {drift_max:.4g}")
    print(f"  mean of per-seed max |Δ|: {drift_mean:.4g}")

    print("\n--- predict wall-time ---")
    try:
        rm_full = measure_predict_rm(prod_path)
        rm_diag = measure_predict_rm(diag_path)
        print(f"  full: {rm_full * 1000:.0f} ms")
        print(f"  diag: {rm_diag * 1000:.0f} ms  (Δ={rm_diag - rm_full:+.3f}s)")
    except Exception as exc:
        print(f"  timing failed: {exc}")
        rm_full = rm_diag = 0.29

    print(f"\n--- MSE @ fixed k={k_full} (fair variance, same k) ---")
    mse_full_fix = mse_at_fixed_k(k_full, diag=False)
    mse_diag_fix = mse_at_fixed_k(k_full, diag=True)
    print(f"  full:  {mse_full_fix:.3e}")
    print(f"  diag:  {mse_diag_fix:.3e}  ({mse_diag_fix / mse_full_fix:.3f}x)")

    print(f"\n--- paired MSE @ each max k ({len(SEEDS)} seeds × {B} batches) ---")
    print("  (running full prod…)")
    mse_full = paired_mse(prod_path)
    print("  (running diagonal…)")
    mse_diag = paired_mse(diag_path)
    mf, md = float(np.mean(mse_full)), float(np.mean(mse_diag))
    af = adj_proxy(mf, k_full, rm_full, diag=False)
    ad = adj_proxy(md, k_diag, rm_diag, diag=True)
    print(f"  full: MSE={mf:.3e}  adj={af:.3e}")
    print(f"  diag: MSE={md:.3e}  adj={ad:.3e}  (MSE {md/mf:.3f}x, adj {ad/af:.3f}x)")

    print("\n--- whest validate (diag entry) ---")
    if WHEST.is_file():
        v = run_whest(["validate", "--estimator", str(diag_path.relative_to(ROOT))])
        tail = (v.stdout or v.stderr or "")[-500:]
        print(tail)
        print(f"  exit={v.returncode}")
    else:
        print("  SKIP: .venv/bin/whest not found")

    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    if ad < 0.97 * af and md <= 1.03 * mf:
        print(f"  PASS adj gate: diag adj {ad/af:.3f}x, MSE {md/mf:.3f}x — consider grader A/B.")
    elif md < 0.97 * mf and ad <= af:
        print(f"  MARGINAL: MSE {md/mf:.3f}x better but adj {ad/af:.3f}x — k/FLOP model mismatch?")
    else:
        print(
            f"  FAIL — keep full Cholesky prod "
            f"(adj {ad/af:.3f}x, fixed-k MSE {mse_diag_fix/mse_full_fix:.3f}x, max-k MSE {md/mf:.3f}x)."
        )


if __name__ == "__main__":
    main()
