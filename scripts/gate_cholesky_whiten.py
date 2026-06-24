"""Cholesky vs eigh fold-whiten grader gate.

Validates:
  1. flopscope FLOP savings (predict profile)
  2. k @ budget (eigh prod vs Cholesky A/B)
  3. whitening numerical drift (max |Δ| on folded L0 preactivations)
  4. paired MSE @ each estimator's max k (10 seeds × 12 batches)
  5. adj_proxy comparison
  6. whest validate on estimator_cholesky_whiten.py
  7. whest run --runner subprocess mini (3 MLPs) eigh vs chol

Run: python scripts/gate_cholesky_whiten.py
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
    _cov_einsum_flops,
    _sample_count,
    _whiten_fold,
)
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC, _eigh_flops  # noqa: E402
from local_engine import build_mlp  # noqa: E402
from whestbench import MLP, SetupContext  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
SEEDS = list(range(10))
B = 12
N_TRUTH = 80_000
CHUNK = 4096
WHEST = ROOT / ".venv" / "bin" / "whest"
_CHOL_FIXED = 50_397_439


def make_ctx() -> SetupContext:
    return SetupContext(
        width=WIDTH,
        depth=DEPTH,
        flop_budget=BUDGET,
        api_version="1.0",
    )


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def eigh_fixed_flops() -> int:
    return _eigh_flops(WIDTH) + 2 * (2 * WIDTH**3)


def flops_for_k(k: int, *, chol: bool) -> int:
    fixed = _CHOL_FIXED if chol else eigh_fixed_flops()
    return fixed + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def adj_proxy(mse: float, k: int, rm_s: float, *, chol: bool) -> float:
    f = flops_for_k(k, chol=chol)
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
    out = np.asarray(est.predict(mlp, BUDGET), dtype=np.float64)
    return out[-1]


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
    totals = []
    for s in SEEDS:
        weights = [np.asarray(w, dtype=np.float64) for w in build_mlp(WIDTH, DEPTH, s).weights]
        truth = truth_mean(weights, s)
        mses = []
        for b in range(B):
            mlp_seed = s * 10_000 + b * 17
            row = predict_once(est, weights, mlp_seed)
            mses.append(float(np.mean((row - truth) ** 2)))
        totals.append(float(np.mean(mses)))
    return totals


def whiten_drift_stats() -> tuple[float, float]:
    """Max/mean |Δ| on L0 post-ReLU activations (eigh vs Cholesky), same x/W0."""
    import estimator_cholesky_whiten as chol_mod  # noqa: WPS433

    drifts = []
    for s in SEEDS:
        weights = [np.asarray(w, dtype=np.float64) for w in build_mlp(WIDTH, DEPTH, s).weights]
        w0 = fnp.asarray(weights[0], dtype=fnp.float32)
        rng = fnp.random.default_rng(s)
        k = _sample_count(BUDGET, WIDTH, DEPTH)
        u = rng.standard_normal((k // 2, WIDTH), dtype=fnp.float32)
        x = fnp.concatenate([u, -u], axis=0)
        a = np.asarray(_whiten_fold(x, w0), dtype=np.float64)
        b = np.asarray(chol_mod._whiten_fold_chol(x, w0), dtype=np.float64)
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
    chol_path = ROOT / "estimator_cholesky_whiten.py"

    # Reload chol module (scoped swap inside Estimator.predict — prod stays clean).
    import estimator_cholesky_whiten as chol_mod  # noqa: WPS433

    k_eigh = _sample_count(BUDGET, WIDTH, DEPTH)
    k_chol = chol_mod._sample_count_chol(BUDGET, WIDTH, DEPTH)

    print("=" * 72)
    print("Cholesky fold-whiten grader gate")
    print("=" * 72)
    print(f"Budget={BUDGET:.2e}  frac={_BUDGET_FRACTION}")
    print(f"k_eigh={k_eigh}  k_chol={k_chol}  (Δk={k_chol - k_eigh:+d})")
    print(f"fixed FLOPs: eigh≈{eigh_fixed_flops():,}  chol≈{_CHOL_FIXED:,}")

    print("\n--- flopscope predict profile ---")
    f_e = profile_predict_flops(prod_path)
    f_c = profile_predict_flops(chol_path)
    print(f"  eigh predict: {f_e:,} FLOPs")
    print(f"  chol predict: {f_c:,} FLOPs  (Δ={f_c - f_e:+,})")

    print("\n--- L0 whitening drift (eigh vs chol) ---")
    drift_max, drift_mean = whiten_drift_stats()
    print(f"  max |Δ| over {len(SEEDS)} seeds: {drift_max:.4g}")
    print(f"  mean of per-seed max |Δ|: {drift_mean:.4g}")

    print("\n--- predict wall-time ---")
    try:
        rm_e = measure_predict_rm(prod_path)
        rm_c = measure_predict_rm(chol_path)
        print(f"  eigh: {rm_e * 1000:.0f} ms")
        print(f"  chol: {rm_c * 1000:.0f} ms  (Δ={rm_c - rm_e:+.3f}s)")
    except Exception as exc:
        print(f"  timing failed: {exc}")
        rm_e = rm_c = 0.29

    print(f"\n--- paired MSE ({len(SEEDS)} seeds × {B} batches) ---")
    print("  (running eigh prod…)")
    mse_e = paired_mse(prod_path)
    print("  (running chol…)")
    mse_c = paired_mse(chol_path)
    me, mc = float(np.mean(mse_e)), float(np.mean(mse_c))
    ae = adj_proxy(me, k_eigh, rm_e, chol=False)
    ac = adj_proxy(mc, k_chol, rm_c, chol=True)
    print(f"  eigh: MSE={me:.3e}  adj={ae:.3e}")
    print(f"  chol: MSE={mc:.3e}  adj={ac:.3e}  (MSE {mc/me:.3f}x, adj {ac/ae:.3f}x)")

    print("\n--- whest validate (chol entry) ---")
    if WHEST.is_file():
        v = run_whest(["validate", "--estimator", str(chol_path.relative_to(ROOT))])
        tail = (v.stdout or v.stderr or "")[-500:]
        print(tail)
        print(f"  exit={v.returncode}")
    else:
        print("  SKIP: .venv/bin/whest not found")

    print("\n--- whest run subprocess mini (3 MLPs) ---")
    if WHEST.is_file():
        for label, rel in [("eigh", "estimator.py"), ("chol", "estimator_cholesky_whiten.py")]:
            r = run_whest(
                [
                    "run",
                    "--estimator",
                    rel,
                    "--runner",
                    "subprocess",
                    "--split",
                    "mini",
                    "--n-mlps",
                    "3",
                    "--seed",
                    "42",
                    "--format",
                    "plain",
                ]
            )
            print(f"  {label}: exit={r.returncode}")
            for line in (r.stdout or r.stderr or "").splitlines():
                low = line.lower()
                if "adjusted" in low or "score" in low or "error" in low:
                    print(f"    {line.strip()}")
    else:
        print("  SKIP")

    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    if ac < 0.97 * ae and mc <= 1.03 * me:
        print(f"  PASS adj gate: chol adj {ac/ae:.3f}x, MSE {mc/me:.3f}x — consider grader A/B.")
    elif mc < 0.97 * me and ac <= ae:
        print(f"  MARGINAL: MSE {mc/me:.3f}x better but adj {ac/ae:.3f}x — k/FLOP model mismatch?")
    else:
        print(f"  FAIL: adj {ac/ae:.3f}x, MSE {mc/me:.3f}x — keep eigh prod.")
    print("  Entry: estimator_cholesky_whiten.py (single-file submit for A/B only).")


if __name__ == "__main__":
    main()
