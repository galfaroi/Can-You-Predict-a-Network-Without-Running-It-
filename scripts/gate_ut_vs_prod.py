"""Unscented Transform vs production whitened MC gate.

Compares:
  1. flopscope FLOP profile (predict)
  2. paired final-layer MSE (10 seeds × 12 batches)
  3. per-layer MSE (UT all layers vs MC truth)
  4. adj_proxy
  5. whest validate on estimator_ut.py

Run: python scripts/gate_ut_vs_prod.py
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

from estimator import _BUDGET_FRACTION, _cov_einsum_flops, _sample_count  # noqa: E402
from local_engine import build_mlp, monte_carlo_layer_means  # noqa: E402
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC  # noqa: E402
from whestbench import MLP, SetupContext  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
SEEDS = list(range(5))
B = 8
N_TRUTH = 80_000
CHUNK = 4096
WHEST = ROOT / ".venv" / "bin" / "whest"
_WHITEN_FIXED = 50_397_439
_TRUTH_LAYER_N = 20_000


def make_ctx() -> SetupContext:
    return SetupContext(
        width=WIDTH,
        depth=DEPTH,
        flop_budget=BUDGET,
        api_version="1.0",
    )


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def prod_flops(k: int) -> int:
    return _WHITEN_FIXED + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def ut_flops_analytic() -> int:
    """Rough UT cost: per layer cholesky + (2n+1) matmuls + cov rebuild."""
    n = WIDTH
    pts = 2 * n + 1
    per_layer = int(5.6e6) + pts * (2 * n * n + n) + pts * n * n
    return per_layer * DEPTH


def adj_proxy(mse: float, flops: int, rm_s: float) -> float:
    return mse * max(0.1, (flops + _LAMBDA_FLOPS_PER_SEC * rm_s) / BUDGET)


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


def predict_all_layers(est, weights, seed: int) -> np.ndarray:
    mlp = MLP(
        width=WIDTH,
        depth=DEPTH,
        seed=seed,
        weights=[fnp.asarray(w, dtype=fnp.float32) for w in weights],
    )
    return np.asarray(est.predict(mlp, BUDGET), dtype=np.float64)


def truth_final_mean(weights: list[np.ndarray], seed: int) -> np.ndarray:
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


def paired_mse(est_path: Path) -> list[float]:
    est = load_estimator(est_path)
    est.setup(make_ctx())
    totals = []
    for s in SEEDS:
        weights = [np.asarray(w, dtype=np.float64) for w in build_mlp(WIDTH, DEPTH, s).weights]
        truth = truth_final_mean(weights, s)
        mses = []
        for b in range(B):
            mlp_seed = s * 10_000 + b * 17
            row = predict_once(est, weights, mlp_seed)
            mses.append(float(np.mean((row - truth) ** 2)))
        totals.append(float(np.mean(mses)))
    return totals


def profile_predict_flops(path: Path) -> int:
    est = load_estimator(path)
    est.setup(make_ctx())
    mlp = MLP(
        width=WIDTH,
        depth=DEPTH,
        seed=0,
        weights=[fnp.asarray(w, dtype=fnp.float32) for w in build_mlp(WIDTH, DEPTH, 0).weights],
    )
    with flops.BudgetContext(flop_budget=int(1e15), quiet=True) as ctx:
        est.predict(mlp, BUDGET)
    return int(ctx.flops_used)


def measure_predict_rm(est_path: Path, reps: int = 3) -> float:
    est = load_estimator(est_path)
    est.setup(make_ctx())
    weights = [np.asarray(w, dtype=np.float64) for w in build_mlp(WIDTH, DEPTH, 0).weights]
    for i in range(2):
        predict_once(est, weights, i)
    t0 = time.perf_counter()
    for i in range(reps):
        predict_once(est, weights, i)
    return (time.perf_counter() - t0) / reps


def run_whest(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(WHEST), *args], cwd=ROOT, capture_output=True, text=True)


def main() -> None:
    prod_path = ROOT / "estimator.py"
    ut_path = ROOT / "estimator_ut.py"
    k_prod = _sample_count(BUDGET, WIDTH, DEPTH)

    print("Unscented Transform vs production MC gate")
    print(f"budget={BUDGET:,}  k_prod={k_prod}  frac={_BUDGET_FRACTION}")

    print("\n--- FLOP profile (predict) ---")
    f_prod = profile_predict_flops(prod_path)
    f_ut = profile_predict_flops(ut_path)
    f_ut_est = ut_flops_analytic()
    print(f"  prod: {f_prod:,} FLOPs  (k={k_prod})")
    print(f"  UT:   {f_ut:,} FLOPs  (profiled)  analytic≈{f_ut_est:,}")
    print(f"  UT/prod FLOP ratio: {f_ut / f_prod:.4f}x")

    print("\n--- wall-time (predict, 3 reps) ---")
    rm_prod = measure_predict_rm(prod_path)
    rm_ut = measure_predict_rm(ut_path)
    print(f"  prod: {rm_prod * 1000:.0f} ms")
    print(f"  UT:   {rm_ut * 1000:.0f} ms")

    print(f"\n--- paired final-layer MSE ({len(SEEDS)} seeds × {B} batches) ---")
    print("  (truth = plain N(0,I) forward MC, 80k samples)")
    mse_prod = paired_mse(prod_path)
    mse_ut = paired_mse(ut_path)
    mp, mu = float(np.mean(mse_prod)), float(np.mean(mse_ut))
    ap = adj_proxy(mp, f_prod, rm_prod)
    au = adj_proxy(mu, f_ut, rm_ut)
    print(f"  prod: MSE={mp:.3e}  adj={ap:.3e}")
    print(f"  UT:   MSE={mu:.3e}  adj={au:.3e}  (MSE {mu/mp:.3f}x, adj {au/ap:.3f}x)")

    print("\n--- per-layer MSE (UT all layers vs MC truth, 8 seeds) ---")
    ut_est = load_estimator(ut_path)
    ut_est.setup(make_ctx())
    layer_mses: list[np.ndarray] = []
    for s in range(8):
        mlp = build_mlp(WIDTH, DEPTH, s)
        truth = np.asarray(
            monte_carlo_layer_means(mlp, _TRUTH_LAYER_N, seed=s + 5000),
            dtype=np.float64,
        )
        pred = predict_all_layers(ut_est, [np.asarray(w) for w in mlp.weights], s * 10_000)
        layer_mses.append(np.mean((pred - truth) ** 2, axis=1))
    pl = np.mean(np.stack(layer_mses, axis=0), axis=0)
    print(f"{'layer':>6} {'UT MSE':>12} {'vs L31':>10}")
    for li in (0, 8, 12, 16, 20, 24, 28, 31):
        print(f"L{li:02d}   {pl[li]:12.3e} {pl[li]/pl[31]:10.2f}x")

    print("\n--- whest validate (estimator_ut.py) ---")
    if WHEST.is_file():
        v = run_whest(["validate", "--estimator", "estimator_ut.py"])
        print(f"  exit {v.returncode}")
        if v.returncode != 0:
            print(v.stdout[-800:] if v.stdout else v.stderr)
    else:
        print("  skip (whest not found)")

    print("\n--- verdict ---")
    if mu / mp > 1.5:
        print(f"  UT MSE {mu/mp:.1f}x worse than prod — closure bias (expected at depth=32).")
    elif mu / mp < 0.97:
        print(f"  SURPRISE: UT beats prod on MSE ({mu/mp:.3f}x) — run grader A/B.")
    else:
        print(f"  UT MSE within ~50% of prod ({mu/mp:.3f}x) — marginal; check adj {au/ap:.3f}x.")
    if au / ap > 1.03:
        print(f"  adj_proxy {au/ap:.3f}x worse — keep prod.")
    elif au / ap < 0.97:
        print(f"  adj_proxy {au/ap:.3f}x better — consider grader A/B (unlikely).")


if __name__ == "__main__":
    main()
