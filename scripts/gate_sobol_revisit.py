"""Sobol revisit gate — post sym-einsum + Cholesky prod (k≈9942).

Run: python scripts/gate_sobol_revisit.py
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import time
from pathlib import Path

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
from estimator_sobol_owen import _sample_count_sobol, _sample_inputs_sobol  # noqa: E402
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC, _SOBOL_SCIPY_RM_EXTRA_S, _scipy_sobol_normal  # noqa: E402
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


def flops_for_k(k: int) -> int:
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def adj_proxy(mse: float, k: int, rm_s: float) -> float:
    f = flops_for_k(k)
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


def _forward_prod(x: fnp.ndarray, mlp: MLP) -> fnp.ndarray:
    h = _whiten_fold(x, mlp.weights[0])
    for w in mlp.weights[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
    return h @ mlp.weights[-1]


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


def mse_at_fixed_k(k: int, *, sobol: bool) -> float:
    sample_fn = _sample_inputs_sobol if sobol else _sample_inputs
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
            x = sample_fn(rng, k, WIDTH)
            z = _forward_prod(x, mlp)
            row = np.asarray(fnp.mean(fnp.maximum(z, 0.0), axis=0), dtype=np.float64)
            mses.append(float(np.mean((row - truth) ** 2)))
    return float(np.mean(mses))


def sample_wall_ms(*, sobol: bool, reps: int = 5) -> float:
    k = _sample_count(BUDGET, WIDTH, DEPTH)
    m = k // 2
    draw = _scipy_sobol_normal if sobol else (lambda r, n, w: r.standard_normal((n, w), dtype=fnp.float32))
    for _ in range(2):
        draw(fnp.random.default_rng(0), m, WIDTH)
    t0 = time.perf_counter()
    for i in range(reps):
        draw(fnp.random.default_rng(i), m, WIDTH)
    return (time.perf_counter() - t0) / reps


def run_whest(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([str(WHEST), *args], cwd=ROOT, capture_output=True, text=True)


def main() -> None:
    prod_path = ROOT / "estimator.py"
    owen_path = ROOT / "estimator_sobol_owen.py"
    k_g = _sample_count(BUDGET, WIDTH, DEPTH)
    k_o = _sample_count_sobol(BUDGET, WIDTH, DEPTH)

    print("=" * 72)
    print("Sobol revisit gate (post Cholesky prod)")
    print("=" * 72)
    print(f"k_gaussian={k_g}  k_owen={k_o}  (Δk={k_o - k_g:+d})")
    print(f"R_m cfg scipy={_SOBOL_SCIPY_RM_EXTRA_S}s  whiten_fixed={_WHITEN_FIXED_FLOPS:,}")

    print("\n--- sample wall-time ---")
    rm_g = sample_wall_ms(sobol=False)
    rm_o = sample_wall_ms(sobol=True)
    print(f"  gaussian: {rm_g*1000:.1f} ms")
    print(f"  scipy Owen: {rm_o*1000:.1f} ms  (Δ={rm_o-rm_g:+.3f}s, cfg={_SOBOL_SCIPY_RM_EXTRA_S}s)")

    print(f"\n--- MSE @ fixed k={k_g} (same k, fair variance) ---")
    mse_g_fix = mse_at_fixed_k(k_g, sobol=False)
    mse_o_fix = mse_at_fixed_k(k_g, sobol=True)
    print(f"  gaussian: {mse_g_fix:.3e}")
    print(f"  scipy Owen @ k={k_g}: {mse_o_fix:.3e}  ({mse_o_fix/mse_g_fix:.3f}x)")

    print(f"\n--- paired MSE @ each max k ({len(SEEDS)}×{B}) ---")
    print("  prod…")
    mse_g = paired_mse(prod_path)
    print("  owen…")
    mse_o = paired_mse(owen_path)
    mg, mo = float(np.mean(mse_g)), float(np.mean(mse_o))
    ag = adj_proxy(mg, k_g, rm_g)
    ao = adj_proxy(mo, k_o, rm_o)
    print(f"  prod: MSE={mg:.3e}  adj={ag:.3e}")
    print(f"  owen: MSE={mo:.3e}  adj={ao:.3e}  (MSE {mo/mg:.3f}x, adj {ao/ag:.3f}x)")

    print("\n--- whest validate owen ---")
    if WHEST.is_file():
        v = run_whest(["validate", "--estimator", str(owen_path.relative_to(ROOT))])
        print(f"  exit={v.returncode}")
    else:
        print("  SKIP")

    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    if ao < 0.97 * ag and mo <= 1.03 * mg:
        print("  PASS — consider folder submit (requirements.txt + scipy).")
    elif mse_o_fix < 0.97 * mse_g_fix and ao >= ag:
        print(f"  MARGINAL: −MSE @ fixed k ({mse_o_fix/mse_g_fix:.3f}x) but adj {ao/ag:.3f}x — R_m/k trim.")
    else:
        print(f"  FAIL — keep gaussian (adj {ao/ag:.3f}x, fixed-k MSE {mse_o_fix/mse_g_fix:.3f}x).")


if __name__ == "__main__":
    main()
