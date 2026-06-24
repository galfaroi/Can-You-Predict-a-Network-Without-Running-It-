"""Packaged Owen Sobol grader gate (scipy + requirements.txt).

Validates:
  1. whest validate on estimator_sobol_owen.py
  2. R_m-adjusted k budget (scipy vs gaussian)
  3. Paired MSE @ each estimator's max k (10 seeds × 12 batches)
  4. adj_proxy comparison
  5. whest package preview (estimator + requirements.txt)
  6. whest run --runner subprocess (mini, 3 MLPs) prod vs owen

Run: python scripts/gate_sobol_owen_package.py
      .venv/bin/whest ...  (if whest on PATH)
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import flopscope.numpy as fnp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from estimator import _BUDGET_FRACTION, _WHITEN_FIXED_FLOPS, _cov_einsum_flops, _sample_count  # noqa: E402
from estimator_sobol_owen import _sample_count_sobol  # noqa: E402
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC, _SOBOL_SCIPY_RM_EXTRA_S, _eigh_flops  # noqa: E402
from local_engine import build_mlp  # noqa: E402
from whestbench import SetupContext  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
SEEDS = list(range(10))
B = 12
N_TRUTH = 80_000
CHUNK = 4096
WHEST = ROOT / ".venv" / "bin" / "whest"


def make_ctx() -> SetupContext:
    return SetupContext(
        width=WIDTH,
        depth=DEPTH,
        flop_budget=BUDGET,
        api_version="1.0",
    )


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH) + WIDTH * WIDTH


def fixed_flops() -> int:
    return _eigh_flops(WIDTH) + 2 * (2 * WIDTH**3)


def flops_for_k(k: int) -> int:
    return fixed_flops() + k * per_sample_flops()


def adj_proxy(mse: float, k: int, rm_pred_s: float) -> float:
    return mse * max(0.1, (flops_for_k(k) + _LAMBDA_FLOPS_PER_SEC * rm_pred_s) / BUDGET)


def load_estimator(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Estimator()


def predict_once(est, weights, seed: int) -> np.ndarray:
    from whestbench import MLP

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


def measure_predict_rm(est_path: Path, k: int, reps: int = 3) -> float:
    est = load_estimator(est_path)
    est.setup(make_ctx())
    weights = [np.asarray(w, dtype=np.float64) for w in build_mlp(WIDTH, DEPTH, 0).weights]
    for _ in range(2):
        predict_once(est, weights, 0)
    t0 = time.perf_counter()
    for i in range(reps):
        predict_once(est, weights, i)
    return (time.perf_counter() - t0) / reps


def run_whest(args: list[str]) -> subprocess.CompletedProcess:
    cmd = [str(WHEST), *args]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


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


def main() -> None:
    prod_path = ROOT / "estimator.py"
    owen_path = ROOT / "estimator_sobol_owen.py"
    req_path = ROOT / "requirements.txt"

    k_prod = _sample_count(BUDGET, WIDTH, DEPTH)
    k_owen = _sample_count_sobol(BUDGET, WIDTH, DEPTH)

    print("=" * 72)
    print("Owen Sobol packaged grader gate")
    print("=" * 72)
    print(f"Budget={BUDGET:.2e}  frac={_BUDGET_FRACTION}")
    print(f"k_prod={k_prod}  k_owen(R_m-adjusted)={k_owen}  ΔR_cfg={_SOBOL_SCIPY_RM_EXTRA_S}s")

    # --- whest validate ---
    print("\n--- whest validate ---")
    if not WHEST.is_file():
        print("  SKIP: .venv/bin/whest not found")
    else:
        v = run_whest(["validate", "--estimator", str(owen_path.relative_to(ROOT))])
        print(v.stdout[-800:] if v.stdout else "")
        if v.stderr:
            print(v.stderr[-400:])
        print(f"  exit={v.returncode} {'OK' if v.returncode == 0 else 'FAIL'}")

    # --- R_m ---
    print("\n--- predict wall-time ---")
    try:
        rm_prod = measure_predict_rm(prod_path, k_prod)
        rm_owen = measure_predict_rm(owen_path, k_owen)
        print(f"  prod predict: {rm_prod*1000:.0f} ms")
        print(f"  owen predict: {rm_owen*1000:.0f} ms  (Δ={rm_owen-rm_prod:+.3f}s)")
    except Exception as e:
        print(f"  predict timing failed: {e}")
        rm_prod = 0.29
        rm_owen = rm_prod + _SOBOL_SCIPY_RM_EXTRA_S

    # --- MSE @ each k ---
    print(f"\n--- paired MSE ({len(SEEDS)} seeds × {B} batches) ---")
    print("  (running prod…)")
    mse_prod = paired_mse(prod_path)
    print("  (running owen…)")
    mse_owen = paired_mse(owen_path)
    mp, mo = float(np.mean(mse_prod)), float(np.mean(mse_owen))
    ap = adj_proxy(mp, k_prod, rm_prod)
    ao = adj_proxy(mo, k_owen, rm_owen)
    print(f"  prod: MSE={mp:.3e}  adj={ap:.3e}")
    print(f"  owen: MSE={mo:.3e}  adj={ao:.3e}  (MSE ratio {mo/mp:.3f}x, adj {ao/ap:.3f}x)")

    # --- package (folder mode: grader entry must be estimator.py) ---
    print("\n--- whest package preview (folder mode, prod layout) ---")
    if WHEST.is_file():
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "sub.tar.gz"
            pkg = run_whest(
                [
                    "package",
                    "--estimator",
                    ".",
                    "--output",
                    str(out),
                    "--yes",
                ]
            )
            if pkg.returncode == 0 and out.is_file():
                with tarfile.open(out) as tf:
                    names = tf.getnames()
                print(f"  archive members ({len(names)}): {names[:12]}{'…' if len(names) > 12 else ''}")
                print("  Owen A/B: swap estimator.py to scipy path + add requirements.txt in folder.")
            else:
                print(pkg.stderr or pkg.stdout)
    else:
        print("  would ship folder: estimator.py, requirements.txt, …")

    # --- subprocess mini run ---
    print("\n--- whest run subprocess mini (3 MLPs) ---")
    if WHEST.is_file():
        for label, rel in [("prod", "estimator.py"), ("owen", "estimator_sobol_owen.py")]:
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
            tail = (r.stdout or r.stderr or "")[-600:]
            print(f"  {label}: exit={r.returncode}")
            for line in tail.splitlines():
                if "adjusted" in line.lower() or "score" in line.lower() or "error" in line.lower():
                    print(f"    {line}")
    else:
        print("  SKIP")

    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    if ao < 0.97 * ap:
        print(f"  PASS adj gate: owen adj {ao/ap:.3f}x vs prod — consider grader submit.")
    elif mo < 0.97 * mp and ao <= ap:
        print(f"  MARGINAL: MSE {mo/mp:.3f}x but adj {ao/ap:.3f}x — R_m eats gain.")
    else:
        print(f"  FAIL: adj {ao/ap:.3f}x — keep prod gaussian.")
    print("  Owen A/B submit: folder package with scipy in requirements.txt + estimator.py on scipy path.")


if __name__ == "__main__":
    main()
