"""Diagnostic: Δ = MC_truth − CovProp per layer/neuron/seed.

Tests colleague hypothesis: if Δ is stable across seeds, bias correction may beat
more MC variance reduction.

Run: uv run python scripts/diag_mc_minus_covprop.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import flopscope.numpy as fnp
import numpy as np

from local_engine import build_mlp, monte_carlo_layer_means

B = 272_000_000_000
WIDTH, DEPTH = 256, 32
SEEDS = list(range(20))
MC_N = 100_000


def load_cov_estimator():
    p = ROOT / "examples" / "03_covariance_propagation.py"
    spec = importlib.util.spec_from_file_location("cov", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Estimator()


def load_mean_estimator():
    p = ROOT / "examples" / "02_mean_propagation.py"
    spec = importlib.util.spec_from_file_location("mean", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Estimator()


def per_layer_mse(pred: fnp.ndarray, truth: fnp.ndarray) -> np.ndarray:
    return np.mean((np.asarray(pred) - np.asarray(truth)) ** 2, axis=1)


def main() -> None:
    cov_est = load_cov_estimator()
    mean_est = load_mean_estimator()

    cov_preds = []
    mean_preds = []
    truths = []
    deltas_cov = []
    deltas_mean = []

    for s in SEEDS:
        mlp = build_mlp(WIDTH, DEPTH, s)
        truth = monte_carlo_layer_means(mlp, MC_N, seed=s + 999)
        cov_p = cov_est.predict(mlp, B)
        mean_p = mean_est.predict(mlp, B)
        truths.append(np.asarray(truth))
        cov_preds.append(np.asarray(cov_p))
        mean_preds.append(np.asarray(mean_p))
        deltas_cov.append(np.asarray(truth) - np.asarray(cov_p))
        deltas_mean.append(np.asarray(truth) - np.asarray(mean_p))

    truths = np.stack(truths)  # (S, L, W)
    deltas_cov = np.stack(deltas_cov)
    deltas_mean = np.stack(deltas_mean)

    cov_mse = np.mean([per_layer_mse(cov_preds[i], truths[i]) for i in range(len(SEEDS))], axis=0)
    mean_mse = np.mean([per_layer_mse(mean_preds[i], truths[i]) for i in range(len(SEEDS))], axis=0)

    print(f"MC truth N={MC_N}, seeds={len(SEEDS)}, depth={DEPTH}, width={WIDTH}\n")
    print("=== Per-layer MSE: CovProp vs MeanProp vs MC truth ===")
    print(f"{'layer':>6} {'cov MSE':>12} {'mean MSE':>12} {'|Δ_cov| mean':>14} {'std(Δ) seed':>12}")
    print("-" * 62)
    for li in [0, 1, 2, 4, 8, 16, 24, 30, 31]:
        d = deltas_cov[:, li, :]
        print(
            f"L{li:02d}   {cov_mse[li]:12.3e} {mean_mse[li]:12.3e} "
            f"{np.mean(np.abs(d)):14.3e} {np.std(d.mean(axis=1)):12.3e}"
        )

    final_d = deltas_cov[:, -1, :]
    print(f"\n=== Final layer (L31): bias structure ===")
    print(f"mean(Δ) over all seeds×neurons: {final_d.mean():+.3e}")
    print(f"std(Δ) per-neuron across seeds:  mean={np.mean(np.std(final_d, axis=0)):.3e}")
    print(f"std(Δ) per-seed (vector mean):   mean={np.mean(np.std(final_d, axis=1)):.3e}")

    # Stability: correlation of Δ vectors between seed pairs
    corrs = []
    for i in range(len(SEEDS)):
        for j in range(i + 1, len(SEEDS)):
            a = final_d[i] - final_d[i].mean()
            b = final_d[j] - final_d[j].mean()
            den = np.linalg.norm(a) * np.linalg.norm(b) + 1e-12
            corrs.append(float(a @ b / den))
    print(f"Pairwise corr(Δ_seed_i, Δ_seed_j) @ L31: mean={np.mean(corrs):.4f}, p90={np.quantile(corrs, 0.9):.4f}")

    # Can we predict Δ from depth-only constant? (global bias)
    global_bias = final_d.mean(axis=0)  # mean over seeds per neuron
    mse_global_correct = np.mean((final_d - global_bias[None, :]) ** 2)
    mse_raw = np.mean(final_d ** 2)
    print(f"\nOracle bias correction (mean Δ per neuron over seeds):")
    print(f"  MSE(Δ) raw:           {mse_raw:.3e}")
    print(f"  MSE(Δ - E_seed[Δ_n]): {mse_global_correct:.3e}  ({100*mse_global_correct/mse_raw:.1f}% of raw)")

    # Predict Δ from cov prediction magnitude / layer index (linear regression sanity)
    X = []
    y = []
    for i, s in enumerate(SEEDS):
        cov_final = cov_preds[i][-1]
        X.append([1.0, float(np.mean(cov_final)), float(np.std(cov_final)), float(np.max(cov_final))])
        y.append(float(final_d[i].mean()))
    X = np.array(X)
    y = np.array(y)
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    r2 = 1 - np.sum((y - pred) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12)
    print(f"\nLinear predict mean(Δ) from cov stats: R²={r2:.4f} (needs R²≈1 for cross-seed correction)")

    # Control variate ceiling @ final layer (per-sample, one seed)
    print(f"\n=== Control variate ρ² @ L31 (K=20000, seed=0) ===")
    mlp = build_mlp(WIDTH, DEPTH, 0)
    weights = [np.asarray(w) for w in mlp.weights]
    rng = np.random.default_rng(0)
    K = 20_000
    x = rng.standard_normal((K, WIDTH)).astype(np.float32)

    def fwd(x):
        for w in weights:
            x = np.maximum(x @ w, 0.0)
        return x

    def lin(x):
        for w in weights:
            x = x @ w
        return x

    def shallow_k(x, k):
        for i, w in enumerate(weights):
            x = x @ w
            if i < k:
                x = np.maximum(x, 0.0)
        return x

    f = fwd(x)
    for name, gfn in [
        ("linear (E=0 exact)", lin),
        ("mean prop final (scalar g)", lambda x: np.full_like(f, float(mean_preds[0][-1].mean()))),
        ("cov prop final (scalar g)", lambda x: np.full_like(f, float(cov_preds[0][-1].mean()))),
        ("first-1-relu + linear", lambda x: shallow_k(x, 1)),
        ("first-8-relu + linear", lambda x: shallow_k(x, 8)),
        ("first-30-relu + linear", lambda x: shallow_k(x, 30)),
    ]:
        g = gfn(x)
        if g.ndim == 0 or (g.shape == () if hasattr(g, 'shape') else False):
            continue
        fc = f - f.mean(0)
        gc = g - g.mean(0) if np.ndim(g) > 0 else g
        num = (fc * gc).mean(0)
        den = np.sqrt((fc**2).mean(0) * (gc**2).mean(0)) + 1e-12
        r2v = (num / den) ** 2
        print(f"  {name:<28} mean ρ²={np.mean(r2v):.4f}  ceiling={1/(1-np.mean(r2v)):.2f}")

    print("\n=== Verdict cues ===")
    print("- High pairwise corr(Δ) + low residual after oracle correction → bias correction viable")
    print("- ρ²≈0 for E[g] known → control variates dead at this depth")
    print("- Oracle neuron bias leaves large residual → Δ is seed-specific noise, not fixable")


if __name__ == "__main__":
    main()
