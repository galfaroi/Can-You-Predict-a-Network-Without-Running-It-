"""Steps A & B: shrinkage whitening + final-layer control-variate rho².

A) Shrinkage whitening sweep: cov <- (1-α)cov + αI before eigh in whiten_fold.
   Measure estimator MSE at fixed k vs production (α=0).

B) Final-layer CV diagnostic: for each batch, compare MC final mean with
   Gaussian-closure mean from batch preactivation moments; report per-neuron ρ²
   and whether cov-prop (deterministic) can act as control across batches.

Run: python scripts/diag_variance_ab.py
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
SEEDS = list(range(15))
K = 4096
B = 24
N_TRUTH = 80_000
ALPHAS = [0.0, 0.01, 0.025, 0.05, 0.1, 0.2]


def _norm_cdf(a: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(a / math.sqrt(2.0)))


def _relu_gauss(mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    sigma = np.sqrt(np.maximum(var, 1e-30))
    alpha = mu / sigma
    pdf = np.exp(-0.5 * alpha * alpha) / math.sqrt(2.0 * math.pi)
    return mu * _norm_cdf(alpha) + sigma * pdf


def whiten_fold_shrink(x: np.ndarray, w0: np.ndarray, alpha: float) -> np.ndarray:
    n = x.shape[0] // 2
    u = x[:n]
    cov = (u.T @ u) / float(n)
    if alpha > 0.0:
        cov = (1.0 - alpha) * cov + alpha * np.eye(WIDTH, dtype=np.float64)
    w, v = np.linalg.eigh(cov)
    w = np.maximum(w, 1e-6)
    inv = (v / np.sqrt(w)) @ v.T
    return np.maximum(x @ (inv @ w0), 0.0)


def prod_forward(weights, k, rng, alpha: float):
    u = rng.standard_normal((k // 2, WIDTH), dtype=np.float32).astype(np.float64)
    x = np.vstack([u, -u])
    h = whiten_fold_shrink(x, weights[0], alpha)
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    z = h @ weights[-1]
    return np.maximum(z, 0.0)


def forward_preact(weights, x):
    h = x
    for w in weights[:-1]:
        h = np.maximum(h @ w, 0.0)
    return h @ weights[-1]


def truth_mean(weights, seed):
    rng = np.random.default_rng(seed + 7000)
    acc = np.zeros(WIDTH)
    done = 0
    while done < N_TRUTH:
        b = min(4096, N_TRUTH - done)
        x = rng.standard_normal((b, WIDTH)).astype(np.float32)
        h = x
        for w in weights[:-1]:
            h = np.maximum(h @ w, 0.0)
        acc += np.maximum(h @ weights[-1], 0.0).sum(0)
        done += b
    return acc / N_TRUTH


def load_cov_final():
    p = ROOT / "examples" / "03_covariance_propagation.py"
    spec = importlib.util.spec_from_file_location("cov", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    est = mod.Estimator()
    cache = {}

    def final_row(mlp):
        key = id(mlp)
        if key not in cache:
            pred = np.asarray(est.predict(mlp, int(2.72e11)))[-1]
            cache[key] = pred.astype(np.float64)
        return cache[key]

    return final_row


def step_a():
    print("=" * 70)
    print(f"STEP A: shrinkage whitening | k={K} seeds={len(SEEDS)} batches={B}")
    print("=" * 70)
    truths = {}
    for s in SEEDS:
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        truths[s] = (w, truth_mean(w, s))

    results = {a: [] for a in ALPHAS}
    for alpha in ALPHAS:
        for s in SEEDS:
            w, tr = truths[s]
            for b in range(B):
                est = prod_forward(w, K, np.random.default_rng(s * 999 + b), alpha).mean(0)
                results[alpha].append(float(np.mean((est - tr) ** 2)))

    base = np.mean(results[0.0])
    print(f"\n{'alpha':>6} {'mean MSE':>12} {'vs prod':>10} {'bias note':>12}")
    print("-" * 44)
    for alpha in ALPHAS:
        m = np.mean(results[alpha])
        note = ""
        if alpha > 0 and m < base:
            note = "better V?"
        elif alpha > 0 and m > base * 1.02:
            note = "biased?"
        print(f"{alpha:>6.3f} {m:>12.3e} {m/base:>9.3f}x {note:>12}")

    best_a = min(ALPHAS, key=lambda a: np.mean(results[a]))
    print(f"\nBest alpha by MSE: {best_a} ({np.mean(results[best_a])/base:.3f}x vs α=0)")


def step_b():
    print("\n" + "=" * 70)
    print(f"STEP B: final-layer CV rho² | k={K} seeds={len(SEEDS)} batches={B}")
    print("=" * 70)
    cov_final = load_cov_final()

    # Per-batch: mc final mean vs gauss-closure from batch preactiv moments
    rho_gc = []
    rho_cov = []
    bias_cov = []

    for s in SEEDS:
        mlp = build_mlp(WIDTH, DEPTH, s)
        w = [np.asarray(x, np.float64) for x in mlp.weights]
        tr = truth_mean(w, s)
        mu_cov = cov_final(mlp)

        mc_batches = []
        gc_batches = []
        for b in range(B):
            rng = np.random.default_rng(s * 500 + b)
            u = rng.standard_normal((K // 2, WIDTH)).astype(np.float32)
            x = np.vstack([u, -u]).astype(np.float64)
            xw = whiten_fold_shrink(x, w[0], 0.0)
            z = forward_preact(w, xw)
            relu = np.maximum(z, 0.0)
            mc = relu.mean(0)
            mu = z.mean(0)
            var = z.var(0)
            gc = _relu_gauss(mu, var)
            mc_batches.append(mc)
            gc_batches.append(gc)

        mc_arr = np.stack(mc_batches)  # (B, W)
        gc_arr = np.stack(gc_batches)
        # per-neuron correlation across batches
        for i in range(WIDTH):
            a = mc_arr[:, i] - mc_arr[:, i].mean()
            g = gc_arr[:, i] - gc_arr[:, i].mean()
            den = np.linalg.norm(a) * np.linalg.norm(g) + 1e-30
            rho_gc.append(float(a @ g / den))
            c = mu_cov[i] - mu_cov[i]  # constant -> skip per-batch corr with cov
        # cov-prop: correlate errors (mc - truth) with (cov - truth) across batches?
        # cov is constant; correlate mc across batches with cov constant = 0 variance
        err_mc = mc_arr - tr[None, :]
        err_cov = mu_cov - tr
        # cross-neuron: does cov error predict mc error direction?
        a = err_mc.mean(0)  # mean error per neuron over batches -> use batch-level
        # Instead: per seed scalar CV — correlate batch MC vector with GC vector
        for b in range(B):
            a = mc_arr[b] - tr
            g = gc_arr[b] - mu_cov  # deviation of closure from cov prop
            den = np.linalg.norm(a) * np.linalg.norm(g) + 1e-30
            rho_cov.append(float(a @ g / den))

        bias_cov.append(float(np.mean((mu_cov - tr) ** 2)))

    rho_gc = np.asarray(rho_gc)
    rho_cov = np.asarray(rho_cov)
    print("\nGaussian-closure control (batch preact moments -> E[ReLU|Gauss]):")
    print(f"  per-neuron ρ across batches: mean={np.mean(rho_gc):.4f}  "
          f"p25={np.percentile(rho_gc,25):.4f}  p75={np.percentile(rho_gc,75):.4f}")
    print(f"  mean ρ² = {np.mean(rho_gc**2):.4f}  "
          f"ceiling 1/(1-ρ²) @ mean ρ² = {1/(1-np.mean(rho_gc**2)+1e-12):.2f}x")

    print("\nCross-vector corr(MC-truth, GC-covprop) per batch:")
    print(f"  mean ρ = {np.mean(rho_cov):.4f}  mean ρ² = {np.mean(rho_cov**2):.4f}")

    print(f"\nCov-prop final-layer bias MSE vs truth: mean={np.mean(bias_cov):.3e}")

    # Optimal CV beta test @ seed 0
    s = 0
    mlp = build_mlp(WIDTH, DEPTH, s)
    w = [np.asarray(x, np.float64) for x in mlp.weights]
    tr = truth_mean(w, s)
    mc_list, gc_list = [], []
    for b in range(B * 4):
        rng = np.random.default_rng(b + 1)
        u = rng.standard_normal((K // 2, WIDTH)).astype(np.float32)
        x = np.vstack([u, -u]).astype(np.float64)
        xw = whiten_fold_shrink(x, w[0], 0.0)
        z = forward_preact(w, xw)
        mc_list.append(np.maximum(z, 0.0).mean(0))
        gc_list.append(_relu_gauss(z.mean(0), z.var(0)))
    mc_arr = np.stack(mc_list)
    gc_arr = np.stack(gc_list)
    mse_mc = float(np.mean((mc_arr.mean(0) - tr) ** 2))
    # CV: mc - beta*(gc - E[gc]); E[gc] ~ gc_arr.mean(0) from many batches or truth proxy
    eg = gc_arr.mean(0)
    beta = np.cov(mc_arr.ravel(), (gc_arr - eg[None, :]).ravel())[0, 1] / (
        np.var((gc_arr - eg[None, :]).ravel()) + 1e-30
    )
    cv_est = mc_arr - beta * (gc_arr - eg[None, :])
    mse_cv = float(np.mean((cv_est.mean(0) - tr) ** 2))
    print(f"\nPilot CV test seed 0 (B={B*4}, k={K}):")
    print(f"  MSE plain MC:     {mse_mc:.3e}")
    print(f"  MSE GC-CV est:    {mse_cv:.3e}  ({mse_cv/mse_mc:.3f}x)  beta={beta:.3f}")

    print("\nVerdict cues:")
    print("  A: α>0 better + unbiased check vs truth — promote shrinkage whitening")
    print("  B: mean ρ² > 0.1 and CV MSE < plain — promote final-layer GC control variate")


def main():
    step_a()
    step_b()


if __name__ == "__main__":
    main()
