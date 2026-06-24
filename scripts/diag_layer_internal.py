"""Per-layer internal batch stats vs final-layer MC error (offline analysis).

Production forward already passes through L0..L30; this script records cheap
batch statistics at each hidden layer during the *same* antithetic whitened MC
path (no extra sampling, no extra matmuls beyond prod).

Goal: find whether spikes in internal variance / activation mass at e.g. L20
correlate with worse final-layer MSE across MLP seeds — a gate before any
layer-conditional or stratified sampler lands in estimator.py.

Run: python scripts/diag_layer_internal.py
     python scripts/diag_layer_internal.py --seeds 30 --batches 4
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import flopscope.numpy as fnp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from estimator import (  # noqa: E402
    _sample_count,
    _sample_inputs,
    _whiten_fold,
)
from local_engine import build_mlp, monte_carlo_layer_means  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
N_TRUTH = 80_000
CHUNK = 4096
FOCUS_LAYERS = (0, 8, 12, 16, 20, 24, 28, 30, 31)


@dataclass(frozen=True)
class LayerBatchStats:
    layer: int
    mean_act: float
    var_act: float
    var_per_neuron: float
    frac_active: float
    mean_sample_norm_sq: float
    p95_sample_norm_sq: float
    max_abs: float


def _record_layer(h: fnp.ndarray, layer: int) -> LayerBatchStats:
    a = np.asarray(h, dtype=np.float64)
    norms = np.sum(a * a, axis=1)
    return LayerBatchStats(
        layer=layer,
        mean_act=float(a.mean()),
        var_act=float(a.var()),
        var_per_neuron=float(a.var(axis=0).mean()),
        frac_active=float((a > 0).mean()),
        mean_sample_norm_sq=float(norms.mean()),
        p95_sample_norm_sq=float(np.quantile(norms, 0.95)),
        max_abs=float(a.max()),
    )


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


def prod_forward_with_stats(
    weights: list[np.ndarray],
    *,
    k: int,
    seed: int,
) -> tuple[np.ndarray, list[LayerBatchStats], float, float]:
    """Mirror prod MC path; return final estimate + per-layer batch stats."""
    rng = fnp.random.default_rng(seed)
    w_fnp = [fnp.asarray(w, dtype=fnp.float32) for w in weights]
    x = _sample_inputs(rng, k, WIDTH)
    h = _whiten_fold(x, w_fnp[0])
    stats: list[LayerBatchStats] = [_record_layer(h, 0)]

    for li, w in enumerate(w_fnp[1:-1], start=1):
        h = fnp.maximum(h @ w, 0.0)
        stats.append(_record_layer(h, li))

    z = np.asarray(h @ w_fnp[-1], dtype=np.float64)
    final_preact_var = float(z.var())
    post = np.maximum(z, 0.0)
    est = post.mean(0)
    mc_se = float(post.std(0).mean() / np.sqrt(k))
    stats.append(
        LayerBatchStats(
            layer=DEPTH - 1,
            mean_act=float(post.mean()),
            var_act=float(post.var()),
            var_per_neuron=float(post.var(axis=0).mean()),
            frac_active=float((post > 0).mean()),
            mean_sample_norm_sq=float(np.sum(post * post, axis=1).mean()),
            p95_sample_norm_sq=float(np.quantile(np.sum(post * post, axis=1), 0.95)),
            max_abs=float(post.max()),
        )
    )
    return est, stats, final_preact_var, mc_se


def layer_mean_mse_if_returned(
    weights: list[np.ndarray], k: int, seed: int, truth_layers: np.ndarray
) -> np.ndarray:
    """Per-layer MSE if we returned running means (same forward, extra means only)."""
    rng = fnp.random.default_rng(seed)
    w_fnp = [fnp.asarray(w, dtype=fnp.float32) for w in weights]
    x = _sample_inputs(rng, k, WIDTH)
    h = _whiten_fold(x, w_fnp[0])
    rows = [np.asarray(fnp.mean(h, axis=0), dtype=np.float64)]
    for w in w_fnp[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
        rows.append(np.asarray(fnp.mean(h, axis=0), dtype=np.float64))
    z = h @ w_fnp[-1]
    rows.append(np.asarray(fnp.mean(fnp.maximum(z, 0.0), axis=0), dtype=np.float64))
    pred = np.stack(rows, axis=0)
    return np.mean((pred - truth_layers) ** 2, axis=1)


def var_growth(stats: list[LayerBatchStats]) -> np.ndarray:
    v = np.array([s.var_per_neuron for s in stats], dtype=np.float64)
    prev = np.maximum(v[:-1], 1e-30)
    growth = v[1:] / prev
    return growth


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean()
    y = y - y.mean()
    den = np.linalg.norm(x) * np.linalg.norm(y) + 1e-30
    return float(x @ y / den)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20, help="base MLP seeds 0..N-1")
    parser.add_argument("--batches", type=int, default=1, help="MC batches per seed (mlp seeds)")
    args = parser.parse_args()

    k = _sample_count(BUDGET, WIDTH, DEPTH)
    print(f"Layer-internal diagnostic | k={k} (prod budget) width={WIDTH} depth={DEPTH}")
    print(f"seeds={args.seeds} batches={args.batches} truth_N={N_TRUTH}\n")

    rows: list[dict[str, float | int]] = []
    per_layer_mse_acc: list[np.ndarray] = []

    for s in range(args.seeds):
        weights = [np.asarray(w, dtype=np.float64) for w in build_mlp(WIDTH, DEPTH, s).weights]
        truth_final = truth_final_mean(weights, s)
        truth_layers = np.asarray(
            monte_carlo_layer_means(build_mlp(WIDTH, DEPTH, s), min(N_TRUTH, 20_000), seed=s + 5000),
            dtype=np.float64,
        )

        for b in range(args.batches):
            mlp_seed = s * 10_000 + b * 17
            est, stats, preact_var, mc_se = prod_forward_with_stats(weights, k=k, seed=mlp_seed)
            mse_final = float(np.mean((est - truth_final) ** 2))
            pl_mse = layer_mean_mse_if_returned(weights, k, mlp_seed, truth_layers)
            per_layer_mse_acc.append(pl_mse)
            growth = var_growth(stats)

            row: dict[str, float | int] = {
                "seed": s,
                "batch": b,
                "mse_final": mse_final,
                "mc_se_mean": mc_se,
                "preact_var": preact_var,
            }
            for li in FOCUS_LAYERS:
                if li < len(stats):
                    st = stats[li]
                    row[f"L{li:02d}_var"] = st.var_per_neuron
                    row[f"L{li:02d}_norm"] = st.mean_sample_norm_sq
                    row[f"L{li:02d}_active"] = st.frac_active
            for li in (12, 20):
                if li < len(growth):
                    row[f"growth_L{li-1:02d}_L{li:02d}"] = growth[li - 1]
            rows.append(row)

    n = len(rows)
    mse = np.array([r["mse_final"] for r in rows], dtype=np.float64)
    log_mse = np.log10(np.maximum(mse, 1e-30))

    print("=== Does internal L20 signal predict final MSE? (Pearson r) ===")
    predictors = [
        "L20_var",
        "L20_norm",
        "L20_active",
        "growth_L19_L20",
        "L12_var",
        "growth_L11_L12",
        "preact_var",
        "mc_se_mean",
    ]
    print(f"{'predictor':>18} {'r vs mse':>10} {'r vs log10(mse)':>16}")
    print("-" * 48)
    for name in predictors:
        if name not in rows[0]:
            continue
        x = np.array([r[name] for r in rows], dtype=np.float64)
        print(f"{name:>18} {pearson(x, mse):>10.3f} {pearson(x, log_mse):>16.3f}")

    print(f"\n=== Per-layer mean MSE if returned (avg over {n} runs, vs MC truth) ===")
    pl_mean = np.mean(np.stack(per_layer_mse_acc, axis=0), axis=0)
    print(f"{'layer':>6} {'mean MSE':>12} {'vs L31':>10}")
    print("-" * 32)
    ref = pl_mean[-1]
    for li in FOCUS_LAYERS:
        if li < len(pl_mean):
            ratio = pl_mean[li] / max(ref, 1e-30)
            print(f"L{li:02d}   {pl_mean[li]:12.3e} {ratio:10.2f}x")

    # Spike layers: largest step-to-step var growth (median over runs)
    all_growth = []
    for s in range(args.seeds):
        weights = [np.asarray(w, dtype=np.float64) for w in build_mlp(WIDTH, DEPTH, s).weights]
        _, stats, _, _ = prod_forward_with_stats(weights, k=k, seed=s * 10_000)
        all_growth.append(var_growth(stats))
    med_growth = np.median(np.stack(all_growth, axis=0), axis=0)
    top = np.argsort(med_growth)[-5:][::-1]
    print("\n=== Median var step-growth (var_per_neuron) — top 5 spikes ===")
    for idx in top:
        print(f"  L{idx:02d}→L{idx+1:02d}: {med_growth[idx]:.3f}x")

    # Outlier MLPs: worst 3 final MSE
    order = np.argsort(mse)[::-1]
    print(f"\n=== Worst 3 runs (of {n}) — internal L20 vs best quartile ===")
    q25 = np.quantile(mse, 0.25)
    good = mse <= q25
    bad_idx = order[:3]
    for key in ("L20_var", "L20_norm", "growth_L19_L20"):
        if key not in rows[0]:
            continue
        vals = np.array([rows[i][key] for i in bad_idx], dtype=np.float64)
        good_med = float(np.median([rows[i][key] for i in range(n) if good[i]]))
        print(f"  {key}: worst3 mean={vals.mean():.4e}  good-q25 median={good_med:.4e}")

    print("\n--- Interpretation ---")
    print("• |r| < 0.3 on L20_* → internal L20 spike does NOT predict final MSE across MLPs.")
    print("• High per-layer mean MSE at L0-L30 with low L31 → artifact if you returned zeros.")
    print("• Use growth spikes to locate where batch variance jumps (research / covprop only).")
    print("• Next gate if |r|>0.5: stratified antithetic by L20 norm quantiles @ fixed k.")


if __name__ == "__main__":
    main()
