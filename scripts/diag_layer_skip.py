"""Layer-skipping / multigrid-coarsening diagnostic.

User intuition (PDE adaptive mesh): instead of forwarding through all 32 layers,
can we use a CHEAPER coarse network (skip layers) and spend the saved FLOPs on
more samples? Two regimes:

  - Biased: coarse net replaces fine net  -> need bias^2 < variance gain.
  - MLMC (unbiased): E[f] = E[g_coarse] + E[f - g_coarse]; helps only if the
    coarse net is cheap AND highly correlated with the fine net (low Var(f-g)).

Both hinge on one measurement: for a coarse network that uses only the first m
hidden layers and then jumps straight to the final weight, how correlated is its
final output with the true full-depth output, and how big is the bias?

coarse_m(u) = ReLU( a^(m)(u) @ W_last )   uses hidden layers 0..m, skips m+1..last-1
full(u)     = ReLU( a^(L-2)(u) @ W_last )

We get every coarse_m from a SINGLE full forward by caching activations.

Run: python scripts/diag_layer_skip.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
SEEDS = [0, 1, 2, 3]
N = 40_000


def _per_neuron_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson corr per column (neuron) across samples."""
    am = a - a.mean(0)
    bm = b - b.mean(0)
    num = (am * bm).sum(0)
    den = np.sqrt((am * am).sum(0) * (bm * bm).sum(0)) + 1e-30
    return num / den


def main():
    print(f"Layer-skip diagnostic | N={N:,}, depth={DEPTH}, width={WIDTH}")
    print("coarse_m uses hidden layers 0..m then jumps to final weight (skips m+1..L-2)\n")

    n_hidden = DEPTH - 1  # hidden layers produce a^(0..n_hidden-1)
    # probe a range of coarse depths (how many hidden layers kept)
    probes = [1, 2, 4, 8, 16, 24, 28, 30, n_hidden]
    probes = sorted(set(p for p in probes if p <= n_hidden))

    agg_corr = {p: [] for p in probes}
    agg_bias = {p: [] for p in probes}
    agg_vargain = {p: [] for p in probes}  # Var(f-g)/Var(f): MLMC correction variance ratio

    for s in SEEDS:
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, dtype=np.float32) for w in mlp.weights]
        w_last = weights[-1]
        hidden = weights[:-1]

        rng = np.random.default_rng(s + 77)
        x = rng.standard_normal((N, WIDTH)).astype(np.float32)

        # cache hidden activations a^(0..n_hidden-1)
        acts = []
        h = x
        for w in hidden:
            h = np.maximum(h @ w, 0.0)
            acts.append(h)

        full = np.maximum(acts[-1] @ w_last, 0.0).astype(np.float64)  # (N, width)
        full_mean = full.mean(0)
        var_f = full.var(0)

        for p in probes:
            # keep hidden layers 0..p-1  (i.e. p hidden layers) then final weight
            a = acts[p - 1]
            coarse = np.maximum(a @ w_last, 0.0).astype(np.float64)
            corr = _per_neuron_corr(coarse, full)
            bias = coarse.mean(0) - full_mean
            diff_var = (full - coarse).var(0)
            agg_corr[p].append(float(np.mean(corr)))
            agg_bias[p].append(float(np.mean(bias**2)))
            agg_vargain[p].append(float(np.mean(diff_var) / (np.mean(var_f) + 1e-30)))

    print(f"{'keep':>5} {'skip':>5} {'cost%':>6} {'corr(coarse,full)':>18} "
          f"{'bias^2(mean)':>14} {'Var(f-g)/Var(f)':>16}")
    print("-" * 70)
    for p in probes:
        skipped = n_hidden - p
        cost_frac = (p + 1) / DEPTH  # matmuls used / full
        c = np.mean(agg_corr[p])
        b = np.mean(agg_bias[p])
        vg = np.mean(agg_vargain[p])
        tag = "  <- full net" if p == n_hidden else ""
        print(f"{p:>5} {skipped:>5} {cost_frac:>5.0%} {c:>18.4f} {b:>14.3e} {vg:>16.3f}{tag}")

    print("\nMLMC reading: a level helps only if Var(f-g)/Var(f) << cost saved.")
    print("If corr collapses toward 0 after skipping a few layers, coarse surrogates are dead.")


if __name__ == "__main__":
    main()
