"""Diagnose active-subspace stability across seeds (pilot-only, no estimator changes).

Idea from colleague:
  - Final layer appears low-rank (effective rank ~3-4).
  - If dominant output directions map to a stable low-dim input subspace,
    we can focus expensive structure there.

This script measures that first gate:
  1) Per seed, estimate output covariance eigenspectrum at final layer.
  2) Build a mean sensitivity map J_mean from input -> final output:
       J_mean ~= Π_l (W_l * p_l),  p_l = P[z_l > 0] from a pilot batch.
  3) Back-project top output PCs to input: V = J_mean @ Q_top.
  4) Orthonormalize V -> U_in (active input subspace basis).
  5) Compare U_in across seeds using principal-angle affinity and chordal distance.

If affinity is high and far above random-subspace baseline, active directions are
stable enough to justify building an active-subspace sampler next.

Run:
  python scripts/diag_active_subspace_stability.py
"""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local_engine import build_mlp  # noqa: E402

WIDTH = 256
DEPTH = 32
SEEDS = list(range(20))
N_PILOT = 4096
RANK = 4
VAR_CAPTURE = 0.95


def _forward_with_gate_probs(weights: list[np.ndarray], x: np.ndarray):
    """Return final activations, layerwise gate probabilities p_l, and J_mean."""
    h = x
    p_list: list[np.ndarray] = []
    for w in weights:
        z = h @ w
        p = (z > 0.0).mean(axis=0).astype(np.float64)
        p_list.append(p)
        h = np.maximum(z, 0.0)

    j_mean = np.eye(weights[0].shape[0], dtype=np.float64)
    for w, p in zip(weights, p_list):
        # Jacobian factor for row-vector convention: a -> relu(a @ W)
        # linearized by replacing sample gate with mean gate probs.
        j_mean = j_mean @ (w.astype(np.float64) * p[None, :])
    return h.astype(np.float64), p_list, j_mean


def _effective_rank(cov: np.ndarray) -> float:
    vals = np.linalg.eigvalsh(cov)
    vals = np.maximum(vals, 0.0)
    s = vals.sum()
    if s <= 0:
        return 0.0
    p = vals / s
    p = np.clip(p, 1e-30, 1.0)
    return float(np.exp(-(p * np.log(p)).sum()))


def _subspace_metrics(u1: np.ndarray, u2: np.ndarray):
    """Return (mean cos principal angle, fro affinity, chordal distance)."""
    sv = np.linalg.svd(u1.T @ u2, compute_uv=False)
    mean_cos = float(np.mean(sv))
    fro_aff = float(np.linalg.norm(u1.T @ u2, ord="fro") ** 2 / u1.shape[1])
    chordal = float(math.sqrt(max(u1.shape[1] - np.sum(sv * sv), 0.0)))
    return mean_cos, fro_aff, chordal


def main() -> None:
    print(
        f"Active-subspace stability | seeds={len(SEEDS)} pilot={N_PILOT} "
        f"rank={RANK} width={WIDTH} depth={DEPTH}"
    )
    print(f"variance-capture threshold for output PCs: {VAR_CAPTURE:.0%}\n")

    rng_global = np.random.default_rng(1234)
    u_in_per_seed: list[np.ndarray] = []
    eranks: list[float] = []
    r95s: list[int] = []

    for s in SEEDS:
        mlp = build_mlp(width=WIDTH, depth=DEPTH, seed=s)
        weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
        rng = np.random.default_rng(10_000 + s)
        x = rng.standard_normal((N_PILOT, WIDTH)).astype(np.float64)

        h_final, _p, j_mean = _forward_with_gate_probs(weights, x)
        h_center = h_final - h_final.mean(axis=0, keepdims=True)
        cov = (h_center.T @ h_center) / float(N_PILOT)

        er = _effective_rank(cov)
        eranks.append(er)
        vals, vecs = np.linalg.eigh(cov)
        vals = vals[::-1]
        vecs = vecs[:, ::-1]
        csum = np.cumsum(vals) / max(np.sum(vals), 1e-30)
        r95 = int(np.searchsorted(csum, VAR_CAPTURE) + 1)
        r95s.append(r95)

        q_top = vecs[:, :RANK]
        v_in = j_mean @ q_top
        # orthonormal input active basis
        u_in, _ = np.linalg.qr(v_in)
        u_in_per_seed.append(u_in[:, :RANK])

        print(
            f"seed {s:2d}: eff_rank(final)={er:5.2f} "
            f"r95={r95:3d} gate_mean={np.mean([pp.mean() for pp in _p]):.3f}"
        )

    pair_stats = []
    rand_stats = []
    for i, j in itertools.combinations(range(len(SEEDS)), 2):
        m = _subspace_metrics(u_in_per_seed[i], u_in_per_seed[j])
        pair_stats.append(m)

        # random baseline with same dimensions
        a = rng_global.standard_normal((WIDTH, RANK))
        b = rng_global.standard_normal((WIDTH, RANK))
        ua, _ = np.linalg.qr(a)
        ub, _ = np.linalg.qr(b)
        rand_stats.append(_subspace_metrics(ua[:, :RANK], ub[:, :RANK]))

    pair_arr = np.asarray(pair_stats)
    rand_arr = np.asarray(rand_stats)
    print("\n" + "=" * 72)
    print(
        f"final-layer effective rank: mean={np.mean(eranks):.2f} "
        f"p25={np.percentile(eranks,25):.2f} p75={np.percentile(eranks,75):.2f}"
    )
    print(
        f"output PCs for {VAR_CAPTURE:.0%} variance: "
        f"mean r95={np.mean(r95s):.1f}  median={np.median(r95s):.1f}"
    )
    print("\nInput active-subspace stability (seed pairs):")
    print(
        f"  mean cos(principal): {pair_arr[:,0].mean():.4f} "
        f"(random {rand_arr[:,0].mean():.4f})"
    )
    print(
        f"  Fro affinity / rank: {pair_arr[:,1].mean():.4f} "
        f"(random {rand_arr[:,1].mean():.4f})"
    )
    print(
        f"  chordal distance   : {pair_arr[:,2].mean():.4f} "
        f"(random {rand_arr[:,2].mean():.4f})"
    )

    if pair_arr[:, 1].mean() > rand_arr[:, 1].mean() + 0.10:
        print(
            "\nVerdict: active subspaces look meaningfully more aligned than random. "
            "Proceed to pilot an active-subspace sampler."
        )
    else:
        print(
            "\nVerdict: alignment is close to random across seeds. "
            "Do not invest in sampler yet."
        )


if __name__ == "__main__":
    main()
