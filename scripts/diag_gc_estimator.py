"""Does a 4-moment Gram-Charlier estimator beat direct MC at our real budget?

The closure CEILING study (diag_finite_width.py) showed that with the TRUE final
pre-activation moments a Gram-Charlier (4-moment) closure reaches ~3.3e-8 MSE,
10x better than our best MC (3.357e-7). But moments must be ESTIMATED from the
same samples. Skew/kurtosis are noisy, so the open question is whether the
moment route has lower MSE than the plain sample-mean of ReLU at our budget.

Method: forward one large batch per seed (reused), then split into disjoint
sub-batches of size N (our real per-MLP sample count). For each sub-batch compare
  (a) direct MC:     mean(ReLU(z))
  (b) Gaussian:      GC with sample (mu, var) only
  (c) Gram-Charlier: GC with sample (mu, var, skew, kurt)
against the high-N truth cached by diag_finite_width.py.

Run: python scripts/diag_gc_estimator.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_erf = np.vectorize(math.erf)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
SEEDS = [0, 1, 2, 3]
N_BATCH = 9800          # our real per-MLP sample budget (frac 0.155)
M_TOTAL = 480_000       # big reused forward batch -> 48 disjoint sub-batches/seed
CHUNK = 40_000

# shared Gram-Charlier grid
_XI = np.linspace(-14.0, 14.0, 6001)
_DXI = _XI[1] - _XI[0]
_PHI = np.exp(-0.5 * _XI * _XI) / math.sqrt(2.0 * math.pi)
_HE3 = _XI**3 - 3.0 * _XI
_HE4 = _XI**4 - 6.0 * _XI**2 + 3.0


def _norm_pdf(a):
    return np.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi)


def _norm_cdf(a):
    return 0.5 * (1.0 + _erf(a / math.sqrt(2.0)))


def _relu_gauss(mu, var):
    sigma = np.sqrt(np.maximum(var, 1e-30))
    alpha = mu / sigma
    return mu * _norm_cdf(alpha) + sigma * _norm_pdf(alpha)


def _relu_gc(mu, var, skew, exkurt):
    sigma = np.sqrt(np.maximum(var, 1e-30))
    alpha = mu / sigma
    corr = 1.0 + (skew[:, None] / 6.0) * _HE3[None, :] + (exkurt[:, None] / 24.0) * _HE4[None, :]
    f = _PHI[None, :] * corr
    relu = np.maximum(_XI[None, :] + alpha[:, None], 0.0)
    return sigma * (relu * f).sum(axis=1) * _DXI


def _forward_final_preact(weights, seed, m_total):
    rng = np.random.default_rng(seed + 4242)
    w_last = weights[-1]
    hidden = weights[:-1]
    width = weights[0].shape[0]
    out = np.empty((m_total, width), dtype=np.float32)
    done = 0
    while done < m_total:
        b = min(CHUNK, m_total - done)
        x = rng.standard_normal((b, width)).astype(np.float32)
        for w in hidden:
            x = np.maximum(x @ w, 0.0)
        out[done:done + b] = x @ w_last
        done += b
    return out


def _batch_moments(z):
    """Per-neuron sample (mu, var, skew, exkurt) for a (n, width) batch."""
    mu = z.mean(0)
    d = z - mu
    v = (d * d).mean(0)
    sd = np.sqrt(np.maximum(v, 1e-30))
    ds = d / sd
    skew = (ds**3).mean(0)
    exkurt = (ds**4).mean(0) - 3.0
    return mu, v, skew, exkurt


def main():
    acc = {"mc": [], "gauss": [], "gc": [], "gc_shrunk": []}
    for s in SEEDS:
        npz = ROOT / "scripts" / f"_fw_moments_seed{s}.npz"
        if not npz.exists():
            print(f"missing {npz.name}; run diag_finite_width.py first")
            return
        truth = np.load(npz)["truth"]

        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, dtype=np.float32) for w in mlp.weights]
        z_big = _forward_final_preact(weights, s, M_TOTAL).astype(np.float64)

        n_batches = M_TOTAL // N_BATCH
        for i in range(n_batches):
            z = z_big[i * N_BATCH:(i + 1) * N_BATCH]
            mc = np.maximum(z, 0.0).mean(0)
            mu, v, skew, exkurt = _batch_moments(z)
            gauss = _relu_gauss(mu, v)
            gc = _relu_gc(mu, v, skew, exkurt)
            # shrink noisy 3rd/4th sample moments toward 0 (variance control)
            lam = 0.5
            gc_s = _relu_gc(mu, v, lam * skew, lam * exkurt)

            acc["mc"].append(np.mean((mc - truth) ** 2))
            acc["gauss"].append(np.mean((gauss - truth) ** 2))
            acc["gc"].append(np.mean((gc - truth) ** 2))
            acc["gc_shrunk"].append(np.mean((gc_s - truth) ** 2))

        print(f"seed {s}: {n_batches} disjoint sub-batches of N={N_BATCH}")

    print("\n" + "=" * 64)
    print(f"Estimator MSE at N={N_BATCH} (mean over {len(acc['mc'])} sub-batches)")
    base = np.mean(acc["mc"])
    for name in ("mc", "gauss", "gc", "gc_shrunk"):
        m = np.mean(acc[name])
        print(f"  {name:11s}: {m:.3e}   ({m/base:.3f}x direct MC)")


if __name__ == "__main__":
    main()
