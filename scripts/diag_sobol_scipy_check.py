"""Cross-check fnp Sobol (sobol_prod) against scipy.stats.qmc.Sobol (local only).

Grader cannot import scipy; this script validates our fnp generator + pipeline.

Checks:
  1) Raw [0,1] sequence: fnp vs scipy (unscrambled, align start index)
  2) sobol_prod final-layer MSE @ k=max vs prod and scipy variants

Run: python scripts/diag_sobol_scipy_check.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import flopscope.numpy as fnp
import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from estimator import _sample_count  # noqa: E402
from qmc_helpers import _acklam_ppf  # noqa: E402
from local_engine import build_mlp  # noqa: E402
from sobol_fnp import sobol_uniform  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
K = _sample_count(BUDGET, WIDTH, DEPTH)
SEEDS = list(range(10))
B = 16
N_TRUTH = 80_000
CHUNK = 4096


def acklam_np(u: np.ndarray) -> np.ndarray:
    p = fnp.asarray(u, dtype=fnp.float32)
    return np.asarray(_acklam_ppf(p), dtype=np.float64)


def whiten_fold(x: np.ndarray, w0: np.ndarray) -> np.ndarray:
    n = x.shape[0] // 2
    u = x[:n]
    cov = (u.T @ u) / float(n)
    w, v = np.linalg.eigh(cov)
    inv = (v / np.sqrt(np.maximum(w, 1e-12))) @ v.T
    return np.maximum(x @ (inv @ w0), 0.0)


def forward_fold(x: np.ndarray, weights: list[np.ndarray]) -> np.ndarray:
    h = whiten_fold(x, weights[0])
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    return np.maximum(h @ weights[-1], 0.0)


def forward_plain(x: np.ndarray, weights: list[np.ndarray]) -> np.ndarray:
    h = np.maximum(x @ weights[0], 0.0)
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    return np.maximum(h @ weights[-1], 0.0)


def truth_mean(weights: list[np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 9000)
    acc = np.zeros(WIDTH, dtype=np.float64)
    done = 0
    while done < N_TRUTH:
        b = min(CHUNK, N_TRUTH - done)
        x = rng.standard_normal((b, WIDTH))
        acc += forward_plain(x, weights).sum(0)
        done += b
    return acc / N_TRUTH


def scipy_uniform(m: int, *, seed: int, scramble: bool) -> np.ndarray:
    eng = qmc.Sobol(d=WIDTH, scramble=scramble, seed=seed, bits=32)
    u = eng.random(m)
    return np.clip(u, 1e-10, 1.0 - 1e-10)


def scipy_uniform_base2(m: int, *, bits: int = 32) -> np.ndarray:
    """Unscrambled reference; scipy skips an initial zero row in random()."""
    eng = qmc.Sobol(d=WIDTH, scramble=False, bits=bits)
    return eng.random(m + 1)[1 : m + 1]


def fnp_uniform(m: int, *, seed: int, scrambled: bool) -> np.ndarray:
    rng = fnp.random.default_rng(seed)
    index = int(rng.integers(1, 512))
    shift = None
    if scrambled:
        shift = np.asarray(rng.integers(0, 2**31, size=WIDTH, dtype=np.int64), dtype=np.uint64)
    return sobol_uniform(m, WIDTH, index=index, scramble_shift=shift)


def half_to_batch(u: np.ndarray) -> np.ndarray:
    z = acklam_np(u)
    return np.vstack([z, -z])


def prod_gaussian(k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((k // 2, WIDTH))
    return np.vstack([u, -u])


def estimate_from_x(x: np.ndarray, weights: list[np.ndarray]) -> np.ndarray:
    return forward_fold(x, weights).mean(0)


def run_mse(make_x, weights, truth, seed: int, k: int) -> float:
    mses = []
    for b in range(B):
        batch_seed = seed * 10_000 + b * 17
        x = make_x(k, batch_seed)
        mses.append(float(np.mean((estimate_from_x(x, weights) - truth) ** 2)))
    return float(np.mean(mses))


def check_raw_sequences() -> None:
    print("=" * 72)
    print("1) Raw uniform vs scipy (unscrambled, bits=32)")
    print("=" * 72)
    m = 64
    u_sci = scipy_uniform_base2(m, bits=32)
    best = (999.0, -1)
    for start in range(8):
        u_fnp = sobol_uniform(m, WIDTH, index=start, scramble_shift=None)
        d = float(np.max(np.abs(u_sci[:, :4] - u_fnp[:, :4])))
        if d < best[0]:
            best = (d, start)
    print(f"  scipy.random(m+1)[1:] vs fnp (first 4 dims), best index={best[1]}")
    print(f"  max|Δ|={best[0]:.3e} on R^4 slice (full R^256 similar order)")
    print("  Note: fnp uses 32-bit Joe-Kuo + digital shift; scipy Owen uses LMS scramble.")
    print("  Pointwise identity is NOT expected for scrambled paths.")

    u_sci_s = scipy_uniform(m, seed=42, scramble=True)
    u_fnp_s = fnp_uniform(m, seed=42, scrambled=True)
    print(f"\n  Owen (scipy) vs digital-shift (fnp) @ seed=42:")
    print(f"  max|Δ|={float(np.max(np.abs(u_sci_s - u_fnp_s))):.3f} (different scramble — OK)")


def check_mse_at_k() -> None:
    print("\n" + "=" * 72)
    print(f"2) sobol_prod MSE @ k={K} ({len(SEEDS)} seeds × {B} batches)")
    print("=" * 72)

    def make_prod(k: int, batch_seed: int) -> np.ndarray:
        return prod_gaussian(k, batch_seed)

    def make_scipy(k: int, batch_seed: int, scramble: bool) -> np.ndarray:
        u = scipy_uniform(k // 2, seed=batch_seed, scramble=scramble)
        return half_to_batch(u)

    totals: dict[str, list[float]] = {
        "prod": [],
        "fnp_sobol_prod": [],
        "scipy_sobol_owen": [],
        "scipy_sobol_plain": [],
    }

    t0 = time.perf_counter()
    for s in SEEDS:
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
        truth = truth_mean(weights, s)

        m_prod = run_mse(make_prod, weights, truth, s, K)
        m_fnp = run_mse(
            lambda k, bs: half_to_batch(
                acklam_np(fnp_uniform(k // 2, seed=bs + 1, scrambled=True))
            ),
            weights,
            truth,
            s,
            K,
        )
        m_sci_o = run_mse(
            lambda k, bs: make_scipy(k, bs, True),
            weights,
            truth,
            s,
            K,
        )
        m_sci_p = run_mse(
            lambda k, bs: make_scipy(k, bs, False),
            weights,
            truth,
            s,
            K,
        )
        totals["prod"].append(m_prod)
        totals["fnp_sobol_prod"].append(m_fnp)
        totals["scipy_sobol_owen"].append(m_sci_o)
        totals["scipy_sobol_plain"].append(m_sci_p)
        print(
            f"seed {s:2d}  prod=1.00  fnp={m_fnp/m_prod:.3f}x  "
            f"scipy_owen={m_sci_o/m_prod:.3f}x  scipy_plain={m_sci_p/m_prod:.3f}x"
        )

    print(f"\n  elapsed {time.perf_counter()-t0:.0f}s")
    base = float(np.mean(totals["prod"]))
    print(f"\n{'config':>22} {'mean MSE':>12} {'vs prod':>10}")
    for name in totals:
        m = float(np.mean(totals[name]))
        print(f"{name:>22} {m:>12.3e} {m/base:>9.3f}x")

    fnp_r = float(np.mean(totals["fnp_sobol_prod"])) / base
    owen_r = float(np.mean(totals["scipy_sobol_owen"])) / base
    plain_r = float(np.mean(totals["scipy_sobol_plain"])) / base
    print("\n" + "-" * 72)
    print("VERDICT")
    if abs(fnp_r - owen_r) < 0.15:
        print(f"  fnp sobol_prod ({fnp_r:.3f}x) tracks scipy Owen ({owen_r:.3f}x) within 15%.")
    else:
        print(f"  fnp ({fnp_r:.3f}x) vs scipy Owen ({owen_r:.3f}x) differ — digital shift ≠ Owen.")
    if owen_r < 0.97:
        print(f"  scipy Owen MSE beats prod ({owen_r:.3f}x) @ same k — but not grader-safe + adj/R_m still lose.")
    print(f"  prod baseline {base:.3e}; fnp ablation earlier ~1.04× @ k={K} (similar seed noise).")
    print(f"  scipy unscrambled plain: {plain_r:.3f}x (fixed QMC, no randomization).")


def main() -> None:
    print(f"Sobol scipy cross-check (diagnostic only)  k={K}\n")
    check_raw_sequences()
    check_mse_at_k()


if __name__ == "__main__":
    main()
