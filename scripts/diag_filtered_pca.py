"""Filtered PCA (CKM22) vs production whitening for final-layer mean estimation.

Lecture reference: CS224 F24 scribe lec10 / Chen-Klivans-Meka FOCS 2022.
Builds M_h = E[h(F(x)) · (xx^T - I)] with h(z) = 1[|z| >= τ] and tests whether
top eigenvectors of M_h yield lower-variance MC for E[ReLU(z_L)] than global
whitening.

Estimators (paired batches, same k):
  prod              antithetic + fold-whiten @ W0 (production numpy path)
  plain_pca         top-r eigs of E[xx^T - I] only (Attempt 1 / no filter)
  fpca_pilot        top-r eigs of M_h from small pilot; active antithetic in U
  fpca_pilot_whiten fpca_pilot + global whiten before fold
  fpca_oracle       top-r eigs of M_h from large oracle batch
  fpca_oracle_aware antithetic on U + whiten orthogonal complement only

Also reports affinity(filtered basis, first-layer weight span) and
affinity(filtered, Jacobian active basis).

Run: python scripts/diag_filtered_pca.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from local_engine import build_mlp  # noqa: E402

WIDTH = 256
DEPTH = 32
R = 4
SEEDS = list(range(10))
K = 4096
B = 28
N_ORACLE = 4096
N_PILOT = 512
N_TRUTH = 100_000
CHUNK = 4096
J_STRIDE = 4


def whiten_fold(x: np.ndarray, w0: np.ndarray) -> np.ndarray:
    n = x.shape[0] // 2
    u = x[:n]
    cov = (u.T @ u) / float(n)
    w, v = np.linalg.eigh(cov)
    inv = (v / np.sqrt(np.maximum(w, 1e-12))) @ v.T
    return np.maximum(x @ (inv @ w0), 0.0)


def forward_relu(weights: list[np.ndarray], x: np.ndarray) -> np.ndarray:
    h = x
    for w in weights[:-1]:
        h = np.maximum(h @ w, 0.0)
    return np.maximum(h @ weights[-1], 0.0)


def forward_preact(weights: list[np.ndarray], x: np.ndarray) -> np.ndarray:
    h = x
    for w in weights[:-1]:
        h = np.maximum(h @ w, 0.0)
    return h @ weights[-1]


def scalar_f(weights: list[np.ndarray], x: np.ndarray) -> np.ndarray:
    """Scalar network functional F(x) for the filter (CKM22 uses scalar F)."""
    z = forward_preact(weights, x)
    if x.ndim == 1:
        return float(np.linalg.norm(z))
    return np.linalg.norm(z, axis=1)


def build_Mh(x: np.ndarray, f: np.ndarray, tau: float) -> np.ndarray:
    """Empirical M_h = (1/n) Σ_i h_i (x_i x_i^T - I), h_i = 1[|f_i| >= τ]."""
    n, d = x.shape
    h = (np.abs(f) >= tau).astype(np.float64)
    acc = np.zeros((d, d), dtype=np.float64)
    for i in range(n):
        if h[i] <= 0.0:
            continue
        acc += h[i] * (np.outer(x[i], x[i]) - np.eye(d))
    return acc / float(n)


def build_plain_M(x: np.ndarray) -> np.ndarray:
    """Attempt 1: E[xx^T - I] without filter."""
    n, d = x.shape
    acc = np.zeros((d, d), dtype=np.float64)
    for i in range(n):
        acc += np.outer(x[i], x[i]) - np.eye(d)
    return acc / float(n)


def top_r_eigenvectors(m: np.ndarray, r: int) -> np.ndarray:
    w, v = np.linalg.eigh(m)
    order = np.argsort(w)[::-1]
    q, _ = np.linalg.qr(v[:, order[: max(r, 1)]])
    return q[:, :r]


def choose_tau(f: np.ndarray) -> float:
    """Adaptive τ: median |F(x)| on pilot (paper uses Λ√d; unknown Λ)."""
    return float(np.percentile(np.abs(f), 50.0))


def complete_basis(u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(np.c_[u, rng.standard_normal((WIDTH, WIDTH - R))])
    return q


def prod_batch(rng: np.random.Generator, k: int) -> np.ndarray:
    u = rng.standard_normal((k // 2, WIDTH))
    return np.vstack([u, -u])


def whiten_global(x: np.ndarray) -> np.ndarray:
    xc = x - x.mean(0, keepdims=True)
    cov = (xc.T @ xc) / x.shape[0]
    w, v = np.linalg.eigh(cov)
    inv = (v / np.sqrt(np.maximum(w, 1e-12))) @ v.T
    return xc @ inv


def active_antithetic_batch(
    rng: np.random.Generator, k: int, u: np.ndarray
) -> np.ndarray:
    v = complete_basis(u, rng)[:, R:]
    m = k // 2
    a = rng.standard_normal((m, R))
    b = rng.standard_normal((m, WIDTH - R))
    top = a @ u.T + b @ v.T
    bot = (-a) @ u.T + b @ v.T
    return np.vstack([top, bot])


def active_aware_batch(rng: np.random.Generator, k: int, u: np.ndarray) -> np.ndarray:
    q = complete_basis(u, rng)
    x = active_antithetic_batch(rng, k, u) @ q
    xc = x - x.mean(0, keepdims=True)
    perp = xc[:, R:]
    cov = (perp.T @ perp) / x.shape[0]
    w, v = np.linalg.eigh(cov)
    inv = (v / np.sqrt(np.maximum(w, 1e-12))) @ v.T
    xc[:, R:] = perp @ inv
    return xc @ q.T


def forward_gates(weights: list[np.ndarray], x: np.ndarray):
    h = x
    gates: list[np.ndarray] = []
    for w in weights[:-1]:
        z = h @ w
        gates.append(z > 0.0)
        h = np.maximum(z, 0.0)
    return np.maximum(h @ weights[-1], 0.0), gates


def jacobian_row(weights: list[np.ndarray], gates: list[np.ndarray]) -> np.ndarray:
    j = weights[-1].T
    for w, g in zip(reversed(weights[:-1]), reversed(gates)):
        j = (w * g) @ j
    return j


def jacobian_basis(weights: list[np.ndarray], x: np.ndarray, stride: int) -> np.ndarray:
    acc = np.zeros((WIDTH, WIDTH), dtype=np.float64)
    n = 0
    for xi in x[::stride]:
        _, gates = forward_gates(weights, xi[None, :])
        j = jacobian_row(weights, gates)
        acc += j.T @ j
        n += 1
    m = acc / max(n, 1)
    return np.linalg.eigh(m)[1][:, ::-1][:, :R]


def w0_span_basis(w0: np.ndarray) -> np.ndarray:
    """CKM22 'relevant subspace' = span(rows of W0)."""
    q, _ = np.linalg.qr(w0.T)
    return q[:, :R]


def subspace_affinity(u1: np.ndarray, u2: np.ndarray) -> float:
    return float(np.mean(np.linalg.svd(u1.T @ u2, compute_uv=False)))


def truth_mean(weights: list[np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 9000)
    acc = np.zeros(WIDTH, dtype=np.float64)
    done = 0
    while done < N_TRUTH:
        b = min(CHUNK, N_TRUTH - done)
        x = rng.standard_normal((b, WIDTH))
        acc += forward_relu(weights, x).sum(0)
        done += b
    return acc / N_TRUTH


def fpca_basis(
    weights: list[np.ndarray], x: np.ndarray, *, filtered: bool, tau: float | None
) -> tuple[np.ndarray, float, float]:
    f = scalar_f(weights, x)
    t = choose_tau(f) if tau is None else tau
    m = build_Mh(x, f, t) if filtered else build_plain_M(x)
    spec = float(np.max(np.linalg.eigvalsh(m)))
    return top_r_eigenvectors(m, R), t, spec


def estimate_from_x(weights: list[np.ndarray], x: np.ndarray) -> np.ndarray:
    h = whiten_fold(x, weights[0])
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    z = h @ weights[-1]
    return np.maximum(z, 0.0).mean(0)


def run_batches(
    name: str,
    weights: list[np.ndarray],
    truth: np.ndarray,
    u_pilot: np.ndarray,
    u_oracle: np.ndarray,
    seed: int,
) -> float:
    mses = []
    tag = hash(name) % 997
    for b in range(B):
        rng = np.random.default_rng(seed * 10_000 + b * 17 + tag)
        if name == "prod":
            x = prod_batch(rng, K)
        elif name == "plain_pca":
            x = active_antithetic_batch(rng, K, u_pilot)
        elif name == "fpca_pilot":
            x = active_antithetic_batch(rng, K, u_pilot)
        elif name == "fpca_pilot_whiten":
            x = whiten_global(active_antithetic_batch(rng, K, u_pilot))
        elif name == "fpca_oracle":
            x = active_antithetic_batch(rng, K, u_oracle)
        elif name == "fpca_oracle_aware":
            x = active_aware_batch(rng, K, u_oracle)
        else:
            raise ValueError(name)
        est = estimate_from_x(weights, x)
        mses.append(float(np.mean((est - truth) ** 2)))
    return float(np.mean(mses))


def main() -> None:
    names = [
        "prod",
        "plain_pca",
        "fpca_pilot",
        "fpca_pilot_whiten",
        "fpca_oracle",
        "fpca_oracle_aware",
    ]
    totals = {n: [] for n in names}
    aff_w0_pilot, aff_w0_oracle = [], []
    aff_jac_pilot, aff_jac_oracle = [], []
    filter_frac_pilot, filter_frac_oracle = [], []
    tau_pilot, tau_oracle = [], []

    print(
        f"Filtered PCA diagnostic | seeds={len(SEEDS)} k={K} batches={B} rank={R}\n"
        f"pilot={N_PILOT} oracle={N_ORACLE}  F(x)=||z_L||_2  h=1[|F|>=τ]\n"
    )

    for s in SEEDS:
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
        truth = truth_mean(weights, s)

        rng_p = np.random.default_rng(s + 6000)
        rng_o = np.random.default_rng(s + 7000)
        x_pilot = rng_p.standard_normal((N_PILOT, WIDTH))
        x_oracle = rng_o.standard_normal((N_ORACLE, WIDTH))

        u_plain, _, _ = fpca_basis(weights, x_pilot, filtered=False, tau=0.0)
        u_pilot, tp, sp = fpca_basis(weights, x_pilot, filtered=True, tau=None)
        u_oracle, to, so = fpca_basis(weights, x_oracle, filtered=True, tau=None)

        w0_u = w0_span_basis(weights[0])
        jac_u = jacobian_basis(weights, x_oracle, J_STRIDE)

        aff_w0_pilot.append(subspace_affinity(u_pilot, w0_u))
        aff_w0_oracle.append(subspace_affinity(u_oracle, w0_u))
        aff_jac_pilot.append(subspace_affinity(u_pilot, jac_u))
        aff_jac_oracle.append(subspace_affinity(u_oracle, jac_u))

        fp = scalar_f(weights, x_pilot)
        fo = scalar_f(weights, x_oracle)
        filter_frac_pilot.append(float(np.mean(np.abs(fp) >= tp)))
        filter_frac_oracle.append(float(np.mean(np.abs(fo) >= to)))
        tau_pilot.append(tp)
        tau_oracle.append(to)

        row = {}
        for n in names:
            u_p = u_plain if n == "plain_pca" else u_pilot
            m = run_batches(n, weights, truth, u_p, u_oracle, s)
            totals[n].append(m)
            row[n] = m
        base = row["prod"]
        print(
            f"seed {s:2d}  τ_p={tp:.2f} filter={filter_frac_pilot[-1]:.2f}  "
            f"aff(W0)={aff_w0_oracle[-1]:.3f}  "
            + "  ".join(f"{n}={row[n]/base:.3f}x" for n in names if n != "prod")
        )

    prod_mean = float(np.mean(totals["prod"]))
    print("\n" + "=" * 72)
    print(f"{'estimator':>22} {'mean MSE':>12} {'vs prod':>10}")
    print("-" * 72)
    for n in names:
        m = float(np.mean(totals[n]))
        print(f"{n:>22} {m:>12.3e} {m/prod_mean:>9.3f}x")

    print(
        f"\nFiltered M_h: mean τ={np.mean(tau_pilot):.2f}  "
        f"filter pass rate pilot={np.mean(filter_frac_pilot):.2f}  "
        f"oracle={np.mean(filter_frac_oracle):.2f}"
    )
    print(
        f"Subspace affinity (rank {R}):  "
        f"filtered vs W0 rows  pilot={np.mean(aff_w0_pilot):.3f}  "
        f"oracle={np.mean(aff_w0_oracle):.3f}"
    )
    print(
        f"Subspace affinity:  filtered vs Jacobian  pilot={np.mean(aff_jac_pilot):.3f}  "
        f"oracle={np.mean(aff_jac_oracle):.3f}"
    )

    best = min(
        np.mean(totals["fpca_oracle"]),
        np.mean(totals["fpca_oracle_aware"]),
        np.mean(totals["fpca_pilot_whiten"]),
    )
    if best < 0.97 * prod_mean:
        print("\nVerdict: Filtered PCA sampling BEATS production → investigate further.")
    elif best < prod_mean:
        print("\nVerdict: marginal gain (<3%) — unlikely to move grader.")
    else:
        print(
            "\nVerdict: Filtered PCA directions do NOT beat fold-whiten production. "
            "CKM22 subspace recovery is not a variance win for mean estimation."
        )


if __name__ == "__main__":
    main()
