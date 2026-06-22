"""Input-side active-subspace oracle ceiling (definitive gate).

Previous active-subspace tests mixed the wrong gates:
  - cross-seed stability (not required at inference; one MLP per predict())
  - output PCA projection (preserves sample mean exactly -> zero gain)
  - active sampling + global whiten (whitening destroys directional structure)

This script measures the right question per MLP:
  With the TRUE active input subspace (from large oracle batch), can input-side
  structured sampling beat production whiten+antithetic on Var(mean final layer)?

Estimators (paired batches, same k):
  prod                 production: antithetic + global whiten
  pilot_active         U from small pilot; active antithetic; NO global whiten
  pilot_active_whiten  U from pilot; active antithetic; THEN global whiten
  oracle_active        U from large oracle; active antithetic; NO global whiten
  oracle_active_aware  U from oracle; antithetic in active coords + whiten ONLY
                       the orthogonal complement (does not re-mix active dirs)

If oracle_active and oracle_active_aware do not beat prod, the hypothesis is
closed for this estimator family.

Run:
  python scripts/diag_active_subspace_oracle.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local_engine import build_mlp  # noqa: E402

WIDTH = 256
DEPTH = 32
R = 4
SEEDS = list(range(10))
K = 4096
B = 28
N_ORACLE = 1024
N_PILOT = 256
N_TRUTH = 100_000
CHUNK = 4096
J_STRIDE_ORACLE = 4
J_STRIDE_PILOT = 2


def whiten_global(x: np.ndarray) -> np.ndarray:
    xc = x - x.mean(0, keepdims=True)
    cov = (xc.T @ xc) / x.shape[0]
    w, v = np.linalg.eigh(cov)
    inv = (v / np.sqrt(np.maximum(w, 1e-12))) @ v.T
    return xc @ inv


def complete_basis(u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Orthonormal (width, width) with first R columns spanning u."""
    q, _ = np.linalg.qr(np.c_[u, rng.standard_normal((WIDTH, WIDTH - R))])
    return q


def forward_relu(weights: list[np.ndarray], x: np.ndarray) -> np.ndarray:
    h = x
    for w in weights[:-1]:
        h = np.maximum(h @ w, 0.0)
    return np.maximum(h @ weights[-1], 0.0)


def jacobian_row(weights: list[np.ndarray], gates: list[np.ndarray]) -> np.ndarray:
    j = weights[-1].T
    for w, g in zip(reversed(weights[:-1]), reversed(gates)):
        j = (w * g) @ j
    return j


def forward_gates(
    weights: list[np.ndarray], x: np.ndarray
) -> tuple[np.ndarray, list[np.ndarray]]:
    h = x
    gates: list[np.ndarray] = []
    for w in weights[:-1]:
        z = h @ w
        gates.append(z > 0.0)
        h = np.maximum(z, 0.0)
    return np.maximum(h @ weights[-1], 0.0), gates


def active_basis_from_batch(
    weights: list[np.ndarray], x: np.ndarray, *, stride: int = 1
) -> np.ndarray:
    acc = np.zeros((WIDTH, WIDTH), dtype=np.float64)
    n = 0
    for xi in x[::stride]:
        _, gates = forward_gates(weights, xi[None, :])
        j = jacobian_row(weights, gates)
        acc += j.T @ j
        n += 1
    m = acc / max(n, 1)
    return np.linalg.eigh(m)[1][:, ::-1][:, :R]


def prod_batch(rng: np.random.Generator, k: int) -> np.ndarray:
    u = rng.standard_normal((k // 2, WIDTH))
    return whiten_global(np.vstack([u, -u]))


def active_antithetic_batch(
    rng: np.random.Generator, k: int, u: np.ndarray
) -> np.ndarray:
    """x ~ N(0,I) with explicit antithetic pairing on active coordinates."""
    v = complete_basis(u, rng)[:, R:]
    m = k // 2
    a = rng.standard_normal((m, R))
    b = rng.standard_normal((m, WIDTH - R))
    top = a @ u.T + b @ v.T
    bot = (-a) @ u.T + b @ v.T
    return np.vstack([top, bot])


def active_aware_batch(rng: np.random.Generator, k: int, u: np.ndarray) -> np.ndarray:
    """Antithetic on active coords; whiten only the orthogonal complement."""
    q = complete_basis(u, rng)
    x = active_antithetic_batch(rng, k, u) @ q  # rotate to [active | perp] axes
    xc = x - x.mean(0, keepdims=True)
    perp = xc[:, R:]
    cov = (perp.T @ perp) / x.shape[0]
    w, v = np.linalg.eigh(cov)
    inv = (v / np.sqrt(np.maximum(w, 1e-12))) @ v.T
    xc[:, R:] = perp @ inv
    return xc @ q.T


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


def oracle_basis(weights: list[np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 7000)
    x = rng.standard_normal((N_ORACLE, WIDTH))
    return active_basis_from_batch(weights, x, stride=J_STRIDE_ORACLE)


def pilot_basis(weights: list[np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 6000)
    x = prod_batch(rng, N_PILOT)
    return active_basis_from_batch(weights, x, stride=J_STRIDE_PILOT)


def subspace_affinity(u1: np.ndarray, u2: np.ndarray) -> float:
    return float(np.mean(np.linalg.svd(u1.T @ u2, compute_uv=False)))


def run_estimator(
    name: str,
    weights: list[np.ndarray],
    truth: np.ndarray,
    u_oracle: np.ndarray,
    u_pilot: np.ndarray,
    seed: int,
) -> float:
    mses = []
    for b in range(B):
        rng = np.random.default_rng(seed * 10_000 + b * 17 + hash(name) % 997)
        if name == "prod":
            x = prod_batch(rng, K)
        elif name == "pilot_active":
            x = active_antithetic_batch(rng, K, u_pilot)
        elif name == "pilot_active_whiten":
            x = whiten_global(active_antithetic_batch(rng, K, u_pilot))
        elif name == "oracle_active":
            x = active_antithetic_batch(rng, K, u_oracle)
        elif name == "oracle_active_aware":
            x = active_aware_batch(rng, K, u_oracle)
        else:
            raise ValueError(name)
        est = forward_relu(weights, x).mean(0)
        mses.append(float(np.mean((est - truth) ** 2)))
    return float(np.mean(mses))


def main() -> None:
    names = [
        "prod",
        "pilot_active",
        "pilot_active_whiten",
        "oracle_active",
        "oracle_active_aware",
    ]
    totals = {n: [] for n in names}
    aff_pilot_oracle = []

    print(
        f"Active-subspace oracle gate | seeds={len(SEEDS)} k={K} batches={B}\n"
        f"oracle={N_ORACLE} pilot={N_PILOT} rank={R}\n"
    )

    for s in SEEDS:
        print(f"seed {s:2d}: building bases...", flush=True)
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
        truth = truth_mean(weights, s)
        u_o = oracle_basis(weights, s)
        u_p = pilot_basis(weights, s)
        aff_pilot_oracle.append(subspace_affinity(u_p, u_o))

        row = {}
        for n in names:
            m = run_estimator(n, weights, truth, u_o, u_p, s)
            totals[n].append(m)
            row[n] = m
        base = row["prod"]
        print(
            f"seed {s:2d}  aff(pilot,oracle)={aff_pilot_oracle[-1]:.3f}  "
            + "  ".join(f"{n}={row[n]/base:.3f}x" for n in names if n != "prod")
        )

    prod_mean = np.mean(totals["prod"])
    print("\n" + "=" * 72)
    print(f"{'estimator':>22} {'mean MSE':>12} {'vs prod':>10}")
    print("-" * 72)
    for n in names:
        m = np.mean(totals[n])
        print(f"{n:>22} {m:>12.3e} {m/prod_mean:>9.3f}x")
    print(
        f"\npilot/oracle subspace affinity: mean={np.mean(aff_pilot_oracle):.3f} "
        f"(p25={np.percentile(aff_pilot_oracle,25):.3f})"
    )

    best_oracle = min(
        np.mean(totals["oracle_active"]), np.mean(totals["oracle_active_aware"])
    )
    if best_oracle < 0.97 * prod_mean:
        print(
            "\nVerdict: oracle input-side active sampling BEATS production -> "
            "hypothesis alive; next step is unbiased pilot + budget accounting."
        )
    elif best_oracle < prod_mean:
        print(
            "\nVerdict: oracle shows only marginal gain (<3%) -> unlikely to move grader."
        )
    else:
        print(
            "\nVerdict: even oracle input-side active sampling does NOT beat production. "
            "Close active-subspace direction for this pipeline."
        )


if __name__ == "__main__":
    main()
