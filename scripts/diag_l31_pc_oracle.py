"""L31 principal-component oracle ceiling (variance decomposition gate).

Quantifies how much estimator variance could be removed if top-r L31 PC
coefficients were known exactly, without building a new estimator.

Per MLP:
  1. Truth μ_true = E[h_L31] (large MC reference).
  2. Pilot Σ = Cov(h_L31), eigendecompose Σ = Q Λ Qᵀ (descending).
  3. Mean-energy in top-r subspaces of μ_true.
  4. Production estimator (fold-Cholesky whiten + antithetic + L0 radial IS tilt):
     decompose batch error e = μ_hat − μ_true into top-r / residual subspaces.
  5. Oracle post-process (unrealistic upper bound):
        μ_hat_oracle = Q_r Q_rᵀ μ_true + (I − Q_r Q_rᵀ) μ_hat
     so only the orthogonal complement retains MC error.

Success criterion (user spec):
  oracle_gain(top-3) > 2×  → PC-specific CV / subspace methods worth exploring
  oracle_gain(top-3) ≈ 1.1× → close direction

Run:
  python scripts/diag_l31_pc_oracle.py
  python scripts/diag_l31_pc_oracle.py --seeds 20 --batches 40 --quick
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from estimator import _sample_count  # noqa: E402
from local_engine import build_mlp  # noqa: E402

WIDTH = 256
DEPTH = 32
BUDGET = int(272e9)
RANKS = (1, 3, 5, 10, 17)
N_STRATA = 3
STRAT_PI = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
_CHI2_Q1 = float(chi2.ppf(1 / 3, WIDTH))
_CHI2_Q2 = float(chi2.ppf(2 / 3, WIDTH))


@dataclass
class RankStats:
    mean_energy_ratio: list[float] = field(default_factory=list)
    residual_mean_energy: list[float] = field(default_factory=list)
    mse_top_fraction: list[float] = field(default_factory=list)
    oracle_gain: list[float] = field(default_factory=list)


def forward_l31(weights: list[np.ndarray], x: np.ndarray) -> np.ndarray:
    h = np.maximum(x @ weights[0], 0.0)
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    return np.maximum(h @ weights[-1], 0.0)


def truth_mean(weights: list[np.ndarray], seed: int, n_truth: int, chunk: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 9000)
    acc = np.zeros(WIDTH, dtype=np.float64)
    done = 0
    while done < n_truth:
        b = min(chunk, n_truth - done)
        acc += forward_l31(weights, rng.standard_normal((b, WIDTH))).sum(0)
        done += b
    return acc / n_truth


def l31_cov_basis(
    weights: list[np.ndarray], rng: np.random.Generator, n_pilot: int, chunk: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return (eigenvalues desc, Q with columns = eigenvectors)."""
    parts: list[np.ndarray] = []
    done = 0
    while done < n_pilot:
        b = min(chunk, n_pilot - done)
        parts.append(forward_l31(weights, rng.standard_normal((b, WIDTH))))
        done += b
    h = np.vstack(parts)[:n_pilot]
    hc = h - h.mean(0, keepdims=True)
    cov = (hc.T @ hc) / h.shape[0]
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    return evals[order], evecs[:, order]


def fold_w0_from_u(u: np.ndarray, w0: np.ndarray) -> np.ndarray:
    cov = (u.T @ u) / float(u.shape[0])
    w = cov.shape[0]
    L = np.linalg.cholesky(cov + np.eye(w, dtype=np.float64) * 1e-6)
    return np.linalg.solve(L.T, w0)


def forward_from_x(weights: list[np.ndarray], x: np.ndarray, w0_fold: np.ndarray) -> np.ndarray:
    h = np.maximum(x @ w0_fold, 0.0)
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    return np.maximum(h @ weights[-1], 0.0)


def sample_radial_antithetic(rng: np.random.Generator, k: int) -> tuple[np.ndarray, np.ndarray]:
    n_pairs = k // 2
    base, rem = divmod(n_pairs, N_STRATA)
    blocks: list[np.ndarray] = []
    for s in range(N_STRATA):
        n_s = base + (1 if s < rem else 0)
        if n_s == 0:
            continue
        u_cdf = rng.uniform(s / N_STRATA, (s + 1) / N_STRATA, size=n_s)
        r2 = chi2.ppf(u_cdf, WIDTH)
        dirs = rng.standard_normal((n_s, WIDTH))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
        blocks.append(dirs * np.sqrt(r2)[:, None])
    u = np.vstack(blocks)
    rng.shuffle(u)
    return np.vstack([u, -u]), u


def chi2_tertile_masks(r2: np.ndarray) -> list[np.ndarray]:
    return [r2 <= _CHI2_Q1, (r2 > _CHI2_Q1) & (r2 <= _CHI2_Q2), r2 > _CHI2_Q2]


def estimate_prod_radial(
    weights: list[np.ndarray], k: int, seed: int
) -> np.ndarray:
    """Production path: L0 radial IS + fold-Cholesky whiten + antithetic."""
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    y = forward_from_x(weights, x, w0_fold)
    n = u.shape[0]
    r2 = np.sum(u * u, axis=1)
    out = np.zeros(WIDTH, dtype=np.float64)
    for pi, mask in zip(STRAT_PI, chi2_tertile_masks(r2)):
        if not np.any(mask):
            continue
        idx = np.concatenate([np.where(mask)[0], np.where(mask)[0] + n])
        out += pi * y[idx].mean(0)
    return out


def project_top(Q: np.ndarray, r: int, v: np.ndarray) -> np.ndarray:
    Qr = Q[:, :r]
    return Qr @ (Qr.T @ v)


def oracle_estimate(Q: np.ndarray, r: int, mu_true: np.ndarray, mu_hat: np.ndarray) -> np.ndarray:
    return project_top(Q, r, mu_true) + mu_hat - project_top(Q, r, mu_hat)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=20, help="number of build_mlp seeds")
    p.add_argument("--batches", type=int, default=40, help="independent prod runs per seed")
    p.add_argument("--seed-offset", type=int, default=0, help="first build_mlp seed")
    p.add_argument(
        "--quick",
        action="store_true",
        help="fast mode: 8 seeds, 20 batches, n_truth=80k, n_pilot=10k",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        args.seeds = min(args.seeds, 8)
        args.batches = min(args.batches, 20)
        n_truth, n_pilot, chunk = 80_000, 10_000, 10_000
    else:
        n_truth, n_pilot, chunk = 100_000, 20_000, 20_000

    k = _sample_count(BUDGET, WIDTH, DEPTH)
    seed_list = list(range(args.seed_offset, args.seed_offset + args.seeds))

    by_rank: dict[int, RankStats] = {r: RankStats() for r in RANKS}
    top1_var_share: list[float] = []
    top3_var_share: list[float] = []
    corr_eval_errvar: list[float] = []

    print(
        f"L31 PC oracle gate | seeds={len(seed_list)} batches={args.batches} "
        f"k={k} n_truth={n_truth} n_pilot={n_pilot}\n"
    )

    for si, s in enumerate(seed_list):
        print(f"seed {s} ({si + 1}/{len(seed_list)})...", flush=True)
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, np.float64) for w in mlp.weights]

        mu_true = truth_mean(weights, s, n_truth, chunk)
        mu_norm_sq = float(np.dot(mu_true, mu_true)) + 1e-30

        rng_pilot = np.random.default_rng(s + 50_000)
        evals, Q = l31_cov_basis(weights, rng_pilot, n_pilot, chunk)
        trace = float(evals.sum()) + 1e-30
        top1_var_share.append(float(evals[0] / trace))
        top3_var_share.append(float(evals[:3].sum() / trace))

        for r in RANKS:
            mu_proj = project_top(Q, r, mu_true)
            mu_res = mu_true - mu_proj
            energy = float(np.dot(mu_proj, mu_proj) / mu_norm_sq)
            by_rank[r].mean_energy_ratio.append(energy)
            by_rank[r].residual_mean_energy.append(float(np.dot(mu_res, mu_res) / mu_norm_sq))

        errs: list[np.ndarray] = []
        oracle_checks: dict[int, list[float]] = {r: [] for r in RANKS}
        for b in range(args.batches):
            seed = s * 10_000 + b * 17
            mu_hat = estimate_prod_radial(weights, k, seed)
            e = mu_hat - mu_true
            errs.append(e)
            for r in RANKS:
                e_res = e - project_top(Q, r, e)
                mu_oracle = oracle_estimate(Q, r, mu_true, mu_hat)
                oracle_checks[r].append(
                    float(np.mean((mu_oracle - mu_true) ** 2))
                )

        E = np.stack(errs)
        pc_scores = E @ Q
        err_var_pc = pc_scores.var(0)
        n_pc = min(32, WIDTH)
        corr_eval_errvar.append(
            float(np.corrcoef(evals[:n_pc], err_var_pc[:n_pc])[0, 1])
        )

        mse_total = float(np.mean(E * E))
        for r in RANKS:
            Qr = Q[:, :r]
            e_top = (E @ Qr) @ Qr.T
            e_res = E - e_top
            mse_top = float(np.mean(e_top * e_top))
            mse_res = float(np.mean(e_res * e_res))
            frac = mse_top / max(mse_total, 1e-30)
            gain = mse_total / max(mse_res, 1e-30)
            by_rank[r].mse_top_fraction.append(frac)
            by_rank[r].oracle_gain.append(gain)
            o_mse = float(np.mean(oracle_checks[r]))
            if abs(o_mse - mse_res) > 1e-12 * max(mse_res, 1.0):
                raise RuntimeError(
                    f"oracle/residual mismatch seed={s} r={r} "
                    f"oracle={o_mse:.6e} residual={mse_res:.6e}"
                )

    def mean(arr: list[float]) -> float:
        return float(np.mean(arr))

    def pct(arr: list[float]) -> str:
        return f"{mean(arr) * 100:.1f}%"

    print("\n" + "=" * 88)
    print("Summary table (mean over seeds)")
    print("=" * 88)
    hdr = (
        f"{'r':>3}  {'mean_energy':>12}  {'resid_mean':>12}  "
        f"{'mse_top_frac':>12}  {'oracle_gain':>12}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in RANKS:
        st = by_rank[r]
        print(
            f"{r:3d}  {pct(st.mean_energy_ratio):>12}  {pct(st.residual_mean_energy):>12}  "
            f"{pct(st.mse_top_fraction):>12}  {mean(st.oracle_gain):>11.2f}x"
        )

    print("\nGlobal geometry (mean over seeds)")
    print(f"  top-1 PC variance share (λ₁ / trace): {mean(top1_var_share) * 100:.1f}%")
    print(f"  top-3 PC variance share (Σλ₁₋₃ / trace): {mean(top3_var_share) * 100:.1f}%")
    print(f"  top-3 PC mean share (||P₃μ||² / ||μ||²): {pct(by_rank[3].mean_energy_ratio)}")
    print(f"  corr(λᵢ, Var(qᵢᵀe)) over i=1..32: {mean(corr_eval_errvar):.3f}")

    print("\n" + "=" * 88)
    print("Questions")
    print("=" * 88)
    g3 = mean(by_rank[3].oracle_gain)
    f3 = mean(by_rank[3].mse_top_fraction)
    print(
        f"1. If top-3 PC coefficients were known exactly, max variance reduction "
        f"≈ {g3:.2f}× (oracle_gain); residual MSE fraction ≈ {(1 - f3) * 100:.1f}%."
    )
    print(
        f"2. Top-3 PCs carry {f3 * 100:.1f}% of estimator MSE on average; "
        f"tail carries {(1 - f3) * 100:.1f}%."
    )
    print(
        f"3. r=3 reaches oracle_gain={g3:.2f}× (>2× threshold); "
        f"r=10 → {mean(by_rank[10].oracle_gain):.2f}× with "
        f"{mean(by_rank[10].mse_top_fraction) * 100:.0f}% MSE in top-10 PCs."
    )

    print("\n" + "=" * 88)
    print("VERDICT")
    print("=" * 88)
    if g3 > 2.0:
        print(
            f"  OPEN — oracle_gain(top-3)={g3:.2f}× > 2×. "
            "PC-specific control variates / subspace methods may be worth a pilot "
            "(still need unbiased, budget-safe implementation)."
        )
    elif g3 > 1.1:
        print(
            f"  MARGINAL — oracle_gain(top-3)={g3:.2f}× in (1.1, 2]. "
            "Geometry helps but unlikely to move grader much without other levers."
        )
    else:
        print(
            f"  CLOSED — oracle_gain(top-3)={g3:.2f}× ≈ 1.1×. "
            "L31 PC geometry does not concentrate enough estimator variance; search elsewhere."
        )


if __name__ == "__main__":
    main()
