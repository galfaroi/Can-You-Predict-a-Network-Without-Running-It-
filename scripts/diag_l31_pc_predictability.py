"""Can cheap per-sample observables predict L31 PC scores?

Oracle top-r ceiling (``diag_l31_pc_oracle.py``) is only useful if PC scores
s_i = q_iᵀ (h_31 − μ_h) are predictable from quantities already computed on
the production path (input norm, radial IS weight/tertile, early/late layer
stats).

Per MLP:
  1. Large production-style pilot (radial antithetic + fold-Cholesky whiten).
  2. Σ = Cov(h_31), eigendecompose → Q (descending).
  3. Per sample, compute PC scores s_i and scalar/batch observables.
  4. Report univariate R² and grouped multivariate R² (with intercept).

Success criterion (informal):
  max cheap univariate R² ≳ 0.5  → exploitable linear CV / stratification
  max cheap univariate R² ≲ 0.1  → oracle ceiling hard to reach in practice

Run:
  python scripts/diag_l31_pc_predictability.py
  python scripts/diag_l31_pc_predictability.py --quick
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
N_PC = 3
N_STRATA = 3
STRAT_PI = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
_CHI2_Q1 = float(chi2.ppf(1 / 3, WIDTH))
_CHI2_Q2 = float(chi2.ppf(2 / 3, WIDTH))

EARLY_LAYERS = (0, 1, 2)
LATE_LAYERS = (28, 29, 30)


@dataclass
class Accum:
    uni: dict[str, list[float]] = field(default_factory=dict)
    multi: dict[str, list[float]] = field(default_factory=dict)


def fold_w0_from_u(u: np.ndarray, w0: np.ndarray) -> np.ndarray:
    cov = (u.T @ u) / float(u.shape[0])
    w = cov.shape[0]
    L = np.linalg.cholesky(cov + np.eye(w, dtype=np.float64) * 1e-6)
    return np.linalg.solve(L.T, w0)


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


def radial_is_weight(u_row: np.ndarray) -> tuple[float, int]:
    r2 = float(np.dot(u_row, u_row))
    if r2 <= _CHI2_Q1:
        tertile = 0
    elif r2 <= _CHI2_Q2:
        tertile = 1
    else:
        tertile = 2
    return float(STRAT_PI[tertile]), tertile


def forward_layers(
    weights: list[np.ndarray], x: np.ndarray, w0_fold: np.ndarray
) -> tuple[list[np.ndarray], np.ndarray]:
    """Return post-ReLU activations for layers 0..31 and pre-final linear z_31."""
    acts: list[np.ndarray] = []
    h = np.maximum(x @ w0_fold, 0.0)
    acts.append(h)
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
        acts.append(h)
    z = h @ weights[-1]
    acts.append(np.maximum(z, 0.0))
    return acts, z


def l31_basis_from_batch(h31: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = h31.mean(0)
    hc = h31 - mu
    cov = (hc.T @ hc) / h31.shape[0]
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    return mu, evecs[:, order]


def r2_univariate(y: np.ndarray, x: np.ndarray) -> float:
    x1 = np.column_stack([np.ones(len(y)), x.astype(np.float64)])
    beta, _, _, _ = np.linalg.lstsq(x1, y.astype(np.float64), rcond=None)
    resid = y - x1 @ beta
    ss_res = float(np.sum(resid * resid))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot <= 1e-30:
        return 0.0
    return 1.0 - ss_res / ss_tot


def r2_multivariate(y: np.ndarray, X: np.ndarray) -> float:
    if X.shape[1] == 0:
        return 0.0
    x1 = np.column_stack([np.ones(len(y)), X.astype(np.float64)])
    beta, _, _, _ = np.linalg.lstsq(x1, y.astype(np.float64), rcond=None)
    resid = y - x1 @ beta
    ss_res = float(np.sum(resid * resid))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot <= 1e-30:
        return 0.0
    return 1.0 - ss_res / ss_tot


def collect_pilot(
    weights: list[np.ndarray], k: int, seed: int
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Production pilot: return Q, mu_h, feature matrix dict, scores (n, N_PC)."""
    rng = np.random.default_rng(seed)
    x, u_half = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u_half, weights[0])
    acts, z31 = forward_layers(weights, x, w0_fold)
    h31 = acts[-1]
    mu_h, Q = l31_basis_from_batch(h31)

    n = x.shape[0]
    n_half = u_half.shape[0]
    scores = (h31 - mu_h) @ Q[:, :N_PC]

    feats: dict[str, np.ndarray] = {}
    u_norm_sq = np.sum(u_half * u_half, axis=1)
    # map each full-batch row to its half-batch u (antithetic pairing)
    u_row = np.vstack([u_half, u_half])
    u_norm_sq_full = np.sum(u_row * u_row, axis=1)
    feats["u_norm"] = np.sqrt(u_norm_sq_full)
    feats["u_norm_sq"] = u_norm_sq_full
    feats["log_u_norm_sq"] = np.log(u_norm_sq_full + 1e-12)

    tert = np.zeros(n, dtype=np.float64)
    is_w = np.zeros(n, dtype=np.float64)
    for i in range(n_half):
        w_i, t_i = radial_is_weight(u_half[i])
        tert[i] = t_i
        tert[i + n_half] = t_i
        is_w[i] = w_i
        is_w[i + n_half] = w_i
    feats["radial_tertile"] = tert
    feats["is_weight"] = is_w

    for li in EARLY_LAYERS + LATE_LAYERS:
        h = acts[li]
        feats[f"h{li:02d}_norm"] = np.linalg.norm(h, axis=1)
        feats[f"h{li:02d}_mean"] = h.mean(axis=1)
        for pi in range(N_PC):
            feats[f"h{li:02d}_pc{pi + 1}"] = (h - h.mean(0)) @ Q[:, pi]

    feats["z31_norm"] = np.linalg.norm(z31, axis=1)
    feats["z31_mean"] = z31.mean(axis=1)
    for pi in range(N_PC):
        feats[f"z31_pc{pi + 1}"] = (z31 - z31.mean(0)) @ Q[:, pi]

    return Q, mu_h, feats, scores


def analyze_seed(weights: list[np.ndarray], k: int, seed: int) -> tuple[dict[str, float], dict[str, float]]:
    _, _, feats, scores = collect_pilot(weights, k, seed)

    cheap_names = [
        "u_norm",
        "u_norm_sq",
        "log_u_norm_sq",
        "radial_tertile",
        "is_weight",
        "h00_norm",
        "h01_norm",
        "h02_norm",
        "h00_mean",
    ]
    late_raw_names = ["h28_norm", "h29_norm", "h30_norm", "h30_mean"]
    pre_final_names = ["z31_norm", "z31_mean"]
    all_report_names = cheap_names + late_raw_names + pre_final_names

    tier: dict[str, str] = {}
    for n in cheap_names:
        tier[n] = "input_early"
    for n in late_raw_names:
        tier[n] = "late_raw"
    for n in pre_final_names:
        tier[n] = "pre_final"

    uni: dict[str, float] = {}
    uni_tier: dict[str, str] = {}
    for pi in range(N_PC):
        y = scores[:, pi]
        for name in all_report_names:
            key = f"s{pi + 1}~{name}"
            uni[key] = r2_univariate(y, feats[name])
            uni_tier[key] = tier[name]

    multi: dict[str, float] = {}
    groups = {
        "input": np.column_stack([feats["u_norm_sq"], feats["radial_tertile"]]),
        "radial": np.column_stack(
            [feats["u_norm_sq"], feats["radial_tertile"], feats["is_weight"]]
        ),
        "early_norms": np.column_stack(
            [feats[f"h{li:02d}_norm"] for li in EARLY_LAYERS]
        ),
        "late_norms": np.column_stack(
            [feats[f"h{li:02d}_norm"] for li in LATE_LAYERS]
        ),
        "late_means": np.column_stack(
            [feats[f"h{li:02d}_mean"] for li in LATE_LAYERS]
        ),
        "early_pc1": np.column_stack(
            [feats[f"h{li:02d}_pc1"] for li in EARLY_LAYERS]
        ),
        "late_pc123": np.column_stack(
            [feats[f"h{li:02d}_pc{j}"] for li in LATE_LAYERS for j in (1, 2, 3)]
        ),
        "z31_feats": np.column_stack([feats["z31_norm"], feats["z31_mean"]]),
        "all_input_early": np.column_stack([feats[n] for n in cheap_names]),
        "all_late_raw": np.column_stack([feats[n] for n in late_raw_names]),
    }
    for pi in range(N_PC):
        y = scores[:, pi]
        for gname, X in groups.items():
            multi[f"s{pi + 1}~{gname}"] = r2_multivariate(y, X)

    return uni, uni_tier, multi


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument(
        "--quick",
        action="store_true",
        help="8 seeds, k=4096 pilot (faster)",
    )
    p.add_argument(
        "--k",
        type=int,
        default=0,
        help="pilot batch size (default: prod k or 4096 in --quick)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.k > 0:
        k = args.k - (args.k & 1)
    elif args.quick:
        k = 4096
        args.seeds = min(args.seeds, 8)
    else:
        k = _sample_count(BUDGET, WIDTH, DEPTH)

    seeds = list(range(args.seed_offset, args.seed_offset + args.seeds))
    uni_acc: dict[str, list[float]] = {}
    tier_acc: dict[str, str] = {}
    multi_acc: dict[str, list[float]] = {}

    print(
        f"L31 PC predictability | seeds={len(seeds)} pilot_k={k} "
        f"(production radial+fold-whiten)\n"
    )

    for si, s in enumerate(seeds):
        print(f"seed {s} ({si + 1}/{len(seeds)})...", flush=True)
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, np.float64) for w in mlp.weights]
        uni, uni_tier, multi = analyze_seed(weights, k, s + 70_000)
        for key, val in uni.items():
            uni_acc.setdefault(key, []).append(val)
            tier_acc[key] = uni_tier[key]
        for key, val in multi.items():
            multi_acc.setdefault(key, []).append(val)

    def mean_key(d: dict[str, list[float]], key: str) -> float:
        return float(np.mean(d[key]))

    print("\n" + "=" * 88)
    print("Top univariate R² by tier (mean over seeds)")
    print("=" * 88)
    for pi in range(N_PC):
        keys = [k for k in uni_acc if k.startswith(f"s{pi + 1}~")]
        print(f"\nPC{pi + 1} score s_{pi + 1}:")
        for tname in ("input_early", "late_raw", "pre_final"):
            tier_keys = [k for k in keys if tier_acc.get(k) == tname]
            if not tier_keys:
                continue
            ranked = sorted(tier_keys, key=lambda k: mean_key(uni_acc, k), reverse=True)
            print(f"  [{tname}] best={mean_key(uni_acc, ranked[0]):.3f} ({ranked[0].split('~',1)[1]})")
            for key in ranked[:4]:
                feat = key.split("~", 1)[1]
                print(f"    {feat:>14}: R²={mean_key(uni_acc, key):.3f}")

    print("\n" + "=" * 88)
    print("Multivariate R² (mean over seeds)")
    print("=" * 88)
    for pi in range(N_PC):
        keys = [k for k in multi_acc if k.startswith(f"s{pi + 1}~")]
        ranked = sorted(keys, key=lambda k: mean_key(multi_acc, k), reverse=True)
        print(f"\nPC{pi + 1}:")
        for key in ranked:
            g = key.split("~", 1)[1]
            print(f"  {g:>14}: R²={mean_key(multi_acc, key):.3f}")

    def best_in_tier(pc: int, tname: str) -> float:
        keys = [
            k
            for k in uni_acc
            if k.startswith(f"s{pc}~") and tier_acc.get(k) == tname
        ]
        if not keys:
            return 0.0
        return max(mean_key(uni_acc, k) for k in keys)

    ie2 = best_in_tier(2, "input_early")
    ie3 = best_in_tier(3, "input_early")
    rad2 = mean_key(multi_acc, "s2~radial")
    rad3 = mean_key(multi_acc, "s3~radial")

    print("\n" + "=" * 88)
    print("Summary (exploitability lens)")
    print("=" * 88)
    print(
        f"  PC1 from input/radial/early only: {best_in_tier(1, 'input_early'):.3f} "
        f"(scale lives in late layers: pre_final={best_in_tier(1, 'pre_final'):.3f})"
    )
    print(f"  PC2 from input/radial/early only: {ie2:.3f}  (multivariate radial: {rad2:.3f})")
    print(f"  PC3 from input/radial/early only: {ie3:.3f}  (multivariate radial: {rad3:.3f})")
    print(
        f"  PC2/3 from late_raw norms/means: "
        f"{best_in_tier(2, 'late_raw'):.3f} / {best_in_tier(3, 'late_raw'):.3f}"
    )

    print("\n" + "=" * 88)
    print("VERDICT")
    print("=" * 88)
    hard = max(ie2, ie3, rad2, rad3)
    if hard >= 0.5:
        print(
            f"  PROMISING — PC2/3 predictable from input-side observables (best R²≈{hard:.2f})."
        )
    elif hard >= 0.15:
        print(
            f"  WEAK — some input-side signal (best PC2/3 R²≈{hard:.2f}) but unlikely "
            "to reach oracle-scale gains."
        )
    else:
        print(
            f"  CLOSED for input-side CV — PC2/3 scores have R²≈{hard:.2f} from "
            "input/radial/early observables. Oracle top-3 ceiling is not reachable "
            "without late-network information (PC1 scale ≈ ||h_30|| tautology)."
        )


if __name__ == "__main__":
    main()
