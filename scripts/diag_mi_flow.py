"""Information flow gate: cheap observables → L31 (linear PCA + kernel PCA targets).

Offline diagnostic (does NOT modify ``estimator.py``). Reuses the production
pilot from ``diag_l31_pc_predictability.py`` and adds:

  - I_lineal = -½ log(1 - R²)  (nats, Gaussian MI from linear dependence)
  - I_ksg    Kraskov k-NN MI    (nats, any dependence)
  - lift     = I_ksg / I_lineal
  - KPCA targets on h/z (arc-cosine post-ReLU, RBF pre-ReLU @ L31)
  - HSIC     (scalar X vs nonlinear scalar / KPCA embedding)
  - Layer curve I(X; KPCA₁(h_k)) at selected depths

Run:
  python scripts/diag_mi_flow.py --quick
  python scripts/diag_mi_flow.py --seeds 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from diag_l31_pc_predictability import (  # noqa: E402
    EARLY_LAYERS,
    LATE_LAYERS,
    N_PC,
    WIDTH,
    fold_w0_from_u,
    forward_layers,
    l31_basis_from_batch,
    radial_is_weight,
    r2_univariate,
    sample_radial_antithetic,
)
from estimator import _sample_count  # noqa: E402
from local_engine import build_mlp  # noqa: E402

DEPTH = 32
BUDGET = int(272e9)
I_CV_2X_NAT = 0.35  # ρ²≈0.5 under Gaussian equivalence
ARTIFACTS = ROOT / "artifacts" / "mi_flow"

INPUT_ONLY = [
    "u_norm",
    "u_norm_sq",
    "log_u_norm_sq",
    "radial_tertile",
    "is_weight",
]

EARLY_LAYER = [
    "h00_norm",
    "h01_norm",
    "h02_norm",
    "h00_mean",
]

CHEAP_NAMES = INPUT_ONLY + EARLY_LAYER

LAYER_CURVE = (0, 2, 10, 20, 28, 30, 31)


def i_linear_from_r2(r2: float) -> float:
    r2 = float(np.clip(r2, 0.0, 1.0 - 1e-12))
    return float(-0.5 * np.log(1.0 - r2))


def mi_discrete(x_disc: np.ndarray, y: np.ndarray, n_bins: int = 32) -> float:
    """MI in nats for discrete x and continuous y (binned y)."""
    y = np.asarray(y, dtype=np.float64)
    x_disc = np.asarray(x_disc, dtype=np.int64)
    y_bins = np.linspace(y.min(), y.max() + 1e-12, n_bins + 1)
    y_idx = np.clip(np.digitize(y, y_bins) - 1, 0, n_bins - 1)
    n = len(y)
    mi = 0.0
    for xi in np.unique(x_disc):
        px = np.mean(x_disc == xi)
        for yi in range(n_bins):
            mask = (x_disc == xi) & (y_idx == yi)
            pxy = np.mean(mask)
            if pxy <= 0.0:
                continue
            py = np.mean(y_idx == yi)
            mi += pxy * np.log(pxy / (px * py + 1e-300))
    return float(max(mi, 0.0))


def ksg_mi(x: np.ndarray, y: np.ndarray, k: int = 3, max_n: int = 1500) -> float:
    """Kraskov et al. (2004) MI in nats; subsample to limit high-n bias."""
    x = np.asarray(x, dtype=np.float64).reshape(-1, 1)
    y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
    n = x.shape[0]
    if n > max_n:
        rng = np.random.default_rng(0)
        idx = rng.choice(n, size=max_n, replace=False)
        x = x[idx]
        y = y[idx]
        n = max_n
    if n <= k + 1:
        return 0.0
    xy = np.hstack([x, y])
    tree_xy = cKDTree(xy)
    dists, _ = tree_xy.query(xy, k=k + 1, p=np.inf)
    eps = dists[:, k] + 1e-15
    tree_x = cKDTree(x)
    tree_y = cKDTree(y)
    nx = np.array([len(tree_x.query_ball_point(x[i], eps[i] - 1e-15)) - 1 for i in range(n)])
    ny = np.array([len(tree_y.query_ball_point(y[i], eps[i] - 1e-15)) - 1 for i in range(n)])
    nx = np.maximum(nx, 1)
    ny = np.maximum(ny, 1)
    return float(max(np.log(n) + np.log(k) - np.mean(np.log(nx) + np.log(ny)), 0.0))


def _center_kernel(K: np.ndarray) -> np.ndarray:
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


def _median_gamma(X: np.ndarray, max_pairs: int = 2000) -> float:
    n = X.shape[0]
    if n > 80:
        rng = np.random.default_rng(0)
        idx = rng.choice(n, size=min(80, n), replace=False)
        Xs = X[idx]
    else:
        Xs = X
    m = Xs.shape[0]
    d2: list[float] = []
    for i in range(m):
        for j in range(i + 1, m):
            d2.append(float(np.sum((Xs[i] - Xs[j]) ** 2)))
            if len(d2) >= max_pairs:
                break
        if len(d2) >= max_pairs:
            break
    med = float(np.median(d2)) if d2 else 1.0
    return 1.0 / max(med, 1e-12)


def arc_cosine_kernel(X: np.ndarray, Y: np.ndarray | None = None, eps: float = 1e-12) -> np.ndarray:
    if Y is None:
        Y = X
    x_norm = np.linalg.norm(X, axis=1, keepdims=True)
    y_norm = np.linalg.norm(Y, axis=1, keepdims=True)
    xy = X @ Y.T
    denom = x_norm @ y_norm.T + eps
    cos_theta = np.clip(xy / denom, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    sin_theta = np.sin(theta)
    return (1.0 / np.pi) * (x_norm @ y_norm.T * (sin_theta + (np.pi - theta) * cos_theta))


def rbf_kernel(X: np.ndarray, Y: np.ndarray | None = None, gamma: float | None = None) -> np.ndarray:
    if Y is None:
        Y = X
    if gamma is None:
        gamma = _median_gamma(X)
    x2 = np.sum(X * X, axis=1, keepdims=True)
    y2 = np.sum(Y * Y, axis=1, keepdims=True).T
    sq = x2 + y2 - 2.0 * (X @ Y.T)
    return np.exp(-gamma * np.maximum(sq, 0.0))


def kpca_fit_transform(
    H: np.ndarray,
    n_components: int = 3,
    kernel: str = "arc_cosine",
    nystrom_m: int = 0,
    gamma: float | None = None,
) -> np.ndarray:
    """Return (n, n_components) KPCA coordinates for batch H."""
    H = np.asarray(H, dtype=np.float64)
    n = H.shape[0]
    m = min(n_components, n - 1)
    if m <= 0:
        return np.zeros((n, n_components), dtype=np.float64)

    if nystrom_m > 0 and nystrom_m < n:
        rng = np.random.default_rng(0)
        idx = rng.choice(n, size=nystrom_m, replace=False)
        landmarks = H[idx]
        if kernel == "rbf":
            g = gamma if gamma is not None else _median_gamma(H)
            K_nm = rbf_kernel(H, landmarks, gamma=g)
            K_mm = rbf_kernel(landmarks, gamma=g)
        else:
            K_nm = arc_cosine_kernel(H, landmarks)
            K_mm = arc_cosine_kernel(landmarks)
        K_mm = _center_kernel(K_mm)
        K_nm_centered = K_nm - K_nm.mean(0) - K_nm.mean(1)[:, None] + K_nm.mean()
        evals, evecs = np.linalg.eigh(K_mm)
        order = np.argsort(evals)[::-1][:m]
        evals = np.maximum(evals[order], 1e-12)
        evecs = evecs[:, order]
        Z = K_nm_centered @ evecs @ np.diag(1.0 / np.sqrt(evals))
        return Z[:, :n_components]

    if kernel == "rbf":
        g = gamma if gamma is not None else _median_gamma(H)
        K = rbf_kernel(H, gamma=g)
    else:
        K = arc_cosine_kernel(H)
    K = _center_kernel(K)
    evals, evecs = np.linalg.eigh(K)
    order = np.argsort(evals)[::-1][:m]
    evals = np.maximum(evals[order], 1e-12)
    evecs = evecs[:, order]
    return evecs * np.sqrt(evals)


def hsic_univariate(
    x: np.ndarray, y: np.ndarray, gamma_x: float | None = None, gamma_y: float | None = None
) -> float:
    """HSIC in nats-scale (unnormalized; comparable across runs)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1, 1)
    y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
    n = x.shape[0]
    if n < 5:
        return 0.0
    gx = gamma_x if gamma_x is not None else _median_gamma(x)
    gy = gamma_y if gamma_y is not None else _median_gamma(y)
    K = rbf_kernel(x, gamma=gx)
    L = rbf_kernel(y, gamma=gy)
    Kc = _center_kernel(K)
    Lc = _center_kernel(L)
    hsic = float(np.trace(Kc @ Lc) / ((n - 1) ** 2))
    return max(hsic, 0.0)


def collect_extended(
    weights: list[np.ndarray], k: int, seed: int
) -> tuple[dict[str, np.ndarray], np.ndarray, list[np.ndarray], np.ndarray]:
    """Single production pilot forward; feats/scores/acts aligned on same batch."""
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
    feats["z31_norm"] = np.linalg.norm(z31, axis=1)
    feats["z31_mean"] = z31.mean(axis=1)
    return feats, scores, acts, z31


def pair_metrics(x: np.ndarray, y: np.ndarray, k_neighbors: int = 3) -> dict[str, float]:
    r2 = r2_univariate(y, x)
    i_lin = i_linear_from_r2(r2)
    i_ksg = ksg_mi(x, y, k=k_neighbors)
    lift = i_ksg / max(i_lin, 1e-6)
    lift = min(lift, 100.0)
    return {"r2": r2, "i_lin": i_lin, "i_ksg": i_ksg, "lift": lift}


def analyze_seed(
    weights: list[np.ndarray],
    k: int,
    seed: int,
    k_neighbors: int,
    nystrom_m: int,
    layer_curve_layers: tuple[int, ...],
) -> dict:
    feats, scores, acts, z31 = collect_extended(weights, k, seed)
    h31 = acts[-1]

    # Nonlinear scalar targets @ L31
    nl_targets: dict[str, np.ndarray] = {
        "h31_norm": np.linalg.norm(h31, axis=1),
        "h31_mean": h31.mean(axis=1),
        "h31_frac_pos": (h31 > 0).mean(axis=1),
        "z31_norm": np.linalg.norm(z31, axis=1),
        "z31_mean": z31.mean(axis=1),
    }

    # KPCA @ L31
    kpca_h = kpca_fit_transform(h31, n_components=N_PC, kernel="arc_cosine", nystrom_m=nystrom_m)
    kpca_z = kpca_fit_transform(z31, n_components=N_PC, kernel="rbf", nystrom_m=nystrom_m)
    for j in range(N_PC):
        nl_targets[f"kpca_h{j + 1}"] = kpca_h[:, j]
        nl_targets[f"kpca_z{j + 1}"] = kpca_z[:, j]

    # Linear PC targets
    lin_targets = {f"s{j + 1}": scores[:, j] for j in range(N_PC)}

    rows: list[dict] = []
    best_input: dict[str, float] = {
        "i_ksg_lin_pc23": 0.0,
        "i_ksg_kpca_h23": 0.0,
        "i_ksg_nl": 0.0,
        "i_lin_pc23": 0.0,
        "i_lin_kpca23": 0.0,
        "lift_max": 0.0,
    }
    best_early: dict[str, float] = {"i_ksg_max": 0.0}

    def _tier(xname: str) -> str:
        return "input_only" if xname in INPUT_ONLY else "early_layer"

    for xname in CHEAP_NAMES:
        x = feats[xname]
        tier = _tier(xname)
        bucket = best_input if tier == "input_only" else best_early
        for tname, y in lin_targets.items():
            if tname not in ("s2", "s3"):
                continue
            m = pair_metrics(x, y, k_neighbors)
            rows.append(
                {
                    "seed": seed,
                    "x": xname,
                    "x_tier": tier,
                    "target": tname,
                    "family": "linear_pc",
                    **m,
                }
            )
            if tier == "input_only" and tname in ("s2", "s3"):
                best_input["lift_max"] = max(best_input["lift_max"], m["lift"])
            elif tier == "early_layer":
                bucket["i_ksg_max"] = max(bucket["i_ksg_max"], m["i_ksg"])

        for tname, y in nl_targets.items():
            m = pair_metrics(x, y, k_neighbors)
            fam = "kpca_h" if tname.startswith("kpca_h") else "kpca_z" if tname.startswith("kpca_z") else "nonlinear_scalar"
            rows.append(
                {"seed": seed, "x": xname, "x_tier": tier, "target": tname, "family": fam, **m}
            )
            if tier == "input_only":
                best_input["lift_max"] = max(best_input["lift_max"], m["lift"])
            else:
                best_early["i_ksg_max"] = max(best_early["i_ksg_max"], m["i_ksg"])

        # discrete tertile → s2
        m = {
            "r2": r2_univariate(scores[:, 1], x),
            "i_lin": i_linear_from_r2(r2_univariate(scores[:, 1], x)),
            "i_ksg": mi_discrete(feats["radial_tertile"].astype(int), scores[:, 1]),
            "lift": 0.0,
        }
        m["lift"] = min(m["i_ksg"] / max(m["i_lin"], 1e-6), 100.0)
        rows.append(
            {
                "seed": seed,
                "x": xname,
                "x_tier": tier,
                "target": "s2_discrete_mi",
                "family": "discrete",
                **m,
            }
        )

    # HSIC: cheap scalar vs nonlinear targets
    hsic_rows: list[dict] = []
    x_ref = feats["u_norm_sq"]
    for tname in ("h31_norm", "kpca_h1", "kpca_h2", "s2"):
        y = nl_targets.get(tname, scores[:, 1] if tname == "s2" else None)
        if y is None:
            y = lin_targets[tname]
        hsic_rows.append(
            {
                "seed": seed,
                "x": "u_norm_sq",
                "target": tname,
                "hsic": hsic_univariate(x_ref, y),
            }
        )

    # Layer curve: I(u_norm_sq ; KPCA1(h_k))
    layer_rows: list[dict] = []
    x_curve = feats["u_norm_sq"]
    for li in layer_curve_layers:
        if li == 31:
            H = h31
        elif li < len(acts):
            H = acts[li]
        else:
            continue
        eta1 = kpca_fit_transform(H, n_components=1, kernel="arc_cosine", nystrom_m=nystrom_m)[:, 0]
        m = pair_metrics(x_curve, eta1, k_neighbors)
        layer_rows.append({"seed": seed, "layer": li, **m})

    # Control: permuted s2 destroys signal (KSG bias baseline per seed)
    perm = np.random.default_rng(seed + 999).permutation(len(scores))
    ctrl = pair_metrics(feats["u_norm_sq"], scores[perm, 1], k_neighbors)
    bias = ctrl["i_ksg"]
    best_input["control_perm_i_ksg"] = bias

    for r in rows:
        r["i_ksg_corr"] = max(0.0, r["i_ksg"] - bias)
        if r["x_tier"] != "input_only":
            continue
        if r["target"] in ("s2", "s3"):
            best_input["i_lin_pc23"] = max(best_input["i_lin_pc23"], r["i_lin"])
            best_input["i_ksg_lin_pc23"] = max(best_input["i_ksg_lin_pc23"], r["i_ksg_corr"])
        if r["target"] in ("kpca_h2", "kpca_h3"):
            best_input["i_lin_kpca23"] = max(best_input["i_lin_kpca23"], r["i_lin"])
            best_input["i_ksg_kpca_h23"] = max(best_input["i_ksg_kpca_h23"], r["i_ksg_corr"])
        if r["target"] in ("h31_norm", "h31_frac_pos", "kpca_h1"):
            best_input["i_ksg_nl"] = max(best_input["i_ksg_nl"], r["i_ksg_corr"])

    return {
        "rows": rows,
        "hsic_rows": hsic_rows,
        "layer_rows": layer_rows,
        "best_input": best_input,
        "best_early": best_early,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="8 seeds, k=4096, Nyström m=512")
    p.add_argument("--k", type=int, default=0)
    p.add_argument("--k-neighbors", type=int, default=3)
    p.add_argument("--nystrom-m", type=int, default=0, help="0 = full KPCA; quick default 512")
    p.add_argument("--no-artifacts", action="store_true")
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

    nystrom_m = args.nystrom_m
    if args.quick and nystrom_m == 0:
        nystrom_m = 512

    seeds = list(range(args.seed_offset, args.seed_offset + args.seeds))
    layer_curve = LAYER_CURVE if not args.quick else (0, 2, 28, 30, 31)

    print(
        f"L31 MI flow | seeds={len(seeds)} pilot_k={k} k_neighbors={args.k_neighbors} "
        f"nystrom_m={nystrom_m or 'full'}\n",
        flush=True,
    )
    t0 = time.perf_counter()

    all_rows: list[dict] = []
    all_hsic: list[dict] = []
    all_layer: list[dict] = []
    seed_best: list[dict] = []

    for si, s in enumerate(seeds):
        print(f"seed {s} ({si + 1}/{len(seeds)})...", flush=True)
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, np.float64) for w in mlp.weights]
        out = analyze_seed(
            weights, k, s + 70_000, args.k_neighbors, nystrom_m, layer_curve
        )
        all_rows.extend(out["rows"])
        all_hsic.extend(out["hsic_rows"])
        all_layer.extend(out["layer_rows"])
        seed_best.append({"input": out["best_input"], "early": out["best_early"]})

    def mean_best(key: str) -> float:
        return float(np.mean([b["input"][key] for b in seed_best]))

    def mean_input(key: str) -> float:
        return float(np.mean([b["input"][key] for b in seed_best]))

    def mean_early(key: str) -> float:
        return float(np.mean([b["early"][key] for b in seed_best]))

    print("\n" + "=" * 92)
    print("INPUT-ONLY X → targets (u/radial; no forward features)")
    print("=" * 92)
    for tgt, fam in [
        ("s2", "linear_pc"),
        ("s3", "linear_pc"),
        ("kpca_h2", "kpca_h"),
        ("kpca_h3", "kpca_h"),
        ("h31_norm", "nonlinear_scalar"),
    ]:
        sub = [
            r
            for r in all_rows
            if r["x_tier"] == "input_only" and r["target"] == tgt and r["family"] == fam
        ]
        if not sub:
            continue
        by_x: dict[str, list[float]] = {}
        for r in sub:
            by_x.setdefault(r["x"], []).append(r["i_ksg"])
        bx = max(by_x, key=lambda xn: np.mean(by_x[xn]))
        print(f"  {tgt:>10}  best_X={bx:>14}  I_ksg={np.mean(by_x[bx]):.4f} nats  R²~{np.mean([r['r2'] for r in sub if r['x']==bx]):.4f}")

    print("\n" + "=" * 92)
    print("EARLY-LAYER X (h00–h02; same-path leakage — NOT input-side)")
    print("=" * 92)
    for tgt in ("s2", "kpca_h2", "h31_norm"):
        sub = [r for r in all_rows if r["x_tier"] == "early_layer" and r["target"] == tgt]
        if not sub:
            continue
        by_x: dict[str, list[float]] = {}
        for r in sub:
            by_x.setdefault(r["x"], []).append(r["i_ksg"])
        bx = max(by_x, key=lambda xn: np.mean(by_x[xn]))
        print(f"  {tgt:>10}  best_X={bx:>14}  I_ksg={np.mean(by_x[bx]):.4f} nats")

    print("\n" + "=" * 92)
    print("Layer curve I(u_norm_sq ; KPCA₁(h_k)) — mean I_ksg")
    print("=" * 92)
    for li in layer_curve:
        vals = [r["i_ksg"] for r in all_layer if r["layer"] == li]
        if vals:
            print(f"  L{li:02d}: {np.mean(vals):.4f} nats")

    print("\n" + "=" * 92)
    print("HSIC(u_norm_sq ; target) — mean")
    print("=" * 92)
    for tgt in ("s2", "kpca_h1", "kpca_h2", "h31_norm"):
        vals = [r["hsic"] for r in all_hsic if r["target"] == tgt]
        if vals:
            print(f"  {tgt:>10}: {np.mean(vals):.6f}")

    cheap_lin_i = mean_input("i_lin_pc23")
    cheap_kpca_i = mean_input("i_lin_kpca23")
    cheap_lin_ksg = mean_input("i_ksg_lin_pc23")
    cheap_kpca_ksg = mean_input("i_ksg_kpca_h23")
    cheap_nl = mean_input("i_ksg_nl")
    early_max = mean_early("i_ksg_max")
    lift_max = mean_input("lift_max")
    ctrl = mean_input("control_perm_i_ksg")
    cheap_max_i = max(cheap_lin_i, cheap_kpca_i)
    cheap_max_ksg = max(cheap_lin_ksg, cheap_kpca_ksg, cheap_nl)

    print("\n" + "=" * 92)
    print("Summary (verdict: I_lineal from R²; KSG bias-corrected)")
    print("=" * 92)
    print(f"  input-only I_lineal (PC2/3):              {cheap_lin_i:.4f} nats")
    print(f"  input-only I_lineal (KPCA-H η2/η3):       {cheap_kpca_i:.4f} nats")
    print(f"  input-only I_ksg corr (PC2/3):            {cheap_lin_ksg:.4f} nats")
    print(f"  input-only I_ksg corr (KPCA-H):           {cheap_kpca_ksg:.4f} nats")
    print(f"  KSG permuted control (bias):              {ctrl:.4f} nats")
    print(f"  early-layer max (same-path leakage):      {early_max:.4f} nats")
    print(f"  I needed for ~2× CV:                      {I_CV_2X_NAT:.2f} nats")
    print(f"  gap (needed / I_lineal max):              {I_CV_2X_NAT / max(cheap_max_i, 1e-6):.0f}×")

    if cheap_max_i >= 0.15:
        verdict = "PROMISING"
        msg = "Input-side I_lineal material — run honest-split CV gate."
    elif cheap_max_i >= 0.05 or cheap_kpca_i > cheap_lin_i * 1.5:
        verdict = "WEAK"
        msg = "Weak input-side signal; KPCA lift over linear PCs marginal."
    else:
        verdict = "CLOSED"
        msg = (
            "Input-side dead (I_lineal≈R² gate). High raw KSG is estimator bias; "
            "early-layer MI is same-path leakage, not input flow."
        )

    print("\n" + "=" * 92)
    print(f"VERDICT: {verdict}")
    print("=" * 92)
    print(f"  {msg}")

    elapsed = time.perf_counter() - t0
    print(f"\nElapsed: {elapsed:.1f}s")

    if not args.no_artifacts:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        summary = {
            "seeds": len(seeds),
            "pilot_k": k,
            "nystrom_m": nystrom_m,
            "input_only_i_lineal_max": cheap_max_i,
            "input_only_i_lineal_pc23": cheap_lin_i,
            "input_only_i_lineal_kpca23": cheap_kpca_i,
            "input_only_i_ksg_corr_max": cheap_max_ksg,
            "ksg_bias_control": ctrl,
            "early_layer_max_i_ksg": early_max,
            "i_cv_2x_nats": I_CV_2X_NAT,
            "gap": I_CV_2X_NAT / max(cheap_max_i, 1e-6),
            "verdict": verdict,
            "elapsed_s": elapsed,
        }
        (ARTIFACTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\nWrote {ARTIFACTS / 'summary.json'}")


if __name__ == "__main__":
    main()
