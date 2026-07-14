"""Input-law geometry: is deep ReLU batch collapse Gaussian-specific?

Panels (spawn → forward):
  raw          — x from law directly, raw W0
  whiten       — u from law, fold-whiten @ W0, antithetic [u;-u]
  radial_prod  — prod χ² tertile radial u + fold-whiten (single prod spawn)

Laws (raw + whiten panels): gaussian, sphere, student_t5

Per panel × law × seed @ k=4096:
  - eff_rank per layer (entropy rank of batch Gram)
  - spectral mass λ_{1:k} / trace(Σ) at final layer (k=1,3,10)
  - r95 (# PCs for 95% variance, nonzero eigenvalues only)
  - ||batch mean error||² in top-6 PC subspace (optional, needs truth MC)

Run:
  python scripts/diag_input_law_geometry.py --quick
  python scripts/diag_input_law_geometry.py --seeds 20
  python scripts/diag_input_law_geometry.py --no-truth   # geometry only, fast
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import chi2, t as student_t

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from gate_radial_l0 import fold_w0_from_u, sample_radial_antithetic  # noqa: E402
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
K = 4096
N_TRUTH = 40_000
TRUTH_CHUNK = 4096
LAYERS_REPORT = (0, 8, 16, 24, 30, 31)
LAWS = ("gaussian", "sphere", "student_t5")
PANELS = ("raw", "whiten", "radial_prod")
EIG_KS = (1, 3, 10)
_CHI2_Q1 = float(chi2.ppf(1 / 3, WIDTH))
_CHI2_Q2 = float(chi2.ppf(2 / 3, WIDTH))


def effective_rank(cov: np.ndarray) -> float:
    vals = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    s = vals.sum()
    if s <= 0:
        return 0.0
    p = np.clip(vals / s, 1e-30, 1.0)
    return float(np.exp(-(p * np.log(p)).sum()))


def layer_cov(h: np.ndarray) -> np.ndarray:
    hc = h - h.mean(0)
    return (hc.T @ hc) / float(h.shape[0])


def spectral_fracs(cov: np.ndarray, ks: tuple[int, ...] = EIG_KS) -> dict[str, float]:
    vals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))[::-1]
    tot = float(vals.sum()) + 1e-30
    out = {}
    for k in ks:
        out[f"frac_{k}"] = float(vals[:k].sum() / tot)
    return out


def r95_from_cov(cov: np.ndarray) -> int:
    vals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))[::-1]
    thr = vals.max() * 1e-10 if vals.size else 0.0
    vals = vals[vals > thr]
    if vals.size == 0:
        return 0
    c = np.cumsum(vals) / vals.sum()
    return int(np.searchsorted(c, 0.95) + 1)


def sample_u(law: str, rng: np.random.Generator, n_pairs: int) -> np.ndarray:
    n = n_pairs
    if law == "gaussian":
        return rng.standard_normal((n, WIDTH)).astype(np.float32)
    if law == "sphere":
        z = rng.standard_normal((n, WIDTH))
        z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-12
        return (z * np.sqrt(WIDTH)).astype(np.float32)
    if law == "student_t5":
        scale = np.float32(np.sqrt(3.0 / 5.0))
        return (student_t.rvs(df=5, size=(n, WIDTH), random_state=rng) * scale).astype(
            np.float32
        )
    raise ValueError(law)


def spawn_batch(
    panel: str, law: str, rng: np.random.Generator, k: int, w0: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return (x antithetic batch, u half-batch)."""
    n_pairs = k // 2
    if panel == "radial_prod":
        x, u = sample_radial_antithetic(rng, k)
        return x, u
    u = sample_u(law, rng, n_pairs)
    x = np.vstack([u, -u])
    if panel == "whiten":
        w0f = fold_w0_from_u(u.astype(np.float64), w0.astype(np.float64))
        h0 = np.maximum(x @ w0f, 0.0)
        # Rebuild x so layer-0 sees whitened path: replace with whitened pre-relu
        # Standard prod: h = relu(x @ w0_fold); equivalent to relu(whitened @ w0)
        return x, u  # caller uses w0_fold
    return x, u


def forward_full(
    weights: list[np.ndarray], x: np.ndarray, w0_fold: np.ndarray | None
) -> list[np.ndarray]:
    acts: list[np.ndarray] = []
    if w0_fold is None:
        h = np.maximum(x @ weights[0], 0.0)
    else:
        h = np.maximum(x @ w0_fold, 0.0)
    acts.append(h.astype(np.float64))
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
        acts.append(h.astype(np.float64))
    acts.append(np.maximum(h @ weights[-1], 0.0).astype(np.float64))
    return acts


def truth_mean(
    panel: str, law: str, weights: list[np.ndarray], seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed + 90_000)
    w0 = weights[0]
    acc = np.zeros(WIDTH, dtype=np.float64)
    done = 0
    while done < N_TRUTH:
        b = min(TRUTH_CHUNK, N_TRUTH - done)
        k = b - (b & 1)
        x, u = spawn_batch(panel, law, rng, k, w0)
        w0f = fold_w0_from_u(u.astype(np.float64), w0.astype(np.float64)) if panel != "raw" else None
        y = forward_full(weights, x, w0f)[-1]
        acc += y.mean(0)
        done += k
    return acc / float(N_TRUTH)


def pc_error_frac(y: np.ndarray, err: np.ndarray, n_pc: int = 6) -> float:
    cov = layer_cov(y)
    _, evecs = np.linalg.eigh(cov)
    q = evecs[:, -n_pc:]
    ss = float(np.dot(err, err)) + 1e-30
    proj = q @ (q.T @ err)
    return float(np.dot(proj, proj) / ss)


@dataclass
class Agg:
    eff_rank: dict[int, list[float]] = field(default_factory=dict)
    r95: list[float] = field(default_factory=list)
    frac: dict[str, list[float]] = field(default_factory=dict)
    pc_err: list[float] = field(default_factory=list)


def run_one(
    panel: str, law: str, seed: int, *, with_truth: bool
) -> dict:
    weights = [np.asarray(w, np.float32) for w in build_mlp(WIDTH, DEPTH, seed).weights]
    tag = 0 if panel == "raw" else hash((panel, law)) % 10_000
    rng = np.random.default_rng(seed * 17 + tag)
    x, u = spawn_batch(panel, law, rng, K, weights[0])
    w0f = None if panel == "raw" else fold_w0_from_u(u.astype(np.float64), weights[0].astype(np.float64))
    acts = forward_full(weights, x, w0f)
    y = acts[-1]
    mu_hat = y.mean(0)

    layers_out = {}
    for lid in LAYERS_REPORT:
        if lid >= len(acts):
            continue
        h = acts[lid]
        cov = layer_cov(h)
        layers_out[lid] = {"eff_rank": effective_rank(cov)}

    cov_f = layer_cov(y)
    spec = spectral_fracs(cov_f)
    out = {
        "layers": layers_out,
        "final": {
            "eff_rank": effective_rank(cov_f),
            "r95": r95_from_cov(cov_f),
            **spec,
        },
    }
    if with_truth:
        tr = truth_mean(panel, law, weights, seed)
        out["final"]["pc_err_frac"] = pc_error_frac(y, mu_hat - tr)
        out["final"]["batch_mse"] = float(np.mean((mu_hat - tr) ** 2))
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--no-truth", action="store_true", help="Skip truth MC (geometry only)")
    p.add_argument("--json-out", type=str, default="artifacts/input_law_geometry/summary.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seeds = list(range(4)) if args.quick else list(range(args.seeds))
    with_truth = not args.no_truth

    print("=" * 78)
    print("Input-law geometry — batch collapse vs spawn × whiten panel")
    print("=" * 78)
    print(f"k={K}  seeds={len(seeds)}  truth={'yes' if with_truth else 'no'}")
    print(f"Panels: {PANELS}  Laws (raw/whiten): {LAWS}\n")

    summary: dict = {"seeds": len(seeds), "k": K, "panels": {}}

    for panel in PANELS:
        laws = ("radial_prod",) if panel == "radial_prod" else LAWS
        agg: dict[str, Agg] = {law: Agg() for law in laws}
        for law in laws:
            for li in LAYERS_REPORT:
                agg[law].eff_rank[li] = []
            for fk in EIG_KS:
                agg[law].frac[f"frac_{fk}"] = []

        for law in laws:
            for s in seeds:
                r = run_one(panel, law, s, with_truth=with_truth)
                for lid, st in r["layers"].items():
                    agg[law].eff_rank[lid].append(st["eff_rank"])
                fin = r["final"]
                agg[law].r95.append(fin["r95"])
                for fk in EIG_KS:
                    agg[law].frac[f"frac_{fk}"].append(fin[f"frac_{fk}"])
                if with_truth:
                    agg[law].pc_err.append(fin.get("pc_err_frac", 0.0))

        print(f"=== panel: {panel} ===")
        hdr = (
            f"{'law':>12}  {'L00':>6} {'L08':>6} {'L16':>6} {'L24':>6} {'L30':>6} {'L31':>6}  "
            f"{'r95':>4}  {'λ1/tr':>6} {'λ3/tr':>6} {'λ10/tr':>6}"
        )
        print(hdr)
        print("-" * len(hdr))
        panel_summary = {}
        for law in laws:
            st = agg[law]
            cols = [np.mean(st.eff_rank.get(li, [float("nan")])) for li in LAYERS_REPORT]
            row = {
                "L31_eff_rank": float(np.mean(st.eff_rank.get(31, [0]))),
                "r95": float(np.mean(st.r95)),
                "frac_1": float(np.mean(st.frac["frac_1"])),
                "frac_3": float(np.mean(st.frac["frac_3"])),
                "frac_10": float(np.mean(st.frac["frac_10"])),
                "eff_rank_by_layer": {str(li): float(np.mean(st.eff_rank[li])) for li in LAYERS_REPORT if st.eff_rank[li]},
            }
            if with_truth and st.pc_err:
                row["pc_err_frac"] = float(np.mean(st.pc_err))
            panel_summary[law] = row
            extra = f"  {row.get('pc_err_frac', 0):.3f}" if with_truth and st.pc_err else ""
            print(
                f"{law:>12}  "
                + " ".join(f"{c:6.1f}" for c in cols)
                + f"  {row['r95']:4.0f}  {row['frac_1']:6.3f} {row['frac_3']:6.3f} {row['frac_10']:6.3f}"
                + extra
            )
        summary["panels"][panel] = panel_summary
        print()

    # Cross-panel story @ L31
    print("--- L31 eff_rank across panels (gaussian law where applicable) ---")
    for panel in PANELS:
        law = "radial_prod" if panel == "radial_prod" else "gaussian"
        v = summary["panels"][panel].get(law, {}).get("L31_eff_rank", float("nan"))
        print(f"  {panel:>12} / {law:>12}: {v:.2f}")

    print("\n--- Whitening story (gaussian law) ---")
    raw_g = summary["panels"]["raw"]["gaussian"]["L31_eff_rank"]
    wh_g = summary["panels"]["whiten"]["gaussian"]["L31_eff_rank"]
    rad = summary["panels"]["radial_prod"]["radial_prod"]["L31_eff_rank"]
    print(f"  raw gaussian L31:     {raw_g:.2f}")
    print(f"  whiten gaussian L31:  {wh_g:.2f}  (ratio {wh_g/raw_g:.2f}x)")
    print(f"  radial_prod L31:      {rad:.2f}  (ratio {rad/raw_g:.2f}x)")

    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_path}")

    print("\n--- Reading ---")
    print("  Similar L31 eff_rank across laws → collapse not Gaussian-specific.")
    print("  raw ≈ whiten @ L31 → collapse intrinsic; whiten >> raw → pipeline artifact.")
    print("  λ1/tr, λ3/tr, λ10/tr: spectral concentration (may differ even if r_eff similar).")


if __name__ == "__main__":
    main()
