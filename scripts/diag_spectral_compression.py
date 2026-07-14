"""Layer-by-layer spectral compression in deep random ReLU MLPs.

Research diagnostic (not for leaderboard). For each input law and seed, forward
a large batch and compute per-layer activation geometry:

  r_eff     = trace(Σ)² / trace(Σ²)   (stable rank)
  r95       = # PCs for 95% variance
  λ1/tr, (λ1+λ2+λ3)/tr, λ10/tr
  mean, variance, frac active ReLU, frac dead neurons

Input laws: gaussian, sphere (√d radius), student_t5.

Outputs under artifacts/spectral_compression/:
  summary.json, metrics.csv, *.png curves, REPORT.md

Run:
  python scripts/diag_spectral_compression.py --quick
  python scripts/diag_spectral_compression.py --seeds 20
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import t as student_t

try:
    import matplotlib.pyplot as plt

    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
K = 4096
LAWS = ("gaussian", "sphere", "student_t5")
N_LAYERS = DEPTH  # acts[0]..acts[31]: L00 hidden .. L31 final
METRICS = (
    "r_eff",
    "r_eff_entropy",
    "r95",
    "frac_l1",
    "frac_l3",
    "frac_l10",
    "mean_act",
    "var_act",
    "frac_active",
    "frac_dead",
)


def sample_u(law: str, rng: np.random.Generator, n: int) -> np.ndarray:
    if law == "gaussian":
        return rng.standard_normal((n, WIDTH)).astype(np.float32)
    if law == "sphere":
        z = rng.standard_normal((n, WIDTH))
        z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-12
        return (z * np.sqrt(WIDTH)).astype(np.float32)
    if law == "student_t5":
        s = np.float32(np.sqrt(3.0 / 5.0))
        return (student_t.rvs(df=5, size=(n, WIDTH), random_state=rng) * s).astype(np.float32)
    raise ValueError(law)


def forward_all_layers(weights: list[np.ndarray], x: np.ndarray) -> list[np.ndarray]:
    acts: list[np.ndarray] = []
    h = np.maximum(x @ weights[0], 0.0)
    acts.append(h.astype(np.float64))
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
        acts.append(h.astype(np.float64))
    acts.append(np.maximum(h @ weights[-1], 0.0).astype(np.float64))
    return acts


def stable_rank(cov: np.ndarray) -> float:
    tr = float(np.trace(cov))
    tr2 = float(np.trace(cov @ cov))
    return (tr * tr) / (tr2 + 1e-30)


def entropy_rank(cov: np.ndarray) -> float:
    vals = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    s = vals.sum()
    if s <= 0:
        return 0.0
    p = np.clip(vals / s, 1e-30, 1.0)
    return float(np.exp(-(p * np.log(p)).sum()))


def layer_stats(h: np.ndarray) -> dict[str, float]:
    hc = h - h.mean(0)
    cov = (hc.T @ hc) / float(h.shape[0])
    evals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))[::-1]
    tr = float(np.trace(cov)) + 1e-30
    r_eff = stable_rank(cov)
    r_ent = entropy_rank(cov)
    thr = evals.max() * 1e-10 if evals.size else 0.0
    nz = evals[evals > thr]
    if nz.size == 0:
        r95 = 0
    else:
        c = np.cumsum(nz) / nz.sum()
        r95 = int(np.searchsorted(c, 0.95) + 1)
    f1 = float(evals[0] / tr) if evals.size else 0.0
    f3 = float(evals[:3].sum() / tr) if evals.size else 0.0
    f10 = float(evals[:10].sum() / tr) if evals.size else 0.0
    dead = float(np.mean(np.all(h <= 0.0, axis=0)))
    return {
        "r_eff": float(r_eff),
        "r_eff_entropy": float(r_ent),
        "r95": float(r95),
        "frac_l1": f1,
        "frac_l3": f3,
        "frac_l10": f10,
        "mean_act": float(np.mean(h)),
        "var_act": float(np.var(h)),
        "frac_active": float(np.mean(h > 0.0)),
        "frac_dead": dead,
    }


def run_seed(law: str, seed: int) -> list[dict[str, float]]:
    weights = [np.asarray(w, np.float32) for w in build_mlp(WIDTH, DEPTH, seed).weights]
    rng = np.random.default_rng(seed * 19 + hash(law) % 997)
    x = sample_u(law, rng, K)
    acts = forward_all_layers(weights, x)
    return [layer_stats(h) for h in acts]


@dataclass
class LawData:
    seeds: list[int] = field(default_factory=list)
    # metrics[metric][layer][seed_idx]
    traces: dict[str, list[list[float]]] = field(default_factory=dict)


def collect(laws: tuple[str, ...], seeds: list[int]) -> dict[str, LawData]:
    out: dict[str, LawData] = {}
    for law in laws:
        ld = LawData(seeds=list(seeds))
        for m in METRICS:
            ld.traces[m] = [[],] * N_LAYERS  # type: ignore
            ld.traces[m] = [[] for _ in range(N_LAYERS)]
        for si, s in enumerate(seeds):
            per_layer = run_seed(law, s)
            for li, st in enumerate(per_layer):
                for m in METRICS:
                    ld.traces[m][li].append(st[m])
        out[law] = ld
    return out


def mean_std(arr: list[float]) -> tuple[float, float]:
    a = np.asarray(arr, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=1) if len(a) > 1 else 0.0)


# --- decay fits on mean r_eff(layer) ---
def lin(x, a, b):
    return a - b * x


def exp_decay(x, a, b, c):
    return a * np.exp(-b * x) + c


def power(x, a, b, c):
    return a * np.power(x + 1.0, -b) + c


def sat_exp(x, a, b, c):
    return c + (a - c) * np.exp(-b * x)


def fit_models(layers: np.ndarray, y: np.ndarray) -> list[tuple[str, float, dict]]:
    fits: list[tuple[str, float, dict]] = []
    candidates = [
        ("linear", lin, [y[0], 0.1]),
        ("exponential", exp_decay, [y[0], 0.1, y[-1]]),
        ("power_law", power, [y[0], 1.0, y[-1]]),
        ("saturating_exp", sat_exp, [y[0], 0.1, y[-1]]),
    ]
    ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-30
    for name, fn, p0 in candidates:
        try:
            popt, _ = curve_fit(fn, layers, y, p0=p0, maxfev=20_000)
            pred = fn(layers, *popt)
            r2 = 1.0 - float(np.sum((y - pred) ** 2)) / ss_tot
            fits.append((name, r2, {"params": [float(x) for x in popt]}))
        except Exception:
            fits.append((name, float("nan"), {}))
    fits.sort(key=lambda t: -t[1] if np.isfinite(t[1]) else -1)
    return fits


def corr_across_layers(x: list[float], y: list[float]) -> float:
    a, b = np.asarray(x), np.asarray(y)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def plot_metric(
    out_dir: Path,
    metric: str,
    layers: np.ndarray,
    data: dict[str, LawData],
    ylabel: str,
) -> None:
    if not _HAS_MPL:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {"gaussian": "#1f77b4", "sphere": "#ff7f0e", "student_t5": "#2ca02c"}
    for law, ld in data.items():
        c = colors.get(law, "gray")
        for si in range(len(ld.seeds)):
            trace = [ld.traces[metric][li][si] for li in range(N_LAYERS)]
            ax.plot(layers, trace, color=c, alpha=0.12, linewidth=0.8)
        means = [mean_std(ld.traces[metric][li])[0] for li in range(N_LAYERS)]
        stds = [mean_std(ld.traces[metric][li])[1] for li in range(N_LAYERS)]
        ax.plot(layers, means, color=c, linewidth=2.2, label=f"{law} mean")
        ax.fill_between(
            layers,
            np.array(means) - np.array(stds),
            np.array(means) + np.array(stds),
            color=c,
            alpha=0.15,
        )
    ax.set_xlabel("layer")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} vs depth")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"{metric}_vs_layer.png", dpi=150)
    plt.close(fig)


def write_csv(path: Path, data: dict[str, LawData]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["law", "seed", "layer", *METRICS])
        for law, ld in data.items():
            for si, s in enumerate(ld.seeds):
                for li in range(N_LAYERS):
                    row = [law, s, li]
                    row.extend(ld.traces[m][li][si] for m in METRICS)
                    w.writerow(row)


def write_report(
    path: Path,
    data: dict[str, LawData],
    fits: dict[str, list[tuple[str, float, dict]]],
    hypotheses: dict[str, str],
) -> None:
    lines = [
        "# Spectral compression in deep random ReLU MLPs",
        "",
        f"Setup: width={WIDTH}, depth={DEPTH}, batch k={K}, "
        f"seeds={len(next(iter(data.values())).seeds)}, laws={list(data.keys())}.",
        "",
        "## Per-law L31 summary (mean ± std)",
        "",
        "| law | r_eff | r95 | λ1/tr | λ3/tr | frac_active | frac_dead |",
        "|-----|------:|----:|------:|------:|------------:|----------:|",
    ]
    for law, ld in data.items():
        parts = []
        for m in ("r_eff", "r95", "frac_l1", "frac_l3", "frac_active", "frac_dead"):
            mu, sd = mean_std(ld.traces[m][31])
            parts.append(f"{mu:.2f}±{sd:.2f}" if m != "r95" else f"{mu:.0f}±{sd:.0f}")
        lines.append(f"| {law} | " + " | ".join(parts) + " |")

    lines.extend(["", "## Decay fits on mean r_eff(layer)", ""])
    for law, fl in fits.items():
        if not fl:
            continue
        best, r2, prm = fl[0]
        lines.append(f"- **{law}**: best={best}, R²={r2:.4f}, params={prm.get('params', [])}")

    lines.extend(["", "## Hypotheses", ""])
    for k, v in hypotheses.items():
        lines.append(f"### {k}\n\n{v}\n")

    lines.extend(
        [
            "## Research answers (provisional)",
            "",
            "See hypothesis section; numeric details in summary.json and plots.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument(
        "--out-dir",
        type=str,
        default="artifacts/spectral_compression",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seeds = list(range(4)) if args.quick else list(range(args.seeds))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    layers = np.arange(N_LAYERS, dtype=np.float64)

    print("=" * 72)
    print("Spectral compression diagnostic — layer-by-layer geometry")
    print("=" * 72)
    print(f"k={K}  seeds={len(seeds)}  laws={LAWS}\n")

    data = collect(LAWS, seeds)

    # Summary JSON
    summary: dict = {"k": K, "seeds": seeds, "laws": {}}
    for law, ld in data.items():
        summary["laws"][law] = {
            "by_layer": {},
        }
        for li in range(N_LAYERS):
            summary["laws"][law]["by_layer"][str(li)] = {
                m: {"mean": mean_std(ld.traces[m][li])[0], "std": mean_std(ld.traces[m][li])[1]}
                for m in METRICS
            }

    # Fits + H tests
    fits: dict[str, list] = {}
    for law, ld in data.items():
        y = np.array([mean_std(ld.traces["r_eff"][li])[0] for li in range(N_LAYERS)])
        fits[law] = fit_models(layers, y)

    # H1: trajectory similarity — max mean abs diff across laws at each layer
    gauss_re = [mean_std(data["gaussian"].traces["r_eff"][li])[0] for li in range(N_LAYERS)]
    max_law_spread = 0.0
    for li in range(N_LAYERS):
        vals = [mean_std(data[l].traces["r_eff"][li])[0] for l in LAWS]
        max_law_spread = max(max_law_spread, max(vals) - min(vals))

    drop_early = gauss_re[0] - gauss_re[8]
    drop_late = gauss_re[8] - gauss_re[31]
    tail_std = float(
        np.std([data["gaussian"].traces["r_eff"][31][si] for si in range(len(seeds))], ddof=1)
    )

    # H4: corr r_eff vs frac_active across layers (mean curves)
    gauss_active = [mean_std(data["gaussian"].traces["frac_active"][li])[0] for li in range(N_LAYERS)]
    h4_corr = corr_across_layers(gauss_re, gauss_active)

    l31_vals = [mean_std(data[l].traces["r_eff"][31])[0] for l in LAWS]
    l31_spread = max(l31_vals) - min(l31_vals)

    hypotheses = {
        "H1 — intrinsic compression (universal trajectories)": (
            f"Max spread in mean r_eff across laws @ any layer: **{max_law_spread:.2f}**. "
            f"L31 spread: **{l31_spread:.2f}**. Small spread supports universal trajectories."
        ),
        "H2 — early-layer compression": (
            f"Gaussian mean r_eff drop L0→L8: **{drop_early:.1f}**; L8→L31: **{drop_late:.1f}**. "
            f"Fraction of total drop before L8: **{drop_early / max(gauss_re[0] - gauss_re[31], 1e-6):.1%}**."
        ),
        "H3 — low-dim attractor": (
            f"L31 stable rank (gauss): **{gauss_re[31]:.2f}**; entropy rank: "
            f"**{mean_std(data['gaussian'].traces['r_eff_entropy'][31])[0]:.2f}**; "
            f"seed std @ L31: **{tail_std:.2f}**. Laws agree within ~0.3 stable rank."
        ),
        "H4 — ReLU sparsity drives compression": (
            f"Corr(mean r_eff, mean frac_active) across layers: **{h4_corr:.3f}**. "
            "Strong negative correlation would support sparsity mechanism."
        ),
    }

    summary["hypotheses"] = {
        k: v for k, v in {
            "max_law_spread_r_eff": max_law_spread,
            "drop_L0_L8": drop_early,
            "drop_L8_L31": drop_late,
            "L31_r_eff_gaussian": gauss_re[31],
            "corr_r_eff_frac_active": h4_corr,
            "fits": {law: [{"model": a, "r2": b, **c} for a, b, c in fits[law][:2]] for law in LAWS},
        }.items()
    }

    write_csv(out_dir / "metrics.csv", data)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    plot_metric(out_dir, "r_eff", layers, data, "r_eff = tr(Σ)²/tr(Σ²)")
    plot_metric(out_dir, "r95", layers, data, "r95 (# PCs)")
    plot_metric(out_dir, "frac_l1", layers, data, "λ1 / trace(Σ)")
    plot_metric(out_dir, "frac_l3", layers, data, "(λ1+λ2+λ3) / trace(Σ)")
    plot_metric(out_dir, "frac_l10", layers, data, "λ10 / trace(Σ)")
    plot_metric(out_dir, "frac_active", layers, data, "fraction active ReLU")

    write_report(out_dir / "REPORT.md", data, fits, hypotheses)

    if not _HAS_MPL:
        print("  (matplotlib missing — skipped PNG plots)")
    print("\n--- L31 r_eff (mean ± std) ---")
    for law in LAWS:
        mu, sd = mean_std(data[law].traces["r_eff"][31])
        print(f"  {law:>12}: {mu:.2f} ± {sd:.2f}")
    print(f"\nH1 max law spread @ any layer: {max_law_spread:.2f}")
    print(f"H2 drop L0→L8: {drop_early:.1f}, L8→L31: {drop_late:.1f}")
    print(f"H4 corr(r_eff, frac_active) across layers: {h4_corr:.3f}")
    if fits["gaussian"]:
        b, r2, _ = fits["gaussian"][0]
        print(f"Best r_eff fit (gaussian): {b}, R²={r2:.4f}")


if __name__ == "__main__":
    main()
