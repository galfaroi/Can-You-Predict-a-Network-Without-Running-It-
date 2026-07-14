"""G3 — MC-exact L0 (fold-whiten) + cumulant propagation from empirical h₁.

Hypothesis: K=3 fails @ depth=32 partly because Gaussian x propagates through
all 32 layers. Prod fold-whitens L0 exactly (h₁ is non-Gaussian but known from
the MC batch). Kprop then runs only on the remaining 31 layers from batch
cumulants κ(h₁).

Arms @ fixed prod k:
  prod                 fold-whiten + radial IS (reference)
  g1_k3_full           full-stack K=3 factorized from N(0,I) (G1 baseline, per seed)
  g3_h1_k2             batch κ₁,κ₂(h₁) → K=2 kprop suffix (31 layers)
  g3_h1_k3             batch κ₁..κ₃(h₁) → K=3 kprop suffix (factor=False; dense MC κ₃)
  g3_h1_k3_factor      same but factor=True on suffix (κ₃ input zeroed — ablation)
  g3_mc_h1_tail        MC suffix from same h₁ batch (sanity ≈ prod)

Run:
  .venv-kprop/bin/python scripts/gate_literature_g3.py --quick
  .venv-kprop/bin/python scripts/gate_literature_g3.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent.parent
KPROP_SRC = ROOT / "vendor/mlp_cumulant_propagation/src"
sys.path.insert(0, str(KPROP_SRC))

from mlp_kprop.cumulants import DS_cumulant  # noqa: E402
from mlp_kprop.diagslice import DSTower  # noqa: E402
from mlp_kprop.harmonic import DS_harmonic_proj  # noqa: E402
from mlp_kprop.kprop_harmonic import (  # noqa: E402
    Kind,
    coerce_input,
    get_d_max,
    get_int_cond,
    mlp_kprop,
    nonlin_kprop,
)
from mlp_kprop.mlp import MLP  # noqa: E402
from mlp_kprop.wick import relu_wick_coef  # noqa: E402

WIDTH, DEPTH = 256, 32
SUFFIX_LAYERS = DEPTH - 1  # weights[1:] — 31 linear layers after h₁
BUDGET = int(272e9)
N_TRUTH = 60_000
CHUNK = 4096
PASS_RATIO = 0.97
DTYPE = torch.float32

_BUDGET_FRACTION = 0.155
_WHITEN_FIXED_FLOPS = 50_397_439
_MIN_SAMPLES = 32
_MAX_SAMPLES = 1_000_000
_ARRAY_BYTES_LIMIT = 100 * 1024 * 1024
_WORST_CASE_ITEMSIZE = 8

torch.set_grad_enabled(False)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_N_STRATA = 3
_STRAT_PI = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
_CHI2_Q1 = float(chi2.ppf(1 / 3, WIDTH))
_CHI2_Q2 = float(chi2.ppf(2 / 3, WIDTH))


def build_mlp(width: int, depth: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    scale = (2.0 / width) ** 0.5
    return [
        (rng.standard_normal((width, width)) * scale).astype(np.float64)
        for _ in range(depth)
    ]


def _cov_einsum_flops(k: int, width: int) -> int:
    return (k // 2) * width * width


def _sample_count(budget: int, width: int, depth: int) -> int:
    per_sample = depth * (2 * width * width + width)
    flop_budget = int(_BUDGET_FRACTION * budget)
    k = (flop_budget - _WHITEN_FIXED_FLOPS) // max(per_sample, 1)
    for _ in range(6):
        cov = _cov_einsum_flops(k, width)
        k_new = (flop_budget - _WHITEN_FIXED_FLOPS - cov) // max(per_sample, 1)
        k_new = int(max(_MIN_SAMPLES, min(_MAX_SAMPLES, k_new)))
        k_new -= k_new & 1
        if k_new == k:
            break
        k = k_new
    max_k_by_bytes = _ARRAY_BYTES_LIMIT // max(width * _WORST_CASE_ITEMSIZE, 1)
    k = min(k, max_k_by_bytes)
    k = int(max(_MIN_SAMPLES, min(_MAX_SAMPLES, k)))
    return k - (k & 1)


def fold_w0_from_u(u: np.ndarray, w0: np.ndarray) -> np.ndarray:
    cov = (u.T @ u) / float(u.shape[0])
    w = cov.shape[0]
    L = np.linalg.cholesky(cov + np.eye(w, dtype=np.float64) * 1e-6)
    return np.linalg.solve(L.T, w0)


def sample_radial_antithetic(rng: np.random.Generator, k: int) -> tuple[np.ndarray, np.ndarray]:
    n_pairs = k // 2
    base, rem = divmod(n_pairs, _N_STRATA)
    counts = [base + (1 if s < rem else 0) for s in range(_N_STRATA)]
    blocks: list[np.ndarray] = []
    for s, n_s in enumerate(counts):
        if n_s == 0:
            continue
        u_cdf = rng.uniform(s / _N_STRATA, (s + 1) / _N_STRATA, size=n_s)
        r2 = chi2.ppf(u_cdf, WIDTH)
        dirs = rng.standard_normal((n_s, WIDTH))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
        blocks.append(dirs * np.sqrt(r2)[:, None])
    u = np.vstack(blocks)
    rng.shuffle(u)
    return np.vstack([u, -u]), u


def _chi2_tertile_masks(r2: np.ndarray) -> list[np.ndarray]:
    return [r2 <= _CHI2_Q1, (r2 > _CHI2_Q1) & (r2 <= _CHI2_Q2), r2 > _CHI2_Q2]


def aggregate_stratified(y: np.ndarray, u: np.ndarray) -> np.ndarray:
    n = u.shape[0]
    r2 = np.sum(u * u, axis=1)
    out = np.zeros(WIDTH, dtype=np.float64)
    for pi, mask in zip(_STRAT_PI, _chi2_tertile_masks(r2)):
        if not np.any(mask):
            continue
        idx = np.concatenate([np.where(mask)[0], np.where(mask)[0] + n])
        out += pi * y[idx].mean(0)
    return out


def truth_final(weights: list[np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 9000)
    acc = np.zeros(WIDTH, dtype=np.float64)
    done = 0
    while done < N_TRUTH:
        b = min(CHUNK, N_TRUTH - done)
        x = rng.standard_normal((b, WIDTH))
        h = np.maximum(x @ weights[0], 0.0)
        for wt in weights[1:]:
            h = np.maximum(h @ wt, 0.0)
        acc += h.sum(0)
        done += b
    return acc / N_TRUTH


def load_vendor_mlp(weights: list[np.ndarray], num_layers: int) -> MLP:
    mlp = MLP(
        input_dim=WIDTH,
        hidden_dim=WIDTH,
        output_dim=WIDTH,
        num_layers=num_layers,
        nonlin="relu",
        init_kind="manual",
        w_var=1.0,
        b_var=0.0,
    ).to(DEVICE)
    for i, W_mod in enumerate(mlp.Ws):
        W_mod.weight.data.copy_(torch.from_numpy(weights[i].T).to(DEVICE, dtype=DTYPE))
        if W_mod.bias is not None:
            W_mod.bias.zero_()
    return mlp


def _tower_to_numpy(K_out: dict) -> np.ndarray:
    k1 = K_out[1]
    if hasattr(k1, "to_tensor"):
        k1 = k1.to_tensor()
    return k1.detach().cpu().numpy().astype(np.float64)


def _ds_to_htower(ds: DSTower, k_max: int, kind: Kind) -> dict:
    ht: dict = {}
    for d, ds_d in ds.items():
        if d > get_d_max(k_max, kind):
            continue
        r_out = max(d - k_max, 0) if kind != Kind.BASE else 0
        if r_out == -1:
            continue
        ht[d] = DS_harmonic_proj(ds_d, r_out=r_out)
    return coerce_input(ht, k_max=k_max, kind=kind)


def batch_cumulants(
    h_batch: np.ndarray,
    *,
    k_max: int,
    kind: Kind,
    drop_k3: bool = False,
) -> dict:
    h = torch.from_numpy(h_batch.astype(np.float32)).to(DEVICE)
    int_cond = get_int_cond(k_max)
    d_max = get_d_max(k_max, kind)
    ds = DS_cumulant(h, part_cond=int_cond, d_max=d_max, batch_size=min(4096, h.shape[0]))
    K_in = _ds_to_htower(ds, k_max, kind)
    if drop_k3 and 3 in K_in:
        del K_in[3]
    return K_in


def kprop_suffix_mean(
    mlp: MLP,
    K_in: dict,
    *,
    k_max: int,
    factor: bool,
) -> np.ndarray:
    K_pre = mlp_kprop(
        mlp,
        K_in,
        k_max=k_max,
        kind=Kind.AUGMENT,
        factor=factor,
        use_avg_metric=True,
        use_pK=True,
    )
    K_post = nonlin_kprop(
        K_pre,
        nonlin_wick_coef=relu_wick_coef,
        k_max=k_max,
        kind=Kind.AUGMENT,
        factor=factor,
        use_pK=True,
    )
    return _tower_to_numpy(K_post)


def g1_full_k3(weights: list[np.ndarray]) -> np.ndarray:
    mlp = load_vendor_mlp(weights, DEPTH)
    z = torch.zeros(WIDTH, device=DEVICE, dtype=DTYPE)
    K_in = {1: z, 2: torch.eye(WIDTH, device=DEVICE, dtype=DTYPE)}
    return kprop_suffix_mean(mlp, K_in, k_max=3, factor=True)


def prod_h1_and_final(
    weights: list[np.ndarray], k: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (prod final mean, h₁ batch, prod final via MC tail from same h₁)."""
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    h1 = np.maximum(x @ w0_fold, 0.0)
    h = h1.copy()
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    z_pre = h @ weights[-1]
    z_relu = np.maximum(z_pre, 0.0)
    prod_mean = aggregate_stratified(z_relu, u)
    return prod_mean, h1, aggregate_stratified(z_relu, u)


def mc_tail_from_h1(h1: np.ndarray, weights: list[np.ndarray], u: np.ndarray) -> np.ndarray:
    h = h1.copy()
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    z_relu = np.maximum(h @ weights[-1], 0.0)
    return aggregate_stratified(z_relu, u)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip-g1", action="store_true", help="Skip full-stack baseline")
    args = parser.parse_args()

    seeds = list(range(2 if args.quick else 5))
    batches = 4 if args.quick else 8
    k = _sample_count(BUDGET, WIDTH, DEPTH)

    print("=" * 72)
    print("G3 — MC-exact L0 + kprop from empirical h₁")
    print("=" * 72)
    print(f"device={DEVICE}  k={k}  suffix_layers={SUFFIX_LAYERS}")
    print(f"seeds={len(seeds)}  batches={batches}\n")

    truths: dict[int, tuple[list[np.ndarray], np.ndarray]] = {}
    suffix_mlps: dict[int, MLP] = {}
    for s in seeds:
        w = build_mlp(WIDTH, DEPTH, s)
        truths[s] = (w, truth_final(w, s))
        suffix_mlps[s] = load_vendor_mlp(w[1:], SUFFIX_LAYERS)

    arm_names = [
        "prod",
        "g3_mc_h1_tail",
        "g3_h1_k2",
        "g3_h1_k3",
        "g3_h1_k3_factor",
    ]
    if not args.skip_g1:
        arm_names.append("g1_k3_full")

    mses: dict[str, list[float]] = {n: [] for n in arm_names}

    for si, s in enumerate(seeds):
        w, tr = truths[s]
        mlp_suffix = suffix_mlps[s]
        print(f"seed {s} ({si + 1}/{len(seeds)})")

        g1_est = None
        if not args.skip_g1:
            t0 = time.perf_counter()
            g1_est = g1_full_k3(w)
            print(f"    g1_k3_full: {time.perf_counter() - t0:.1f}s")

        for b in range(batches):
            seed = s * 10_000 + b * 17
            rng = np.random.default_rng(seed)
            x, u = sample_radial_antithetic(rng, k)
            w0_fold = fold_w0_from_u(u, w[0])
            h1 = np.maximum(x @ w0_fold, 0.0)

            prod_mean = mc_tail_from_h1(h1, w, u)
            mses["prod"].append(float(np.mean((prod_mean - tr) ** 2)))
            mses["g3_mc_h1_tail"].append(float(np.mean((prod_mean - tr) ** 2)))

            t0 = time.perf_counter()
            K2 = batch_cumulants(h1, k_max=2, kind=Kind.AUGMENT)
            est_k2 = kprop_suffix_mean(mlp_suffix, K2, k_max=2, factor=False)
            if b == 0:
                print(f"    g3_h1_k2 batch: {time.perf_counter() - t0:.1f}s")
            mses["g3_h1_k2"].append(float(np.mean((est_k2 - tr) ** 2)))

            t0 = time.perf_counter()
            K3 = batch_cumulants(h1, k_max=3, kind=Kind.AUGMENT)
            est_k3 = kprop_suffix_mean(mlp_suffix, K3, k_max=3, factor=False)
            if b == 0:
                print(f"    g3_h1_k3 batch: {time.perf_counter() - t0:.1f}s")
            mses["g3_h1_k3"].append(float(np.mean((est_k3 - tr) ** 2)))

            K3z = batch_cumulants(h1, k_max=3, kind=Kind.AUGMENT, drop_k3=True)
            est_k3f = kprop_suffix_mean(mlp_suffix, K3z, k_max=3, factor=True)
            mses["g3_h1_k3_factor"].append(float(np.mean((est_k3f - tr) ** 2)))

            if g1_est is not None:
                mses["g1_k3_full"].append(float(np.mean((g1_est - tr) ** 2)))

    prod_mean = float(np.mean(mses["prod"]))
    print(f"\n{'method':>22} {'mean MSE':>12} {'vs prod':>10} {'vs G1':>10}")
    print("-" * 58)
    g1_mean = float(np.mean(mses["g1_k3_full"])) if mses["g1_k3_full"] else float("nan")
    for name in arm_names:
        m = float(np.mean(mses[name]))
        vs_g1 = m / g1_mean if name != "g1_k3_full" and g1_mean == g1_mean else 1.0
        print(f"{name:>22} {m:>12.3e} {m / prod_mean:>10.3f}x {vs_g1:>10.3f}x")

    best_g3 = min(
        float(np.mean(mses[n]))
        for n in ("g3_h1_k2", "g3_h1_k3", "g3_h1_k3_factor")
    )

    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    if best_g3 < PASS_RATIO * prod_mean:
        print(f"  G3 OPEN — best hybrid {best_g3 / prod_mean:.3f}x prod")
    else:
        print(
            f"  G3 CLOSED — MC-exact L0 + kprop from h₁ does not beat prod "
            f"(best {best_g3 / prod_mean:.3f}x; G1 full-stack {g1_mean / prod_mean:.3f}x)."
        )
        if g1_mean == g1_mean and best_g3 < g1_mean:
            print(
                f"  Note: G3 improves over G1 ({best_g3 / g1_mean:.3f}x G1 MSE) "
                f"but still loses to prod."
            )


if __name__ == "__main__":
    main()
