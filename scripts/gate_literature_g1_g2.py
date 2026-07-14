"""Literature gates G1 / G2 (arXiv:2605.05179).

G1 — Full-stack cumulant propagation @ depth=32, width=256:
  k3_factor_augment   K=3, factorized, Kind.AUGMENT (paper best @ depth 32 baseline)
  k4_factor_augment   K=4, factorized, Kind.AUGMENT (untested vs prod)

G2 — MC prefix + final-layer cumulant closure (Appendix-G-style port for ReLU *mean*):
  MC whitened antithetic to final pre-activations; estimate batch cumulants κ₁..κ_d;
  apply single-layer relu_kprop (factor=False — MC batch cumulants are dense tensors).

Reference: prod fold-whiten + L0 radial IS @ same k.

Run:
  .venv-kprop/bin/python scripts/gate_literature_g1_g2.py --quick
  .venv-kprop/bin/python scripts/gate_literature_g1_g2.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
KPROP_SRC = ROOT / "vendor/mlp_cumulant_propagation/src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(KPROP_SRC))

import torch  # noqa: E402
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

from scipy.stats import chi2  # noqa: E402


def build_mlp(width: int, depth: int, seed: int = 0) -> list[np.ndarray]:
    """He-init weights matching local_engine.build_mlp (pure numpy)."""
    rng = np.random.default_rng(seed)
    scale = (2.0 / width) ** 0.5
    return [
        (rng.standard_normal((width, width)) * scale).astype(np.float64)
        for _ in range(depth)
    ]

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
N_TRUTH = 60_000
CHUNK = 4096
PASS_RATIO = 0.97
_DEVICE = None  # set after torch import
DTYPE = torch.float32

# Match estimator.py _sample_count (avoid flopscope import in .venv-kprop)
_BUDGET_FRACTION = 0.155
_WHITEN_FIXED_FLOPS = 50_397_439
_MIN_SAMPLES = 32
_MAX_SAMPLES = 1_000_000
_ARRAY_BYTES_LIMIT = 100 * 1024 * 1024
_WORST_CASE_ITEMSIZE = 8


def _cov_einsum_flops(k: int, width: int) -> int:
    return (k // 2) * width * width


def _sample_count(budget: int, width: int, depth: int) -> int:
    per_sample = depth * (2 * width * width + width)
    fixed = _WHITEN_FIXED_FLOPS
    flop_budget = int(_BUDGET_FRACTION * budget)
    k = (flop_budget - fixed) // max(per_sample, 1)
    for _ in range(6):
        cov = _cov_einsum_flops(k, width)
        k_new = (flop_budget - fixed - cov) // max(per_sample, 1)
        k_new = int(max(_MIN_SAMPLES, min(_MAX_SAMPLES, k_new)))
        k_new -= k_new & 1
        if k_new == k:
            break
        k = k_new
    max_k_by_bytes = _ARRAY_BYTES_LIMIT // max(width * _WORST_CASE_ITEMSIZE, 1)
    k = min(k, max_k_by_bytes)
    k = int(max(_MIN_SAMPLES, min(_MAX_SAMPLES, k)))
    return k - (k & 1)

torch.set_grad_enabled(False)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_N_STRATA = 3
_STRAT_PI = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
_CHI2_Q1 = float(chi2.ppf(1 / 3, WIDTH))
_CHI2_Q2 = float(chi2.ppf(2 / 3, WIDTH))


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
    x = np.vstack([u, -u])
    return x, u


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


def load_vendor_mlp(weights: list[np.ndarray]) -> MLP:
    """Map build_mlp weights (x @ W) to vendor Linear (x @ W.T)."""
    mlp = MLP(
        input_dim=WIDTH,
        hidden_dim=WIDTH,
        output_dim=WIDTH,
        num_layers=DEPTH,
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


def gaussian_input_cumulants(n: int) -> dict[int, torch.Tensor]:
    z = torch.zeros(n, device=DEVICE, dtype=DTYPE)
    eye = torch.eye(n, device=DEVICE, dtype=DTYPE)
    return {1: z, 2: eye}


def _tower_to_numpy(K_out: dict) -> np.ndarray:
    k1 = K_out[1]
    if hasattr(k1, "to_tensor"):
        k1 = k1.to_tensor()
    return k1.detach().cpu().numpy().astype(np.float64)


def kprop_stack_mean(
    mlp: MLP,
    *,
    k_max: int,
    kind: Kind,
    factor: bool,
) -> np.ndarray:
    """Full-stack kprop + final ReLU (whestbench applies ReLU on last layer)."""
    K_in = gaussian_input_cumulants(WIDTH)
    K_pre = mlp_kprop(
        mlp,
        K_in,
        k_max=k_max,
        kind=kind,
        factor=factor,
        use_avg_metric=True,
        use_pK=True,
    )
    K_post = nonlin_kprop(
        K_pre,
        nonlin_wick_coef=relu_wick_coef,
        k_max=k_max,
        kind=kind,
        factor=factor,
        use_pK=True,
    )
    return _tower_to_numpy(K_post)


def prod_paths(
    weights: list[np.ndarray], k: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Whitened radial MC → (final ReLU mean estimate, final pre-activations batch)."""
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    w0_fold = fold_w0_from_u(u, weights[0])
    h = np.maximum(x @ w0_fold, 0.0)
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    z_pre = h @ weights[-1]
    z_relu = np.maximum(z_pre, 0.0)
    return aggregate_stratified(z_relu, u), z_pre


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


def mc_final_kprop_mean(
    z_batch: np.ndarray,
    *,
    k_max: int,
    kind: Kind,
    factor: bool,
) -> np.ndarray:
    """G2: batch cumulants of final pre-activations → single relu_kprop."""
    z = torch.from_numpy(z_batch.astype(np.float32)).to(DEVICE)
    int_cond = get_int_cond(k_max)
    d_max = get_d_max(k_max, kind)
    ds = DS_cumulant(z, part_cond=int_cond, d_max=d_max, batch_size=min(4096, z.shape[0]))
    K_in = _ds_to_htower(ds, k_max, kind)
    K_post = nonlin_kprop(
        K_in,
        nonlin_wick_coef=relu_wick_coef,
        k_max=k_max,
        kind=kind,
        factor=factor,
        use_pK=True,
    )
    return _tower_to_numpy(K_post)


def run_g1(mlp: MLP, arms: list[tuple[str, int, bool]]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name, k_max, factor in arms:
        t0 = time.perf_counter()
        out[name] = kprop_stack_mean(
            mlp, k_max=k_max, kind=Kind.AUGMENT, factor=factor
        )
        dt = time.perf_counter() - t0
        print(f"    G1 {name}: {dt:.1f}s")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="2 seeds × 4 batches")
    parser.add_argument("--skip-g1", action="store_true", help="G2 only (kprop is slow)")
    parser.add_argument("--skip-g4", action="store_true", help="Skip K=4 arms")
    args = parser.parse_args()

    seeds = list(range(2 if args.quick else 5))
    batches = 4 if args.quick else 8
    k = _sample_count(BUDGET, WIDTH, DEPTH)

    g1_arms = [
        ("k3_factor_augment", 3, True),
    ]
    if not args.skip_g4:
        g1_arms.append(("k4_factor_augment", 4, True))

    g2_arms = [
        ("mc_k3_final_closure", 3, False),
    ]
    if not args.skip_g4:
        g2_arms.append(("mc_k4_final_closure", 4, False))

    print("=" * 72)
    print("Literature gates G1 / G2 (arXiv:2605.05179)")
    print("=" * 72)
    print(f"device={DEVICE}  k={k}  seeds={len(seeds)}  batches={batches}")
    print(f"G1 arms: {[a[0] for a in g1_arms]}")
    print(f"G2 arms: {[a[0] for a in g2_arms]}\n")

    truths: dict[int, tuple[list[np.ndarray], np.ndarray]] = {}
    for s in seeds:
        w = build_mlp(WIDTH, DEPTH, s)
        truths[s] = (w, truth_final(w, s))

    prod_mses: list[float] = []
    g1_mses: dict[str, list[float]] = {a[0]: [] for a in g1_arms}
    g2_mses: dict[str, list[float]] = {a[0]: [] for a in g2_arms}

    for si, s in enumerate(seeds):
        w, tr = truths[s]
        mlp = load_vendor_mlp(w) if not args.skip_g1 else None
        print(f"seed {s} ({si + 1}/{len(seeds)})")
        if not args.skip_g1 and mlp is not None:
            g1_est = run_g1(mlp, g1_arms)
            del mlp
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
        else:
            g1_est = {}

        for b in range(batches):
            seed = s * 10_000 + b * 17
            pred, z_pre = prod_paths(w, k, seed)
            prod_mses.append(float(np.mean((pred - tr) ** 2)))

            for name, k_max, factor in g2_arms:
                est = mc_final_kprop_mean(
                    z_pre, k_max=k_max, kind=Kind.AUGMENT, factor=factor
                )
                g2_mses[name].append(float(np.mean((est - tr) ** 2)))

        if not args.skip_g1:
            for name in g1_est:
                g1_mses[name].append(float(np.mean((g1_est[name] - tr) ** 2)))

    prod_mean = float(np.mean(prod_mses))
    print(f"\n{'method':>24} {'mean MSE':>12} {'vs prod':>10}")
    print("-" * 50)
    print(f"{'prod (radial IS)':>24} {prod_mean:>12.3e} {1.0:>10.3f}x")

    if not args.skip_g1:
        print("\n--- G1: full-stack kprop ---")
        for name in g1_mses:
            m = float(np.mean(g1_mses[name]))
            print(f"{name:>24} {m:>12.3e} {m / prod_mean:>10.3f}x")

    print("\n--- G2: MC prefix + final cumulant closure ---")
    for name in g2_mses:
        m = float(np.mean(g2_mses[name]))
        print(f"{name:>24} {m:>12.3e} {m / prod_mean:>10.3f}x")

    # Prior K=3 reference from EXPERIMENTS.md §902-916 @ depth=32
    ref_k3 = 1.22e-5
    print(f"\n(prior K=3 factorized benchmark: {ref_k3:.3e} MSE, 5 seeds @ k=9104)")

    best_g1 = min(
        (float(np.mean(g1_mses[n])) for n in g1_mses),
        default=prod_mean * 999,
    )
    best_g2 = min(float(np.mean(g2_mses[n])) for n in g2_mses)

    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    if not args.skip_g1:
        if best_g1 < PASS_RATIO * prod_mean:
            print(f"  G1 OPEN — best full-stack {best_g1 / prod_mean:.3f}x prod")
        else:
            print(
                f"  G1 CLOSED — K=4 (and K=3 re-check) do not beat prod "
                f"(best {best_g1 / prod_mean:.3f}x @ k={k})."
            )
    if best_g2 < PASS_RATIO * prod_mean:
        print(f"  G2 OPEN — MC+cumulant final closure {best_g2 / prod_mean:.3f}x prod")
    else:
        print(
            f"  G2 CLOSED — MC prefix + final kprop closure does not beat prod "
            f"(best {best_g2 / prod_mean:.3f}x)."
        )


if __name__ == "__main__":
    main()
