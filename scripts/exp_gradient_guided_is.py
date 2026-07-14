"""Gradient-guided IS (G2IS) gate — oracle + honest split vs production radial IS.

Honest split (default for leaderboard hunt):
  - Pilot k_pilot=200: Gram/Krylov directions V from ∇(1^T f); NEVER in main aggregate.
  - Main k_main≈9000: sample q(z)=N(0,I+αVV^T), IS weights p/q with p=N(0,I).
  - Budget: 200×(1 fwd + 2 back) + 9000 fwd = 9600 forward-equiv units.

Humble-win arms (same total budget where noted):
  - ``iid_z9600``: no pilot; iid antithetic z@W0 @ k_total (α=0 without pilot tax).
  - ``iid_fold9600``: fold-Cholesky from batch u; z~N(0,I); x=zL^T @ W0_fold.
  - ``g2is_split_a0_r6``: honest split, α=0 (tilt off; pilot still pays backprop).

Run:
  .venv-kprop/bin/python scripts/exp_gradient_guided_is.py --mode split
  .venv-kprop/bin/python scripts/exp_gradient_guided_is.py --mode both --force-split
  .venv-kprop/bin/python scripts/exp_gradient_guided_is.py --quick --mode split
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

try:
    import torch
    import torch.nn as nn
except ImportError as exc:
    raise SystemExit(
        "PyTorch required.\n"
        "Run: .venv-kprop/bin/python scripts/exp_gradient_guided_is.py\n"
        f"({exc})"
    ) from exc

_WHITEN_FIXED_FLOPS = 50_397_439
_LAMBDA_FLOPS_PER_SEC = 1e11


def _cov_einsum_flops(k: int, width: int) -> int:
    return (k // 2) * width * width


def build_mlp_weights(width: int, depth: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    scale = (2.0 / width) ** 0.5
    return [rng.standard_normal((width, width)).astype(np.float64) * scale for _ in range(depth)]


WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
K_TOTAL = 9600
K_PILOT = 200
BACKPROP_FORWARD_RATIO = 2.0
RANKS = (3, 6, 12)
ALPHA_GRID = (0.0, 0.25, 0.5, 1.0, 2.0)
ALPHA_GRID_TILT = (0.25, 0.5, 1.0, 2.0)
N_STRATA = 3
STRAT_PI = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
PASS_ORACLE = 0.85
PASS_HONEST = 0.97
WIN_BAND = 0.03
_CHI2_Q1 = float(chi2.ppf(1 / 3, WIDTH))
_CHI2_Q2 = float(chi2.ppf(2 / 3, WIDTH))


class RunMode(str, Enum):
    ORACLE = "oracle"
    SPLIT = "split"


class GradMode(str, Enum):
    GRAM = "gram"
    FULL = "full"


@dataclass
class WhitenBatch:
    """Shared fold-Cholesky state from production half-batch ``u``."""

    u: np.ndarray
    L: np.ndarray
    w0_fold: np.ndarray


@dataclass
class G2ISConfig:
    rank: int = 6
    alpha: float | None = None
    mode: RunMode = RunMode.SPLIT
    grad_mode: GradMode = GradMode.GRAM


@dataclass
class ArmStats:
    mses: list[float] = field(default_factory=list)
    ess: list[float] = field(default_factory=list)
    per_seed_ratio: list[float] = field(default_factory=list)


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def even_k(k: int) -> int:
    k = int(max(32, min(1_000_000, k)))
    return k - (k & 1)


def k_main_from_budget(k_total: int, k_pilot: int) -> int:
    pilot_cost = int(k_pilot * (1 + BACKPROP_FORWARD_RATIO))
    return even_k(max(32, k_total - pilot_cost))


def chi2_tertile_masks(r2: np.ndarray) -> list[np.ndarray]:
    return [r2 <= _CHI2_Q1, (r2 > _CHI2_Q1) & (r2 <= _CHI2_Q2), r2 > _CHI2_Q2]


def sample_radial_u(rng: np.random.Generator, n: int) -> np.ndarray:
    base, rem = divmod(n, N_STRATA)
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
    return u


def whitening_from_u(u: np.ndarray, w0: np.ndarray) -> WhitenBatch:
    cov = (u.T @ u) / float(u.shape[0])
    L = np.linalg.cholesky(cov + np.eye(WIDTH, dtype=np.float64) * 1e-6)
    w0_fold = np.linalg.solve(L.T, w0)
    return WhitenBatch(u=u, L=L, w0_fold=w0_fold)


def sample_radial_antithetic(rng: np.random.Generator, k: int) -> tuple[np.ndarray, np.ndarray]:
    u = sample_radial_u(rng, k // 2)
    return np.vstack([u, -u]), u


def radial_is_weights(u: np.ndarray) -> np.ndarray:
    n = u.shape[0]
    r2 = np.sum(u * u, axis=1)
    w = np.zeros(n, dtype=np.float64)
    for pi, mask in zip(STRAT_PI, chi2_tertile_masks(r2)):
        nh = int(np.count_nonzero(mask))
        if nh > 0:
            w[mask] = pi * n / nh
    return w


def forward_numpy(weights: list[np.ndarray], x: np.ndarray, w0: np.ndarray) -> np.ndarray:
    h = np.maximum(x @ w0, 0.0)
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    return np.maximum(h @ weights[-1], 0.0)


class _TorchMLP(nn.Module):
    def __init__(self, layers: list[nn.Linear]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = z
        for lin in self.layers[:-1]:
            h = torch.relu(lin(h))
        return torch.relu(self.layers[-1](h))


def _build_torch_mlp(weights: list[np.ndarray], device: torch.device) -> _TorchMLP:
    layers: list[nn.Linear] = []
    for w in weights:
        lin = nn.Linear(WIDTH, WIDTH, bias=False)
        lin.weight = nn.Parameter(torch.tensor(w.T, dtype=torch.float64, device=device))
        layers.append(lin)
    return _TorchMLP(layers).to(device)


def pilot_scalar_gradients(model: _TorchMLP, z: np.ndarray, device: torch.device) -> np.ndarray:
    rows: list[np.ndarray] = []
    for i in range(z.shape[0]):
        zi = torch.tensor(z[i : i + 1], dtype=torch.float64, device=device, requires_grad=True)
        model(zi).sum().backward()
        rows.append(zi.grad.detach().cpu().numpy().reshape(-1))
    return np.stack(rows, axis=0)


def pilot_jacobian_rows(model: _TorchMLP, z: np.ndarray, device: torch.device) -> np.ndarray:
    z_t = torch.tensor(z, dtype=torch.float64, device=device)

    def single(inp: torch.Tensor) -> torch.Tensor:
        return model(inp.unsqueeze(0)).squeeze(0)

    jac = torch.vmap(torch.func.jacrev(single))(z_t)
    return jac.reshape(-1, WIDTH).detach().cpu().numpy()


def directions_from_gram(G_rows: np.ndarray, rank: int) -> np.ndarray:
    n = G_rows.shape[0]
    if n <= rank:
        q, _ = np.linalg.qr(G_rows.T)
        return q[:, :rank]
    K = G_rows @ G_rows.T
    evals, evecs = np.linalg.eigh(K)
    order = np.argsort(evals)[::-1]
    V = G_rows.T @ evecs[:, order[:rank]]
    q, _ = np.linalg.qr(V)
    return q[:, :rank]


def extract_directions(
    model: _TorchMLP,
    z_pilot: np.ndarray,
    rank: int,
    device: torch.device,
    grad_mode: GradMode,
) -> np.ndarray:
    rows = (
        pilot_jacobian_rows(model, z_pilot, device)
        if grad_mode is GradMode.FULL
        else pilot_scalar_gradients(model, z_pilot, device)
    )
    return directions_from_gram(rows, rank)


def sample_iid_antithetic_z(rng: np.random.Generator, k: int) -> np.ndarray:
    m = k // 2
    u = rng.standard_normal((m, WIDTH))
    return np.vstack([u, -u])


def sample_tilted_antithetic(rng: np.random.Generator, k: int, V: np.ndarray, alpha: float) -> np.ndarray:
    m = k // 2
    r = V.shape[1]
    u = rng.standard_normal((m, WIDTH))
    w = rng.standard_normal((m, r))
    z_half = u + np.sqrt(max(alpha, 0.0)) * (w @ V.T)
    return np.vstack([z_half, -z_half])


def log_is_weights(z: np.ndarray, V: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0.0:
        return np.zeros(z.shape[0], dtype=np.float64)
    r = V.shape[1]
    vtz = z @ V
    sq = np.sum(vtz * vtz, axis=1)
    return -0.5 * (alpha / (1.0 + alpha)) * sq + 0.5 * r * np.log1p(alpha)


def ess_from_log_weights(log_w: np.ndarray) -> tuple[float, float]:
    lw = log_w - np.max(log_w)
    w = np.exp(lw)
    s1 = float(np.sum(w))
    s2 = float(np.sum(w * w))
    ess = (s1 * s1) / max(s2, 1e-30)
    return ess, ess / len(w)


def pick_alpha_on_pilot(
    z_pilot: np.ndarray,
    V: np.ndarray,
    alphas: tuple[float, ...] = ALPHA_GRID_TILT,
) -> tuple[float, float]:
    best_a, best_ess = alphas[0], -1.0
    for a in alphas:
        _, ess_n = ess_from_log_weights(log_is_weights(z_pilot, V, a))
        if ess_n > best_ess:
            best_ess = ess_n
            best_a = a
    return best_a, best_ess


def weighted_mean(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    return (y * w[:, None]).sum(0) / w.sum()


def _g2is_core(
    weights: list[np.ndarray],
    rng: np.random.Generator,
    cfg: G2ISConfig,
    *,
    k_total: int,
    k_pilot: int,
    device: torch.device,
    wb: WhitenBatch | None = None,
) -> tuple[np.ndarray, float, float]:
    w0 = weights[0]
    model = _build_torch_mlp(weights, device)
    alpha_fixed = cfg.alpha if cfg.alpha in ALPHA_GRID else None

    if cfg.mode is RunMode.SPLIT:
        n_pilot = even_k(min(k_pilot, k_total // 4))
        k_main = k_main_from_budget(k_total, n_pilot)
        z_pilot = sample_iid_antithetic_z(rng, n_pilot)
        V = extract_directions(model, z_pilot, cfg.rank, device, cfg.grad_mode)
        alpha = alpha_fixed if alpha_fixed is not None else pick_alpha_on_pilot(z_pilot, V)[0]
        z_eval = sample_tilted_antithetic(rng, k_main, V, alpha)
    else:
        k_main = k_total
        z_eval = sample_iid_antithetic_z(rng, k_total)
        n_fit = even_k(min(k_pilot, z_eval.shape[0] // 4))
        z_fit = z_eval[:n_fit]
        V = extract_directions(model, z_fit, cfg.rank, device, cfg.grad_mode)
        alpha = alpha_fixed if alpha_fixed is not None else pick_alpha_on_pilot(z_fit, V)[0]

    log_w = log_is_weights(z_eval, V, alpha)
    ess, ess_norm = ess_from_log_weights(log_w)
    w = np.exp(log_w - np.max(log_w))

    if wb is not None:
        x = z_eval @ wb.L.T
        y = forward_numpy(weights, x, wb.w0_fold)
    else:
        y = forward_numpy(weights, z_eval, w0)

    return weighted_mean(y, w), ess, ess_norm


def estimate_g2is(
    weights: list[np.ndarray],
    seed: int,
    cfg: G2ISConfig,
    *,
    k_total: int = K_TOTAL,
    k_pilot: int = K_PILOT,
    device: torch.device | None = None,
    wb: WhitenBatch | None = None,
) -> tuple[np.ndarray, float, float]:
    rng = np.random.default_rng(seed)
    return _g2is_core(
        weights, rng, cfg, k_total=k_total, k_pilot=k_pilot, device=device or torch.device("cpu"), wb=wb
    )


def estimate_iid_z(
    weights: list[np.ndarray],
    k: int,
    seed: int,
    *,
    wb: WhitenBatch | None = None,
) -> np.ndarray:
    """No pilot — full budget on iid antithetic (humble baseline)."""
    rng = np.random.default_rng(seed)
    z = sample_iid_antithetic_z(rng, k)
    if wb is not None:
        return forward_numpy(weights, z @ wb.L.T, wb.w0_fold).mean(0)
    return forward_numpy(weights, z, weights[0]).mean(0)


def estimate_prod(
    weights: list[np.ndarray],
    k: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x, u = sample_radial_antithetic(rng, k)
    wb = whitening_from_u(u, weights[0])
    y = forward_numpy(weights, x, wb.w0_fold)
    w_half = radial_is_weights(u)
    w_full = np.concatenate([w_half, w_half])
    return weighted_mean(y, w_full)


def flops_prod(k: int) -> int:
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def flops_g2is(k_total: int, k_pilot: int) -> int:
    back = int(k_pilot * BACKPROP_FORWARD_RATIO * per_sample_flops())
    return flops_prod(k_total) + back


def adj_proxy(mse: float, flops: int, rm_s: float = 0.0) -> float:
    util = (flops + _LAMBDA_FLOPS_PER_SEC * rm_s) / BUDGET
    return mse * max(0.1, util)


def truth_final(weights: list[np.ndarray], seed: int, n_truth: int, chunk: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 9000)
    acc = np.zeros(WIDTH, dtype=np.float64)
    done = 0
    while done < n_truth:
        b = min(chunk, n_truth - done)
        x = rng.standard_normal((b, WIDTH))
        acc += forward_numpy(weights, x, weights[0]).sum(0)
        done += b
    return acc / n_truth


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--mode", choices=("oracle", "split", "both"), default="split")
    p.add_argument(
        "--force-split",
        action="store_true",
        help="with --mode both, run split even if oracle fails gate",
    )
    p.add_argument("--grad-mode", choices=("gram", "full"), default="gram")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--k-total", type=int, default=K_TOTAL)
    p.add_argument("--k-pilot", type=int, default=K_PILOT)
    return p.parse_args()


def arms_for_mode(mode: RunMode) -> list[str]:
    prefix = f"g2is_{mode.value}"
    arms = [
        "prod",
        "prod_kmain",
        "iid_z9600",
        "iid_fold9600",
        f"{prefix}_a0_r6",
    ]
    for r in RANKS:
        arms.append(f"{prefix}_r{r}")
    return arms


def run_gate(
    *,
    mode: RunMode,
    grad_mode: GradMode,
    seeds: list[int],
    batches: int,
    truths: dict[int, np.ndarray],
    weights_map: dict[int, list[np.ndarray]],
    k_total: int,
    k_pilot: int,
    device: torch.device,
) -> tuple[dict[str, ArmStats], float]:
    k_main = k_main_from_budget(k_total, even_k(min(k_pilot, k_total // 4)))
    arm_names = arms_for_mode(mode)
    arms: dict[str, ArmStats] = {n: ArmStats() for n in arm_names}

    n_calls = len(seeds) * batches * len(arm_names)
    t0 = time.perf_counter()

    for si, s in enumerate(seeds):
        print(f"  seed {s} ({si + 1}/{len(seeds)}) mode={mode.value}...", flush=True)
        w = weights_map[s]
        tr = truths[s]
        seed_mse: dict[str, list[float]] = {n: [] for n in arm_names}

        for b in range(batches):
            batch_seed = s * 10_000 + b * 17

            mu_p = estimate_prod(w, k_total, batch_seed)
            arms["prod"].mses.append(m_p := float(np.mean((mu_p - tr) ** 2)))
            seed_mse["prod"].append(m_p)

            mu_pk = estimate_prod(w, k_main, batch_seed + 1)
            arms["prod_kmain"].mses.append(m_pk := float(np.mean((mu_pk - tr) ** 2)))
            seed_mse["prod_kmain"].append(m_pk)

            rng_wb = np.random.default_rng(batch_seed + 999)
            u_cov = sample_radial_u(rng_wb, k_total // 2)
            wb = whitening_from_u(u_cov, w[0])

            mu_iid = estimate_iid_z(w, k_total, batch_seed + 2)
            arms["iid_z9600"].mses.append(m_iid := float(np.mean((mu_iid - tr) ** 2)))
            seed_mse["iid_z9600"].append(m_iid)

            mu_fold = estimate_iid_z(w, k_total, batch_seed + 3, wb=wb)
            arms["iid_fold9600"].mses.append(m_fold := float(np.mean((mu_fold - tr) ** 2)))
            seed_mse["iid_fold9600"].append(m_fold)

            for r in RANKS:
                name = f"g2is_{mode.value}_r{r}"
                mu, _, ess_n = estimate_g2is(
                    w,
                    batch_seed + 100 + r,
                    G2ISConfig(rank=r, mode=mode, grad_mode=grad_mode),
                    k_total=k_total,
                    k_pilot=k_pilot,
                    device=device,
                    wb=wb if mode is RunMode.SPLIT else None,
                )
                arms[name].mses.append(m := float(np.mean((mu - tr) ** 2)))
                arms[name].ess.append(ess_n)
                seed_mse[name].append(m)

            name0 = f"g2is_{mode.value}_a0_r6"
            mu0, _, ess_n0 = estimate_g2is(
                w,
                batch_seed + 200,
                G2ISConfig(rank=6, alpha=0.0, mode=mode, grad_mode=grad_mode),
                k_total=k_total,
                k_pilot=k_pilot,
                device=device,
                wb=wb if mode is RunMode.SPLIT else None,
            )
            arms[name0].mses.append(m0 := float(np.mean((mu0 - tr) ** 2)))
            arms[name0].ess.append(ess_n0)
            seed_mse[name0].append(m0)

        r_prod = float(np.mean(seed_mse["prod"]))
        for name in arm_names:
            if name == "prod":
                continue
            arms[name].per_seed_ratio.append(
                float(np.mean(seed_mse[name])) / r_prod if r_prod else float("nan")
            )

    return arms, (time.perf_counter() - t0) / max(n_calls, 1)


def print_summary(
    arms: dict[str, ArmStats],
    mode: RunMode,
    seeds: list[int],
    k_total: int,
    k_pilot: int,
    rm: float,
) -> tuple[str, str, float]:
    ref_mse = float(np.mean(arms["prod"].mses))
    f_prod = flops_prod(k_total)
    ref_adj = adj_proxy(ref_mse, f_prod, rm)
    f_g2 = flops_g2is(k_total, k_pilot)
    k_main = k_main_from_budget(k_total, k_pilot)

    print("\n" + "=" * 96)
    print(f"Results — mode={mode.value}  k_total={k_total}  k_pilot={k_pilot}  k_main={k_main}")
    print("=" * 96)
    print(
        f"{'method':>22} {'mean MSE':>12} {'vs prod':>9} {'ESS/k':>8} "
        f"{'adj/prod':>9} {'wins':>7}"
    )
    print("-" * 96)

    rows: list[tuple[str, float, float, float, int]] = []
    for name, st in arms.items():
        mu = float(np.mean(st.mses))
        ratio = mu / ref_mse
        flops = f_prod if name in ("prod", "prod_kmain", "iid_z9600", "iid_fold9600") else f_g2
        adj_r = adj_proxy(mu, flops, rm) / ref_adj
        ess_m = float(np.mean(st.ess)) if st.ess else float("nan")
        ratios = np.array(st.per_seed_ratio) if st.per_seed_ratio else np.array([ratio])
        wins = int(np.sum(ratios < 1.0 - WIN_BAND))
        rows.append((name, ratio, adj_r, ess_m, wins))
        print(f"{name:>22} {mu:12.3e} {ratio:9.3f}x {ess_m:8.3f} {adj_r:9.3f}x {wins:>3}/{len(seeds)}")

    humble = [r for r in rows if r[0] in ("iid_z9600", "iid_fold9600", f"g2is_{mode.value}_a0_r6")]
    tilted = [r for r in rows if r[0].startswith(f"g2is_{mode.value}_r")]
    best_humble = min(humble, key=lambda r: r[1]) if humble else min(rows, key=lambda r: r[1])
    best_tilted = min(tilted, key=lambda r: r[1]) if tilted else ("none", 999.0, 999.0, 0.0, 0)

    worst = max(
        (float(np.max(st.per_seed_ratio)) for n, st in arms.items() if n != "prod" and st.per_seed_ratio),
        default=1.0,
    )
    print(f"\n  worst per-seed ratio: {worst:.3f}x")
    print(f"  best humble arm: {best_humble[0]} ({best_humble[1]:.3f}x vs prod, adj {best_humble[2]:.3f}x)")
    print(f"  best tilted arm: {best_tilted[0]} ({best_tilted[1]:.3f}x vs prod)")

    print("\n" + "=" * 96)
    print("VERDICT")
    print("=" * 96)
    improve = (1.0 - best_humble[1]) * 100.0
    if best_humble[1] <= PASS_HONEST and best_humble[2] <= PASS_HONEST:
        tag = "PASS"
        msg = f"{best_humble[0]}: MSE {best_humble[1]:.3f}x ({improve:.1f}% win) — grader A/B candidate."
    elif best_humble[1] <= 1.0 - WIN_BAND:
        tag = "MARGINAL"
        msg = f"{best_humble[0]}: MSE {best_humble[1]:.3f}x ({improve:.1f}%) — below 3% band but track."
    else:
        tag = "CLOSED"
        msg = f"best humble {best_humble[0]}: {best_humble[1]:.3f}x; tilt best {best_tilted[0]}: {best_tilted[1]:.3f}x"

    if mode is RunMode.ORACLE and best_tilted[1] > PASS_ORACLE:
        msg += " Oracle tilt fails ≥15% gate."

    print(f"  {tag} — {msg}")
    return tag, best_humble[0], best_humble[1]


def main() -> None:
    args = parse_args()
    if args.quick:
        args.seeds = min(args.seeds, 4)
        args.batches = min(args.batches, 4)
        n_truth, chunk = 60_000, 4096
    else:
        n_truth, chunk = 100_000, 4096

    k_total = even_k(args.k_total)
    k_pilot = even_k(min(args.k_pilot, k_total // 4))
    if args.quick:
        k_pilot = min(k_pilot, 64)
    seeds = list(range(args.seed_offset, args.seed_offset + args.seeds))
    device = torch.device("cpu")
    grad_mode = GradMode(args.grad_mode)
    k_main = k_main_from_budget(k_total, k_pilot)

    print("=" * 96)
    print("G2IS gate — honest split + humble-win arms")
    print("=" * 96)
    print(
        f"seeds={len(seeds)} batches={args.batches} k_total={k_total} "
        f"k_pilot={k_pilot} k_main={k_main} mode={args.mode}"
    )

    truths = {s: truth_final(build_mlp_weights(WIDTH, DEPTH, s), s, n_truth, chunk) for s in seeds}
    weights_map = {s: build_mlp_weights(WIDTH, DEPTH, s) for s in seeds}

    modes: list[RunMode] = []
    if args.mode in ("oracle", "both"):
        modes.append(RunMode.ORACLE)
    if args.mode in ("split", "both"):
        modes.append(RunMode.SPLIT)
    if args.mode == "split" and RunMode.SPLIT not in modes:
        modes.append(RunMode.SPLIT)

    oracle_open = False
    results: list[tuple[str, str, float, float]] = []

    for mode in modes:
        if mode is RunMode.SPLIT and args.mode == "both" and not oracle_open and not args.force_split:
            print("\nSkipping split (oracle failed gate). Use --force-split to run anyway.")
            continue
        print(f"\n--- mode={mode.value} ---")
        arms, rm = run_gate(
            mode=mode,
            grad_mode=grad_mode,
            seeds=seeds,
            batches=args.batches,
            truths=truths,
            weights_map=weights_map,
            k_total=k_total,
            k_pilot=k_pilot,
            device=device,
        )
        tag, best_name, best_ratio = print_summary(arms, mode, seeds, k_total, k_pilot, rm)
        if mode is RunMode.ORACLE and best_ratio <= PASS_ORACLE:
            oracle_open = True
        results.append((mode.value, tag, best_ratio, float(np.mean(arms["prod"].mses))))

    print("\n" + "=" * 96)
    print("LEADERBOARD HUNT SUMMARY")
    print("=" * 96)
    for m, tag, ratio, prod_mse in results:
        print(f"  {m:6s}  {tag:8s}  best_humble_ratio={ratio:.3f}x  prod_MSE={prod_mse:.3e}")


if __name__ == "__main__":
    main()
