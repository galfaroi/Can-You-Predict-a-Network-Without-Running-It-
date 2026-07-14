"""Per-MLP adaptive L0 radial IS from honest clues (no truth at deploy time).

Motivation: error varies across MLPs (truth_var ρ≈0.76 with adj). Static L0 tilt
cannot match every network. This gate tests oracle ceilings and deployable rules
using only weight matrices and/or a small pilot forward.

Arms @ fixed total budget (k≈9942; pilot arms tax k_main = k − k_pilot):

  prod                     — static equal tertiles (current)
  oracle_tv_tail           — truth_var > cal_p70 → tail boundary π=[0.20,0.35,0.45]
  oracle_tv_head           — truth_var > cal_p70 → head boundary π=[0.40,0.35,0.25]
  oracle_yvar_tail         — full-batch y_var > cal_p70 → tail (cheating upper bound)
  honest_pilot_yvar_tail   — 2% pilot; high pilot y_var → tail on k_main
  honest_pilot_yvar_head   — 2% pilot; high pilot y_var → head on k_main
  honest_pilot_h30_tail    — 2% pilot; high mean ||h_30|| → tail
  honest_pilot_lev_tail    — 2% pilot; high pair leverage → tail
  honest_w0cond_tail       — w0_cond > cal_p70 → tail (weight-only, zero pilot tax)
  honest_w0cond_head       — w0_cond > cal_p70 → head
  honest_combo_score       — z(pilot y_var) + z(w0_cond) > 0 → tail else head
  honest_pilot_gamma_hi    — high pilot y_var → γ=1.10 within equal tertiles
  honest_pilot_gamma_lo    — high pilot y_var → γ=0.90 within equal tertiles

Promotion bar: honest arm ≤0.95× prod mean MSE @ 20×20 → grader candidate.

Run:
  .venv/bin/python scripts/gate_adaptive_l0.py --quick
  .venv/bin/python scripts/gate_adaptive_l0.py --seeds 20 --batches 20
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import flopscope.numpy as fnp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from estimator import (  # noqa: E402
    _WHITEN_FIXED_FLOPS,
    _cov_einsum_flops,
    _radial_is_weights,
    _sample_count,
    _sample_radial_antithetic,
    _weighted_mean_antithetic,
    _whiten_fold,
)
from gate_l0_phase2 import forward_y_and_penultimate, sample_radial_custom  # noqa: E402
from gate_radial_strata import adj_proxy, truth_final  # noqa: E402
from local_engine import build_mlp  # noqa: E402
from qmc_helpers import _LAMBDA_FLOPS_PER_SEC  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
N_TRUTH = 100_000
CHUNK = 20_000
PASS_RATIO = 0.95
WIN_BAND = 0.03
RM_S = 0.0
CAL_FRAC = 0.70
PILOT_FRAC = 0.02

PIS_EQ = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
PIS_TAIL = np.array([0.20, 0.35, 0.45], dtype=np.float64)
PIS_HEAD = np.array([0.40, 0.35, 0.25], dtype=np.float64)
GAMMA_HI = 1.10
GAMMA_LO = 0.90


def per_sample_flops() -> int:
    return DEPTH * (2 * WIDTH * WIDTH + WIDTH)


def even_k(k: int) -> int:
    k = int(max(32, min(1_000_000, k)))
    return k - (k & 1)


def flops_for_k(k: int) -> int:
    return _WHITEN_FIXED_FLOPS + _cov_einsum_flops(k, WIDTH) + k * per_sample_flops()


def to_fnp_weights(weights: list[np.ndarray]) -> list[fnp.ndarray]:
    return [fnp.asarray(w, dtype=fnp.float32) for w in weights]


def forward_final_y(wf: list[fnp.ndarray], x: fnp.ndarray) -> fnp.ndarray:
    h = _whiten_fold(x, wf[0])
    for w in wf[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
    return fnp.maximum(h @ wf[-1], 0.0)


def batch_y_var(y: np.ndarray) -> float:
    return float(np.var(y))


def pair_scalar(y: np.ndarray) -> np.ndarray:
    n = y.shape[0] // 2
    return np.mean(y[:n] + y[n:], axis=1)


def weight_features(weights: list[np.ndarray]) -> dict[str, float]:
    w0 = weights[0]
    s = np.linalg.svd(w0, compute_uv=False)
    s = np.maximum(s, 1e-12)
    return {
        "w0_cond": float(s[0] / s[-1]),
        "w0_smax": float(s[0]),
        "w_last_fro": float(np.linalg.norm(weights[-1], ord="fro")),
        "weight_fro_sum": float(sum(np.linalg.norm(w, ord="fro") for w in weights)),
    }


@dataclass
class PilotDiag:
    yvar: float
    h30_norm: float
    pair_lev: float
    k_pilot: int
    k_main: int


def pilot_diag(wf: list[fnp.ndarray], k_total: int, seed: int) -> PilotDiag:
    k_pilot = even_k(max(int(round(PILOT_FRAC * k_total)), 32))
    k_pilot = min(k_pilot, k_total - 64)
    k_main = even_k(k_total - k_pilot)
    rng = fnp.random.default_rng(seed)
    x = _sample_radial_antithetic(rng, k_pilot, WIDTH)
    y, h_pen = forward_y_and_penultimate(wf, x)
    y_np = np.asarray(y, dtype=np.float64)
    h_np = np.asarray(h_pen, dtype=np.float64)
    return PilotDiag(
        yvar=batch_y_var(y_np),
        h30_norm=float(np.mean(np.linalg.norm(h_np, axis=1))),
        pair_lev=float(np.max(np.abs(pair_scalar(y_np)))),
        k_pilot=k_pilot,
        k_main=k_main,
    )


def run_tilt(
    wf: list[fnp.ndarray],
    k: int,
    seed: int,
    *,
    pis: np.ndarray,
    gamma: float,
) -> np.ndarray:
    rng = fnp.random.default_rng(seed)
    x, w = sample_radial_custom(rng, k, pis=pis, gamma=gamma)
    y = forward_final_y(wf, x)
    return np.asarray(_weighted_mean_antithetic(y, w), dtype=np.float64)


def run_prod(wf: list[fnp.ndarray], k: int, seed: int) -> np.ndarray:
    return run_tilt(wf, k, seed, pis=PIS_EQ, gamma=1.0)


@dataclass
class CalThresholds:
    truth_var: float
    yvar: float
    h30_norm: float
    pair_lev: float
    w0_cond: float


def calibrate(seeds: list[int], k: int, wf_cache: dict[int, list[fnp.ndarray]], truths: dict[int, np.ndarray]) -> CalThresholds:
    tv, yv, h30, lev, wc = [], [], [], [], []
    for s in seeds:
        wf = wf_cache[s]
        w_np = [np.asarray(w, np.float64) for w in build_mlp(WIDTH, DEPTH, s).weights]
        wc.append(weight_features(w_np)["w0_cond"])
        tv.append(float(np.var(truths[s])))
        for b in range(3):
            d = pilot_diag(wf, k, s * 10_000 + b * 17)
            yv.append(d.yvar)
            h30.append(d.h30_norm)
            lev.append(d.pair_lev)
    return CalThresholds(
        truth_var=float(np.quantile(tv, CAL_FRAC)),
        yvar=float(np.quantile(yv, CAL_FRAC)),
        h30_norm=float(np.quantile(h30, CAL_FRAC)),
        pair_lev=float(np.quantile(lev, CAL_FRAC)),
        w0_cond=float(np.quantile(wc, CAL_FRAC)),
    )


@dataclass
class ArmSpec:
    name: str
    mode: str


def build_arms() -> list[ArmSpec]:
    return [
        ArmSpec("prod", "prod"),
        ArmSpec("oracle_tv_tail", "oracle_tv_tail"),
        ArmSpec("oracle_tv_head", "oracle_tv_head"),
        ArmSpec("oracle_yvar_tail", "oracle_yvar_tail"),
        ArmSpec("honest_pilot_yvar_tail", "honest_pilot_yvar_tail"),
        ArmSpec("honest_pilot_yvar_head", "honest_pilot_yvar_head"),
        ArmSpec("honest_pilot_h30_tail", "honest_pilot_h30_tail"),
        ArmSpec("honest_pilot_lev_tail", "honest_pilot_lev_tail"),
        ArmSpec("honest_w0cond_tail", "honest_w0cond_tail"),
        ArmSpec("honest_w0cond_head", "honest_w0cond_head"),
        ArmSpec("honest_combo_score", "honest_combo_score"),
        ArmSpec("honest_pilot_gamma_hi", "honest_pilot_gamma_hi"),
        ArmSpec("honest_pilot_gamma_lo", "honest_pilot_gamma_lo"),
    ]


def zscore(x: float, xs: list[float]) -> float:
    arr = np.asarray(xs, dtype=np.float64)
    sd = float(arr.std())
    if sd < 1e-12:
        return 0.0
    return (x - float(arr.mean())) / sd


def run_arm(
    arm: ArmSpec,
    wf: list[fnp.ndarray],
    w_np: list[np.ndarray],
    k: int,
    seed: int,
    *,
    truth: np.ndarray,
    cal: CalThresholds,
    cal_pilot_yvar: list[float],
    cal_w0_cond: list[float],
) -> tuple[np.ndarray, int]:
    """Return (pred, flops_used)."""
    if arm.mode == "prod":
        return run_prod(wf, k, seed), flops_for_k(k)

    if arm.mode == "oracle_yvar_tail":
        rng = fnp.random.default_rng(seed)
        x = _sample_radial_antithetic(rng, k, WIDTH)
        y = forward_final_y(wf, x)
        yv = batch_y_var(np.asarray(y))
        pis = PIS_TAIL if yv > cal.yvar else PIS_EQ
        return run_tilt(wf, k, seed + 1, pis=pis, gamma=1.0), flops_for_k(k) + k * per_sample_flops()

    if arm.mode.startswith("oracle_tv"):
        tv = float(np.var(truth))
        high = tv > cal.truth_var
        pis = PIS_TAIL if (arm.mode.endswith("_tail") and high) else PIS_HEAD if (arm.mode.endswith("_head") and high) else PIS_EQ
        if arm.mode.endswith("_head") and not high:
            pis = PIS_EQ
        elif arm.mode.endswith("_tail") and not high:
            pis = PIS_EQ
        return run_tilt(wf, k, seed, pis=pis, gamma=1.0), flops_for_k(k)

    if arm.mode == "honest_w0cond_tail":
        wc = weight_features(w_np)["w0_cond"]
        pis = PIS_TAIL if wc > cal.w0_cond else PIS_EQ
        return run_tilt(wf, k, seed, pis=pis, gamma=1.0), flops_for_k(k)

    if arm.mode == "honest_w0cond_head":
        wc = weight_features(w_np)["w0_cond"]
        pis = PIS_HEAD if wc > cal.w0_cond else PIS_EQ
        return run_tilt(wf, k, seed, pis=pis, gamma=1.0), flops_for_k(k)

    # pilot-based arms share probe
    diag = pilot_diag(wf, k, seed)
    f_probe = flops_for_k(diag.k_pilot)
    k_main = diag.k_main
    f_main = flops_for_k(k_main)
    main_seed = seed + 7

    if arm.mode == "honest_pilot_yvar_tail":
        pis = PIS_TAIL if diag.yvar > cal.yvar else PIS_EQ
        return run_tilt(wf, k_main, main_seed, pis=pis, gamma=1.0), f_probe + f_main

    if arm.mode == "honest_pilot_yvar_head":
        pis = PIS_HEAD if diag.yvar > cal.yvar else PIS_EQ
        return run_tilt(wf, k_main, main_seed, pis=pis, gamma=1.0), f_probe + f_main

    if arm.mode == "honest_pilot_h30_tail":
        pis = PIS_TAIL if diag.h30_norm > cal.h30_norm else PIS_EQ
        return run_tilt(wf, k_main, main_seed, pis=pis, gamma=1.0), f_probe + f_main

    if arm.mode == "honest_pilot_lev_tail":
        pis = PIS_TAIL if diag.pair_lev > cal.pair_lev else PIS_EQ
        return run_tilt(wf, k_main, main_seed, pis=pis, gamma=1.0), f_probe + f_main

    if arm.mode == "honest_pilot_gamma_hi":
        gamma = GAMMA_HI if diag.yvar > cal.yvar else 1.0
        return run_tilt(wf, k_main, main_seed, pis=PIS_EQ, gamma=gamma), f_probe + f_main

    if arm.mode == "honest_pilot_gamma_lo":
        gamma = GAMMA_LO if diag.yvar > cal.yvar else 1.0
        return run_tilt(wf, k_main, main_seed, pis=PIS_EQ, gamma=gamma), f_probe + f_main

    if arm.mode == "honest_combo_score":
        wc = weight_features(w_np)["w0_cond"]
        score = zscore(diag.yvar, cal_pilot_yvar) + zscore(wc, cal_w0_cond)
        pis = PIS_TAIL if score > 0.0 else PIS_HEAD
        return run_tilt(wf, k_main, main_seed, pis=pis, gamma=1.0), f_probe + f_main

    raise ValueError(arm.mode)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--batches", type=int, default=20)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    seeds = list(range(3 if args.quick else args.seeds))
    batches = 3 if args.quick else args.batches
    k = _sample_count(BUDGET, WIDTH, DEPTH)
    f_prod = flops_for_k(k)
    arms = build_arms()

    print("=" * 92)
    print("Adaptive L0 gate — per-MLP honest clues vs static prod radial IS")
    print("=" * 92)
    print(f"k={k}  prod F/B={f_prod / BUDGET:.4f}  pilot_frac={PILOT_FRAC}  cal_p={CAL_FRAC}")
    print(f"seeds={len(seeds)}  batches={batches}  pass bar ≤{PASS_RATIO:.2f}× prod MSE\n")

    truths: dict[int, np.ndarray] = {}
    wf_cache: dict[int, list[fnp.ndarray]] = {}
    w_np_cache: dict[int, list[np.ndarray]] = {}
    for s in seeds:
        w = [np.asarray(x, np.float64) for x in build_mlp(WIDTH, DEPTH, s).weights]
        w_np_cache[s] = w
        truths[s] = truth_final(w, s)
        wf_cache[s] = to_fnp_weights(w)

    cal_seeds = seeds[: max(3, min(20, len(seeds)))]
    cal = calibrate(cal_seeds, k, wf_cache, truths)
    cal_pilot_yvar: list[float] = []
    cal_w0_cond: list[float] = []
    for s in cal_seeds:
        cal_w0_cond.append(weight_features(w_np_cache[s])["w0_cond"])
        for b in range(3):
            cal_pilot_yvar.append(pilot_diag(wf_cache[s], k, s * 10_000 + b * 17).yvar)

    print(
        f"Cal thresholds (p{int(CAL_FRAC * 100)} on {len(cal_seeds)} seeds): "
        f"truth_var={cal.truth_var:.3e}  pilot_yvar={cal.yvar:.3e}  "
        f"h30={cal.h30_norm:.3f}  pair_lev={cal.pair_lev:.3e}  w0_cond={cal.w0_cond:.2f}\n"
    )

    mses: dict[str, list[float]] = {a.name: [] for a in arms}
    adjs: dict[str, list[float]] = {a.name: [] for a in arms}
    t0 = time.perf_counter()

    for s in seeds:
        wf = wf_cache[s]
        w_np = w_np_cache[s]
        tr = truths[s]
        for b in range(batches):
            batch_seed = s * 10_000 + b * 17
            for arm in arms:
                pred, flops = run_arm(
                    arm,
                    wf,
                    w_np,
                    k,
                    batch_seed,
                    truth=tr,
                    cal=cal,
                    cal_pilot_yvar=cal_pilot_yvar,
                    cal_w0_cond=cal_w0_cond,
                )
                mse = float(np.mean((pred - tr) ** 2))
                mses[arm.name].append(mse)
                adjs[arm.name].append(adj_proxy(mse, flops, RM_S))

    prod_mse = float(np.mean(mses["prod"]))
    prod_adj = float(np.mean(adjs["prod"]))

    print(f"{'arm':>26} {'MSE':>11} {'MSE/prod':>9} {'adj/prod':>9} {'wins':>8}")
    print("-" * 78)
    promote: list[str] = []
    for arm in arms:
        mse = float(np.mean(mses[arm.name]))
        adj = float(np.mean(adjs[arm.name]))
        ratio = mse / prod_mse if prod_mse else float("nan")
        adj_ratio = adj / prod_adj if prod_adj else float("nan")
        wins = 0
        if arm.name != "prod" and not arm.name.startswith("oracle"):
            for si, ss in enumerate(seeds):
                prod_s = float(np.mean(mses["prod"][si * batches : (si + 1) * batches]))
                arm_s = float(np.mean(mses[arm.name][si * batches : (si + 1) * batches]))
                if arm_s < prod_s * (1.0 - WIN_BAND):
                    wins += 1
        wins_s = "—" if arm.name == "prod" or arm.name.startswith("oracle") else f"{wins}/{len(seeds)}"
        tag = " *" if arm.name != "prod" and not arm.name.startswith("oracle") and ratio <= PASS_RATIO else ""
        print(f"{arm.name:>26} {mse:>11.3e} {ratio:>8.3f}x {adj_ratio:>8.3f}x {wins_s:>8}{tag}")

    print(f"\nElapsed {time.perf_counter() - t0:.1f}s")
    print("\n" + "=" * 92)
    print("VERDICT")
    print("=" * 92)

    oracle_best = min(
        ((a.name, float(np.mean(mses[a.name])) / prod_mse) for a in arms if a.name.startswith("oracle")),
        key=lambda t: t[1],
        default=("none", 1.0),
    )
    honest_best = min(
        (
            (a.name, float(np.mean(mses[a.name])) / prod_mse)
            for a in arms
            if a.name != "prod" and not a.name.startswith("oracle")
        ),
        key=lambda t: t[1],
        default=("none", 1.0),
    )
    print(f"  Oracle ceiling: {oracle_best[0]} @ {oracle_best[1]:.3f}× prod MSE")
    print(f"  Best honest:    {honest_best[0]} @ {honest_best[1]:.3f}× prod MSE")

    for arm in arms:
        if arm.name == "prod" or arm.name.startswith("oracle"):
            continue
        if float(np.mean(mses[arm.name])) / prod_mse <= PASS_RATIO:
            promote.append(arm.name)

    if promote:
        for name in promote:
            print(f"  {name}: PASS — build fnp estimator + grader A/B")
    else:
        print("  No honest arm clears ≤0.95× — adaptive L0 CLOSED at this clue set")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
