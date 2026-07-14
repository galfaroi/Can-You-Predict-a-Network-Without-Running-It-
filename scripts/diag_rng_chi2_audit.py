"""Audit fnp RNG vs NumPy PCG and Wilson–Hilferty χ² ppf vs scipy.

Part A — RNG backend:
  Replicate production estimator in NumPy with ``np.random.default_rng(mlp.seed)``
  vs ``estimator.Estimator`` (fnp). Paired MSE over seeds × batches.

Part B — χ² ppf:
  Compare Wilson–Hilferty (prod) to ``scipy.stats.chi2.ppf`` on a grid and at
  tertile cutoffs; paired MSE when only the radial radius draw changes.

Run:
  python scripts/diag_rng_chi2_audit.py
  python scripts/diag_rng_chi2_audit.py --quick
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import flopscope as flops
import flopscope.numpy as fnp
import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from estimator import (  # noqa: E402
    Estimator,
    _CHI2_Q1,
    _CHI2_Q2,
    _N_STRATA,
    _chi2_ppf,
    _radial_is_weights,
    _sample_count,
    _sample_radial_antithetic,
    _weighted_mean_antithetic,
    _whiten_fold,
)
from local_engine import build_mlp  # noqa: E402

WIDTH, DEPTH = 256, 32
BUDGET = int(272e9)
N_TRUTH = 80_000
CHUNK = 20_000
BATCHES = 40
SCIPY_Q1 = float(chi2.ppf(1 / 3, WIDTH))
SCIPY_Q2 = float(chi2.ppf(2 / 3, WIDTH))


def truth_final(weights: list[np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 9000)
    acc = np.zeros(WIDTH, dtype=np.float64)
    done = 0
    while done < N_TRUTH:
        b = min(CHUNK, N_TRUTH - done)
        x = rng.standard_normal((b, WIDTH))
        h = np.maximum(x @ weights[0], 0.0)
        for w in weights[1:-1]:
            h = np.maximum(h @ w, 0.0)
        acc += np.maximum(h @ weights[-1], 0.0).sum(0)
        done += b
    return acc / N_TRUTH


def fold_w0_from_u(u: np.ndarray, w0: np.ndarray) -> np.ndarray:
    cov = (u.T @ u) / float(u.shape[0])
    L = np.linalg.cholesky(cov + np.eye(WIDTH, dtype=np.float64) * 1e-6)
    return np.linalg.solve(L.T, w0)


def forward_from_x(weights: list[np.ndarray], x: np.ndarray, w0_fold: np.ndarray) -> np.ndarray:
    h = np.maximum(x @ w0_fold, 0.0)
    for w in weights[1:-1]:
        h = np.maximum(h @ w, 0.0)
    return np.maximum(h @ weights[-1], 0.0)


def chi2_ppf_scipy(p: np.ndarray, df: int) -> np.ndarray:
    return chi2.ppf(np.clip(p, 1e-6, 1.0 - 1e-6), df).astype(np.float64)


def chi2_ppf_wilson_np(p: np.ndarray, df: int) -> np.ndarray:
    from scipy.stats import norm

    p = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    z = norm.ppf(p)
    t = 2.0 / (9.0 * df)
    root = 1.0 - t + z * np.sqrt(t)
    return df * root**3


def sample_radial_numpy(
    rng: np.random.Generator,
    k: int,
    *,
    ppf_fn,
) -> np.ndarray:
    n_pairs = k // 2
    base, rem = divmod(n_pairs, _N_STRATA)
    blocks: list[np.ndarray] = []
    for s in range(_N_STRATA):
        n_s = base + (1 if s < rem else 0)
        if n_s == 0:
            continue
        lo, hi = s / _N_STRATA, (s + 1) / _N_STRATA
        u_cdf = rng.uniform(lo, hi, size=n_s)
        r2 = ppf_fn(u_cdf, WIDTH)
        dirs = rng.standard_normal((n_s, WIDTH))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
        blocks.append(dirs * np.sqrt(r2)[:, None])
    u = np.vstack(blocks)
    rng.shuffle(u)
    return np.vstack([u, -u])


def radial_weights(u_half: np.ndarray) -> np.ndarray:
    n = u_half.shape[0]
    r2 = np.sum(u_half * u_half, axis=1)
    w = np.zeros(n, dtype=np.float64)
    q1, q2 = float(_CHI2_Q1), float(_CHI2_Q2)
    for pi, mask in enumerate([r2 <= q1, (r2 > q1) & (r2 <= q2), r2 > q2]):
        nh = int(np.count_nonzero(mask))
        if nh:
            w[mask] = (1.0 / 3.0) * n / nh
    return w


def estimate_numpy(
    weights: list[np.ndarray],
    k: int,
    seed: int,
    *,
    ppf_fn=chi2_ppf_wilson_np,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = sample_radial_numpy(rng, k, ppf_fn=ppf_fn)
    u_half = x[: k // 2]
    w0_fold = fold_w0_from_u(u_half, weights[0])
    y = forward_from_x(weights, x, w0_fold)
    w = radial_weights(u_half)
    n = u_half.shape[0]
    y_pair = y[:n] + y[n:]
    num = np.sum(w[:, None] * y_pair, axis=0)
    denom = 2.0 * np.sum(w)
    return num / denom


def chi2_ppf_wilson_f32(p: np.ndarray, df: int) -> np.ndarray:
    from scipy.stats import norm

    p = np.clip(p.astype(np.float32), np.float32(1e-6), np.float32(1 - 1e-6))
    z = norm.ppf(p).astype(np.float32)
    df_f = np.float32(df)
    t = np.float32(2.0) / (np.float32(9.0) * df_f)
    root = np.float32(1.0) - t + z * np.sqrt(t, dtype=np.float32)
    cube = root * root * root
    return df_f * cube


def sample_radial_f32(rng: np.random.Generator, k: int) -> np.ndarray:
    n_pairs = k // 2
    u = np.empty((n_pairs, WIDTH), dtype=np.float32)
    base = n_pairs // _N_STRATA
    rem = n_pairs % _N_STRATA
    pos = 0
    inv = np.float32(1.0 / _N_STRATA)
    for s in range(_N_STRATA):
        n_s = base + (1 if s < rem else 0)
        if n_s == 0:
            continue
        lo = np.float32(s) * inv
        hi = np.float32(s + 1) * inv
        u_cdf = rng.uniform(lo, hi, size=n_s).astype(np.float32)
        r2 = chi2_ppf_wilson_f32(u_cdf, WIDTH)
        dirs = rng.standard_normal((n_s, WIDTH)).astype(np.float32)
        norms = np.sqrt(np.sum(dirs * dirs, axis=1, keepdims=True, dtype=np.float32) + np.float32(1e-12))
        u[pos : pos + n_s] = dirs / norms * np.sqrt(r2, dtype=np.float32)[:, None]
        pos += n_s
    u = u[rng.permutation(n_pairs)]
    return np.concatenate([u, -u], axis=0).astype(np.float32)


def fold_w0_f32(u: np.ndarray, w0: np.ndarray) -> np.ndarray:
    cov = (u.T @ u).astype(np.float32) / np.float32(u.shape[0])
    jitter = np.eye(WIDTH, dtype=np.float32) * np.float32(1e-6)
    L = np.linalg.cholesky(cov + jitter).astype(np.float32)
    return np.linalg.solve(L.T, w0.astype(np.float32)).astype(np.float32)


def forward_f32(weights: list[np.ndarray], x: np.ndarray, w0_fold: np.ndarray) -> np.ndarray:
    h = np.maximum(x @ w0_fold, 0.0).astype(np.float32)
    for w in weights[1:-1]:
        h = np.maximum(h @ w.astype(np.float32), 0.0).astype(np.float32)
    return np.maximum(h @ weights[-1].astype(np.float32), 0.0).astype(np.float32)


def radial_weights_f32(u_half: np.ndarray) -> np.ndarray:
    n_f = np.float32(u_half.shape[0])
    r2 = np.sum(u_half * u_half, axis=1, dtype=np.float32)
    q1, q2 = np.float32(_CHI2_Q1), np.float32(_CHI2_Q2)
    m0 = r2 <= q1
    m1 = (r2 > q1) & (r2 <= q2)
    m2 = r2 > q2
    n0 = np.maximum(np.sum(m0.astype(np.float32)), np.float32(1.0))
    n1 = np.maximum(np.sum(m1.astype(np.float32)), np.float32(1.0))
    n2 = np.maximum(np.sum(m2.astype(np.float32)), np.float32(1.0))
    pi = np.float32(1.0 / 3.0)
    w = np.zeros(u_half.shape[0], dtype=np.float32)
    w[m0] = pi * (n_f / n0)
    w[m1] = pi * (n_f / n1)
    w[m2] = pi * (n_f / n2)
    return w


def weighted_mean_f32(y: np.ndarray, w_half: np.ndarray) -> np.ndarray:
    n = w_half.shape[0]
    y_pair = (y[:n] + y[n:]).astype(np.float32)
    num = np.sum(w_half[:, None] * y_pair, axis=0, dtype=np.float32)
    denom = np.float32(2.0) * np.sum(w_half, dtype=np.float32)
    return (num / denom).astype(np.float32)


def estimate_numpy_f32(weights: list[np.ndarray], k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = sample_radial_f32(rng, k)
    u_half = x[: k // 2]
    w0_fold = fold_w0_f32(u_half, weights[0])
    y = forward_f32(weights, x, w0_fold)
    return weighted_mean_f32(y, radial_weights_f32(u_half))


def estimate_fnp_replica(weights: list[np.ndarray], k: int, seed: int) -> np.ndarray:
    wf = [fnp.asarray(w, dtype=fnp.float32) for w in weights]
    rng = fnp.random.default_rng(seed)
    x = _sample_radial_antithetic(rng, k, WIDTH)
    h = _whiten_fold(x, wf[0])
    for w in wf[1:-1]:
        h = fnp.maximum(h @ w, 0.0)
    y = fnp.maximum(h @ wf[-1], 0.0)
    u_half = x[: k // 2]
    return np.asarray(
        _weighted_mean_antithetic(y, _radial_is_weights(u_half)), dtype=np.float64
    )


def audit_paired_rigorous(seeds: list[int], k: int, batches: int) -> None:
    print("\n" + "=" * 72)
    print("Part C — rigorous paired fnp replica vs numpy float32 (same batch_seed)")
    print("=" * 72)
    print(f"  seeds={len(seeds)} batches={batches} k={k}\n")

    pred_diffs: list[float] = []
    mse_fnp: list[float] = []
    mse_np: list[float] = []
    paired_mse_ratio: list[float] = []

    for s in seeds:
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, dtype=np.float32) for w in mlp.weights]
        truth = truth_final([w.astype(np.float64) for w in weights], s)

        bf, bn, bd = [], [], []
        for b in range(batches):
            batch_seed = s * 10_000 + b * 17
            pf = estimate_fnp_replica(weights, k, batch_seed)
            pn = estimate_numpy_f32(weights, k, batch_seed).astype(np.float64)
            bf.append(float(np.mean((pf - truth) ** 2)))
            bn.append(float(np.mean((pn - truth) ** 2)))
            bd.append(float(np.max(np.abs(pf - pn))))
        mf, mn, md = map(float, (np.mean(bf), np.mean(bn), np.max(bd)))
        mse_fnp.append(mf)
        mse_np.append(mn)
        pred_diffs.append(md)
        paired_mse_ratio.append(mn / max(mf, 1e-30))
        print(f"  seed {s:2d}: MSE fnp={mf:.3e} np_f32={mn:.3e} ({mn/mf:.4f}x)  max|Δpred|={md:.3e}")

    mf = float(np.mean(mse_fnp))
    mn = float(np.mean(mse_np))
    print(f"\n  aggregate MSE fnp replica : {mf:.3e}")
    print(f"  aggregate MSE numpy f32   : {mn:.3e}  ratio {mn/mf:.4f}x")
    print(f"  max |pred_fnp - pred_np|  : max={max(pred_diffs):.3e}  "
          f"mean={float(np.mean(pred_diffs)):.3e}")
    print(f"  per-seed MSE ratio        : median={np.median(paired_mse_ratio):.4f}  "
          f"p25={np.percentile(paired_mse_ratio,25):.4f}  "
          f"p75={np.percentile(paired_mse_ratio,75):.4f}")

    # Single-batch bitwise / near-bitwise check
    mlp = build_mlp(WIDTH, DEPTH, 0)
    weights = [np.asarray(w, dtype=np.float32) for w in mlp.weights]
    pf = estimate_fnp_replica(weights, k, 12345)
    pn = estimate_numpy_f32(weights, k, 12345).astype(np.float64)
    rel = np.max(np.abs(pf - pn) / np.maximum(np.abs(pf), 1e-12))
    print(f"\n  spot check seed=12345: max rel |Δ|={rel:.3e}  "
          f"allclose(rtol=1e-5)={np.allclose(pf, pn, rtol=1e-5, atol=1e-6)}")

    print("\n" + "=" * 72)
    print("VERDICT (Part C)")
    print("=" * 72)
    pred_ok = max(pred_diffs) < 1e-4 and rel < 1e-4
    mse_ok = 0.97 <= mn / mf <= 1.03
    if pred_ok and mse_ok:
        print("  CLOSED — fnp and numpy-f32 paths match; PRNG/backend is not a score lever.")
    elif mse_ok:
        print("  CLOSED (MSE) — aggregate MSE ratio within 3%; tiny pred diffs from f32 algebra.")
    else:
        print(f"  CHECK — MSE ratio {mn/mf:.4f}x or pred diff max {max(pred_diffs):.3e} needs review.")


def estimate_fnp_prod(mlp, budget: int) -> np.ndarray:
    est = Estimator()
    with flops.BudgetContext(flop_budget=budget, quiet=True):
        pred = est.predict(mlp, budget)
    return np.asarray(pred[-1], dtype=np.float64)


def audit_chi2_ppf() -> None:
    print("=" * 72)
    print("Part B — Wilson–Hilferty vs scipy.stats.chi2.ppf (df=256)")
    print("=" * 72)
    p_grid = np.array([1e-4, 1e-3, 0.01, 0.1, 1 / 3, 0.5, 2 / 3, 0.9, 0.99, 1 - 1e-6])
    wh_fnp = np.asarray(_chi2_ppf(fnp.array(p_grid.astype(np.float32)), WIDTH), dtype=np.float64)
    wh_np = chi2_ppf_wilson_np(p_grid, WIDTH)
    sc = chi2_ppf_scipy(p_grid, WIDTH)
    rel = np.abs(wh_np - sc) / np.maximum(sc, 1e-12)
    print(f"  tertile cutoffs: scipy Q1={SCIPY_Q1:.6f}  prod Q1={float(_CHI2_Q1):.6f}  "
          f"Δ={float(_CHI2_Q1)-SCIPY_Q1:+.4f}")
    print(f"                   scipy Q2={SCIPY_Q2:.6f}  prod Q2={float(_CHI2_Q2):.6f}  "
          f"Δ={float(_CHI2_Q2)-SCIPY_Q2:+.4f}")
    print(f"  max |WH_np - scipy| / scipy on grid: {rel.max():.3e} @ p={p_grid[rel.argmax()]:.4g}")
    print(f"  max |WH_fnp - scipy| / scipy on grid: "
          f"{(np.abs(wh_fnp-sc)/np.maximum(sc,1e-12)).max():.3e}")
    print(f"  WH vs scipy @ p=1/3: {wh_np[4]:.4f} vs {sc[4]:.4f}  "
          f"(rel err {(wh_np[4]-sc[4])/sc[4]:+.2e})")


def audit_rng_and_ppf(seeds: list[int], k: int, batches: int) -> None:
    print("\n" + "=" * 72)
    print("Part A — fnp Estimator vs NumPy PCG (one predict/seed @ mlp.seed)")
    print("=" * 72)
    print(f"  seeds={len(seeds)} k={k}\n")

    mse_fnp: list[float] = []
    mse_np_wh: list[float] = []
    mse_np_sc: list[float] = []
    per_seed_ratio: list[float] = []

    for s in seeds:
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
        truth = truth_final(weights, s)

        pf = estimate_fnp_prod(mlp, BUDGET)
        pnw = estimate_numpy(weights, k, s, ppf_fn=chi2_ppf_wilson_np)
        pns = estimate_numpy(weights, k, s, ppf_fn=chi2_ppf_scipy)

        mf = float(np.mean((pf - truth) ** 2))
        mnw = float(np.mean((pnw - truth) ** 2))
        mns = float(np.mean((pns - truth) ** 2))
        mse_fnp.append(mf)
        mse_np_wh.append(mnw)
        mse_np_sc.append(mns)
        per_seed_ratio.append(mnw / max(mf, 1e-30))
        print(
            f"  seed {s:2d}: fnp={mf:.3e}  np+WH={mnw:.3e} ({mnw/mf:.3f}x)  "
            f"np+scipy={mns:.3e} ({mns/mf:.3f}x)"
        )

    mf = float(np.mean(mse_fnp))
    mnw = float(np.mean(mse_np_wh))
    mns = float(np.mean(mse_np_sc))
    print(f"\n  mean MSE fnp prod     : {mf:.3e}")
    print(f"  mean MSE numpy+WH     : {mnw:.3e}  ratio {mnw/mf:.3f}x")
    print(f"  mean MSE numpy+scipyχ²: {mns:.3e}  ratio {mns/mf:.3f}x")
    print(f"  per-seed np/fnp ratio : median={np.median(per_seed_ratio):.3f}  "
          f"p25={np.percentile(per_seed_ratio,25):.3f}  p75={np.percentile(per_seed_ratio,75):.3f}")

    # χ² ppf only: many batches per seed (same numpy RNG path, swap ppf)
    print(f"\n  Part A2 — WH vs scipy χ² only ({batches} batches/seed, numpy path):")
    wh_mses: list[float] = []
    sc_mses: list[float] = []
    for s in seeds:
        mlp = build_mlp(WIDTH, DEPTH, s)
        weights = [np.asarray(w, dtype=np.float64) for w in mlp.weights]
        truth = truth_final(weights, s)
        bw, bs = [], []
        for b in range(batches):
            batch_seed = s * 10_000 + b * 17
            bw.append(float(np.mean((estimate_numpy(weights, k, batch_seed, ppf_fn=chi2_ppf_wilson_np) - truth) ** 2)))
            bs.append(float(np.mean((estimate_numpy(weights, k, batch_seed, ppf_fn=chi2_ppf_scipy) - truth) ** 2)))
        wh_mses.append(float(np.mean(bw)))
        sc_mses.append(float(np.mean(bs)))
    mwh, msc = float(np.mean(wh_mses)), float(np.mean(sc_mses))
    print(f"    mean MSE WH={mwh:.3e}  scipy={msc:.3e}  ratio {msc/mwh:.3f}x")

    # Stream identity check (same seed, first 5 normals + uniforms)
    rng_f = fnp.random.default_rng(42)
    rng_n = np.random.default_rng(42)
    u_f = np.asarray(rng_f.uniform(0, 1, 5), dtype=np.float64)
    u_n = rng_n.uniform(0, 1, 5)
    g_f = np.asarray(rng_f.standard_normal((2, 3)), dtype=np.float64)
    g_n = rng_n.standard_normal((2, 3))
    stream_match = np.allclose(u_f, u_n) and np.allclose(g_f, g_n)
    print(f"\n  fnp vs numpy stream @ seed=42 (5 u, 2×3 normals): "
          f"{'BIT-IDENTICAL' if stream_match else 'DIFFERENT (expected if backends differ)'}")
    if not stream_match:
        print(f"    max |Δu|={np.max(np.abs(u_f-u_n)):.3e}  max |Δg|={np.max(np.abs(g_f-g_n)):.3e}")

    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    rng_ok = 0.97 <= mnw / mf <= 1.03
    ppf_ok = 0.97 <= msc / mwh <= 1.03
    if rng_ok and ppf_ok:
        print("  CLOSED — fnp vs numpy and WH vs scipy χ² do not move MSE materially (>3%).")
    else:
        if not rng_ok:
            print(f"  CHECK fnp/numpy — aggregate ratio {mnw/mf:.3f}x (investigate if >3%).")
        if not ppf_ok:
            print(f"  CHECK χ² ppf — scipy vs WH batch ratio {msc/mwh:.3f}x on numpy path.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="4 seeds, 12 batches")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--batches", type=int, default=BATCHES)
    p.add_argument("--part-c-only", action="store_true", help="skip A/B; run rigorous Part C only")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    n_seeds = 4 if args.quick else args.seeds
    batches = 12 if args.quick else args.batches
    k = _sample_count(BUDGET, WIDTH, DEPTH)
    seeds = list(range(n_seeds))

    if args.part_c_only:
        audit_paired_rigorous(seeds, k, batches)
        return

    audit_chi2_ppf()
    audit_rng_and_ppf(seeds, k, batches)
    audit_paired_rigorous(seeds, k, batches)


if __name__ == "__main__":
    main()
