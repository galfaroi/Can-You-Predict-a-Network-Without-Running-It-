#!/usr/bin/env python3
"""Paired local adj comparison: prod vs A/B arms @ subprocess parity.

Usage:
  .venv/bin/python scripts/gate_ab_local.py --seeds 42 43 44 --split mini
  .venv/bin/python scripts/gate_ab_local.py --seeds 42 --split public --dataset hf://...
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "prod": ROOT / "estimator.py",
    "shrink": ROOT / "submit_ab_shrink" / "estimator.py",
    "matmul_cov": ROOT / "submit_ab_matmul" / "estimator.py",
}


def _load_whest_json(raw: str) -> dict | None:
    """Parse whest --format json output (nested progress JSON in stdout)."""
    dec = json.JSONDecoder()
    best: dict | None = None
    for i, ch in enumerate(raw):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(raw, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "schema_version" in obj and "results" in obj:
            best = obj
    return best


def run_arm(
    name: str,
    path: Path,
    *,
    seed: int,
    split: str,
    n_mlps: int,
    dataset: str | None,
    runner: str,
) -> dict:
    cmd = [
        str(ROOT / ".venv" / "bin" / "whest"),
        "run",
        "--estimator",
        str(path if path.is_file() else path.parent),
        "--runner",
        runner,
        "--seed",
        str(seed),
        "--n-mlps",
        str(n_mlps),
        "--format",
        "json",
    ]
    if split:
        cmd.extend(["--split", split])
    if dataset:
        cmd.extend(["--dataset", dataset])
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    raw = proc.stdout + proc.stderr
    if proc.returncode != 0:
        return {"arm": name, "seed": seed, "error": raw[-2000:]}
    data = _load_whest_json(raw)
    if data is None:
        return {"arm": name, "seed": seed, "error": "no json in output"}
    r = data["results"]
    return {
        "arm": name,
        "seed": seed,
        "adjusted": r["adjusted_final_layer_score"],
        "final_mse": r["final_layer_mse"],
        "multiplier": r["mean_score_multiplier"],
        "n_failed": r["n_failed_mlps"],
        "failure_breakdown": r.get("failure_breakdown"),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--split", default="mini")
    p.add_argument("--n-mlps", type=int, default=50)
    p.add_argument("--dataset", default=None)
    p.add_argument("--runner", default="subprocess")
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    args = p.parse_args()

    rows: list[dict] = []
    for seed in args.seeds:
        for arm in args.arms:
            path = ARMS[arm]
            print(f"Running {arm} seed={seed} ...", flush=True)
            rows.append(
                run_arm(
                    arm,
                    path,
                    seed=seed,
                    split=args.split if not args.dataset else "",
                    n_mlps=args.n_mlps,
                    dataset=args.dataset,
                    runner=args.runner,
                )
            )

    print(json.dumps(rows, indent=2))
    by_arm: dict[str, list[float]] = {}
    for row in rows:
        if "adjusted" in row:
            by_arm.setdefault(row["arm"], []).append(row["adjusted"])
    prod_mean = sum(by_arm.get("prod", [1.0])) / max(len(by_arm.get("prod", [1])), 1)
    print("\n=== mean adjusted vs prod ===", file=sys.stderr)
    for arm, vals in sorted(by_arm.items()):
        m = sum(vals) / len(vals)
        ratio = m / prod_mean if prod_mean else float("nan")
        print(f"  {arm:12s}  adj={m:.3e}  ratio={ratio:.4f}x  (n={len(vals)})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
