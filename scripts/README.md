# Diagnostic scripts

Paired benchmarks used during the ARC White-Box Estimation Challenge 2026 hackathon. All scripts run standalone with `uv run python scripts/<name>.py`.

| Script | Purpose |
|--------|---------|
| `diag_variance_reduction.py` | Variance ladder: plain → anti → whiten → orth |
| `diag_finite_width.py` | Analytical ceilings with true final-layer moments |
| `diag_gc_estimator.py` | Gram-Charlier at real sample budget |
| `diag_mc_minus_covprop.py` | CovProp bias stability and control-variate ρ² |
| `diag_active_subspace_stability.py` | Cross-seed active subspace alignment |
| `diag_active_subspace_oracle.py` | Oracle input-subspace sampling gate |
| `diag_matrix_compression.py` | Low-rank weight SVD truncation bias |
| `diag_layer_skip.py` | MLMC / layer-skipping feasibility |
| `diag_variance_ab.py` | Shrinkage whitening α sweep; GC control variate |
| `bench_frac_sweep.py` | Fine `_BUDGET_FRACTION` sweep |
| `bench_pipeline_audit.py` | Fold-whiten / half-cov pipeline correctness |
| `profile_estimator.py` | FLOP and wall-time profiling |

Results are logged in [`../EXPERIMENTS.md`](../EXPERIMENTS.md).

**Note:** `diag_finite_width.py` writes cached moment files (`scripts/_fw_moments_seed*.npz`) for `diag_gc_estimator.py`. These are gitignored (`*.npz`).
