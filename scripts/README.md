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
| `diag_layer_internal.py` | Per-layer batch stats (L20 spike) vs final MSE; offline gate for stratified MC |
| `diag_variance_ab.py` | Shrinkage whitening α sweep; GC control variate |
| `bench_frac_sweep.py` | Fine `_BUDGET_FRACTION` sweep |
| `bench_pipeline_audit.py` | Fold-whiten / half-cov pipeline correctness |
| `profile_estimator.py` | FLOP and wall-time profiling |
| `diag_filtered_pca.py` | CKM22 Filtered PCA eigen-directions vs production whitening |
| `diag_lhs_vs_prod.py` | Latin Hypercube Sampling vs production Gaussian+whiten |
| `diag_sobol_ablation.py` | Full Sobol QMC ablation (ladder + pipeline + budget + exclusive VR) |
| `diag_sobol_scipy_check.py` | scipy.stats.qmc.Sobol cross-check @ k=9826 (local; scipy submittable with requirements.txt) |
| `sobol_fnp.py` | Joe-Kuo Sobol generator (fnp-safe, used by diag only) |
| `bench_lhs_prod_budget.py` | LHS-prod at R_m-adjusted max k vs prod; pipeline order ablation |
| `bench_lhs_rm_trim.py` | Fast ppf + perm trims; LHS R_m stage breakdown |
| `audit_prod_rm.py` | Production wall-time vs F_m; eigh/sample overhead audit |
| `diag_l0_prior.py` | L0 analytical prior (K=1/K=2) + MC vs prod; Hermite not needed for gate |
| `diag_eigh_flops.py` | eigh FLOP coef audit (9·w³ vs old 1.51·w³); prod R_m check |
| `gate_cholesky_whiten.py` | Cholesky vs eigh fold-whiten FLOP/MSE/adj gate |
| `gate_ut_vs_prod.py` | Unscented Transform vs production whitened MC |
| `gate_cumulant_switch.py` | K=2 cov head / MC tail vs prod @ pivots (cumulant-switch thesis) |
| `gate_strat_norm.py` | L0/L12 norm stratification vs prod @ fixed k (no BN in forward) |
| `gate_radial_l0.py` | B′: L0 radial strat + pilot/main gate; ships `estimator_radial_l0.py` candidate |
| `gate_radial_strata.py` | L0 radial IS: 3 vs 5 strata; hybrid `--alpha-iid` mix vs pure radial |
| `gate_layer_particles.py` | E: layer-wise SMC / particles vs prod; smc_l0_tilt winner (pivot resample CLOSED) |
| `diag_post_l0_low_k.py` | post_l0 vs plain @ reduced k — tertile imbalance vs MSE (CLOSED) |
| `diag_radial_debug.py` | whest MLP decomposition: radial vs prod (whitening × radial MLP-dependent) |

Results are logged in [`../EXPERIMENTS.md`](../EXPERIMENTS.md).

**Note:** `diag_finite_width.py` writes cached moment files (`scripts/_fw_moments_seed*.npz`) for `diag_gc_estimator.py`. These are gitignored (`*.npz`).
