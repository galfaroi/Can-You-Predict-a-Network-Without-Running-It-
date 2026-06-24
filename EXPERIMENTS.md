# Experiment log — ARC WhiteBox Estimation Challenge

> **Latest grader result (2026-06-23):** **3.107×10⁻⁷** adjusted — L0 radial IS tilt
> in prod `estimator.py` (`smc_l0_tilt`). Prev best plain prod: 3.133×10⁻⁷ (sub 311962).
> See [Official grader results](#official-grader-results-public-split) and
> [L0 radial IS tilt](#l0-radial-is-tilt--production-3107e-7).

Metric: **`adjusted_final_layer_score`** on the **public split** (50 MLPs, 256×32)
unless noted. Lower is better. MC baseline reference: **6.5e-7**. Leader
reference: **~2.6e-7**.

---

## Official grader results (public split)

| # | Method | Adjusted score | vs MC baseline | Worst MLP | Util | Notes |
|---|--------|---------------:|---------------:|----------:|-----:|-------|
| **1** | **Fold whiten + Cholesky + L0 radial IS tilt, frac=0.155, k≈9942** | **3.107e-7** | **2.1× better** | 8.06e-7 (michael-byrd) | ~15.75% | **★ Official best** — `smc_l0_tilt` in prod |
| 2 | Fold whiten + sym-einsum + Cholesky, plain mean, frac=0.155 | 3.133e-7 | 2.1× better | — | ~15.5% | sub 311962 (prev best) |
| 3 | Cholesky via `submit_chol/` folder | 3.136e-7 | 2.1× better | — | ~15.5% | sub 311961 |
| 4 | post_l0 (χ² tertiles on i.i.d. u, same k) | 3.473e-7 | 1.9× better | 1.05e-6 | ~15.7% | grader regression vs plain prod |
| 5 | White + antithetic `[u;−u]`, frac=0.155 | 3.520e-7 | 1.8× better | — | ~15.5% | |
| 6 | White + antithetic, frac=0.150 | 3.642e-7 | 1.8× better | 2.07e-6 (sheila-palmer) | 15.23% | |
| 7 | White + antithetic, frac=0.100 (A/B) | 3.837e-7 | 1.7× better | — | ~10% | −5.3% vs 0.150 |
| 8 | Whitened MC, frac=0.150 (no antithetic) | 4.136e-7 | 1.6× better | 1.78e-6 (justin-johnston) | 15.28% | +compute only |
| 9 | Whitened MC, frac=0.092 | 4.803e-7 | 1.4× better | 1.50e-6 (joseph-vasquez) | ~9.2% | mult floor 0.10 |
| 10 | Whitened MC, frac=0.088 | 4.94e-7 | 1.3× better | — | ~8.8% | |
| 11 | Shrinkage α=0.05, frac=0.092 | 5.008e-7 | 1.3× better | 1.70e-6 (austin-duffy) | 9.54% | Cov blend hurts |
| 12 | Antithetic MC (frac=0.085, no whitening) | 1.04e-6 | 0.6× (worse) | 1.11e-5 | — | ρ>0; wrong combo |
| — | MC baseline (organizer reference) | 6.5e-7 | 1.0× | — | — | Target to beat |
| — | Leaderboard top | ~2.6e-7 | ~2.5× better | — | ~14.5% | Current SOTA |

### L0 radial IS tilt ★ production (3.107e-7)

- **2026-06-23:** prod `estimator.py` — equal-count χ²_w radial tertile sampling +
  unbiased importance weights on antithetic batch mean (`smc_l0_tilt`; same k/FLOPs
  as plain prod)
- vs plain Cholesky prod (3.133e-7): **−0.8%** adjusted (**−1.2%** vs sub 311962 path)
- vs MC 6.5e-7: **2.1×**
- Final-layer MSE mean **1.97e-6** (was ~2.04e-6 @ 3.133e-7); all-layers **0.754**
- Best public MLP **6.04e-8** (joshua-roberts); worst **8.06e-7** (michael-byrd)
- IQR (p25–p75): **1.82e-7 – 4.30e-7**; budget **15.75%** util; mean effective compute **4.29e10**
- Gate: `scripts/gate_layer_particles.py` — smc_l0_tilt **0.873×** MSE @ build_mlp;
  layer pivot SMC never resampled (ESS=1 throughout). **Not** sequential depth feedback —
  gain is L0 radial + IS only (equivalent to `radial_l0` / `gate_strat_norm.py` arm)
- Local whest `make_contest` seed=42 (10 MLPs): radial fnp **1.47× worse** adj — **public
  50 MLPs disagreed**; grader A/B confirmed promotion

### Plain fold whiten + Cholesky + sym-einsum (3.133e-7, prev best)

- Submission **311962** (2026-06-23): single-file prod — plain antithetic mean (superseded by L0 radial IS **3.107e-7**)
- Folder A/B **311961** (`submit_chol/`): **3.136e-7** — Cholesky + `solve(L.T, W0)` replaces eigh path
- vs eigh sym-einsum (3.206e-7): **−2.2%** adjusted
- vs MC 6.5e-7: **2.1×**
- Local gate paired adj was 0.981× (FAIL &lt;0.97); **public split confirma mejora**
- k≈9942 (+40 vs eigh 9902)

### Fold whiten + sym-einsum cov (3.206e-7)

- Submission sym-einsum (2026-06-23): `_batch_gram` → `fnp.einsum('ki,kj->ij', …, symmetry=…)`
- vs prev best fold+matmul cov (3.357e-7): **−4.5%** adjusted
- vs MC 6.5e-7: **2.0×** (was 1.9×)
- k≈9902 (+76 vs 9826; cov FLOPs ~50% via flopscope symmetry accounting)
- Final-layer MSE mean **2.04e-6**; all-layers **0.754**; IQR **2.02e-7 – 4.31e-7**
- Best public MLP **1.13e-7** (amy-osborne); gap to leader ~2.6e-7 still ~23%

### Fold whiten + half-cov (3.357e-7)

- Submission id **311690** (2026-06-21)
- vs zeros L0–30 (3.494e-7): **−3.9%** better adjusted
- vs frac=0.155 + means (3.520e-7): **−4.6%** better adjusted
- k≈9826 (+4.4% samples from FLOP fold + half-cov, zero bias)
- Expected ~3.34e-7 locally; grader confirmed **3.357e-7**

### White + antithetic, frac=0.155 + zeros L0–30 (3.494e-7)

- vs frac=0.155 + intermediate means (3.520e-7): **−0.74%** better
- Final-layer MSE: **2.15e-6** (vs ~2.27e-6 estimated prev)
- All-layers MSE: 0.754 — matches leader signature exactly
- Util 16.24%: higher than expected due to R_m from `fnp.zeros + fnp.concatenate`
- Mean effective compute: 4.42e10

### White + antithetic, frac=0.155 (3.520e-7)

- vs frac=0.150 (3.642e-7): **~3.3% better** adjusted
- k≈9409 samples, mult ~0.155

### White + antithetic, frac=0.150 (3.642e-7)

- Best public MLP: **8.10e-8** (donald-henderson)
- Worst public MLP: **2.07e-6** (sheila-palmer)
- IQR (p25–p75): **1.92e-7 – 4.26e-7**
- Final-layer MSE (mean): **2.39e-6**
- All-layers MSE: **4.690e-6**
- Per-layer profile: growth L0→L31 = **0.48×**
- Budget: **15.23%** util, mean effective compute **4.14e10**
- vs no-antithetic @ 0.150 (4.136e-7): **~12.0% better** adjusted
- vs MC baseline (6.5e-7): **1.8×** better
- vs leader (~2.6e-7): **~1.4×** gap (was ~1.6×)
- Tail: worst **2.07e-6** regressed vs 1.78e-6 without antithetic — mean wins, tail trades off

### Whitening frac=0.150, no antithetic (4.136e-7)

### Whitening frac=0.092 (4.803e-7)

- Best public MLP: **7.98e-8** (christopher-reese)
- Worst public MLP: **1.50e-6** (joseph-vasquez)
- IQR (p25–p75): 2.06e-7 – 6.01e-7
- Final-layer MSE (mean): 4.80e-6
- All-layers MSE: 9.043e-6
- Per-layer profile: growth L0→L31 = **1.19×**; steepest layer **L12 @ 6.96×**
- vs frac=0.088 (4.94e-7): **~2.8% better** adjusted score
- vs shrinkage @ 0.092 (5.008e-7): **~4.1% better** — confirms cov blend was wrong call
- Tail improved: worst 1.50e-6 vs 1.70e-6 (shrinkage) / 1.70e-6 (austin-duffy)

### Shrinkage under-utilized (5.43e-7, frac=0.085)

- Best public MLP: 1.12e-7 (christopher-reese)
- IQR (p25–p75): 2.61e-7 – 6.79e-7
- Final-layer MSE (mean): 5.43e-6
- All-layers MSE: 9.618e-6
- Mean score multiplier: 0.10 (floor)
- Headroom to 10% budget: ~11× (under-using samples)

---

## Failed / invalid grader runs

| Method | Outcome | Cause |
|--------|---------|-------|
| Whitening + `import numpy` | **Evaluation error** | Single-file submission without `requirements.txt`; likely import/sandbox issue |
| Whitening antithetic (frac=0.086) | Not submitted as best | Local OK; superseded by fnp-only whitening |

---

## Local-only benchmarks (not on public grader)

These guided development but **do not always transfer** to the 50-MLP public split.

| Method | Setting | Adjusted / final MSE | Notes |
|--------|---------|---------------------|-------|
| Whitened MC | `whest run mini` (10 MLPs) | 4.45e-7 | frac=0.080, mult=0.10 |
| Whitened MC | subprocess (3 MLPs) | 3.70e-7 | frac=0.088 |
| Shrinkage α=0.05 | subprocess (3 MLPs) | 3.28e-7 | **Better locally, worse on grader** |
| Shrinkage α=0.05 | 20-seed sweep | mean 5.25e-6, worst 1.53e-5 | vs white-only 5.62e-6 / 1.91e-5 |
| Plain MC | 20-seed sweep | mean 1.24e-5, worst 4.56e-5 | frac=0.085 |
| Whitened MC | 20-seed sweep | mean 5.62e-6, worst 1.91e-5 | frac=0.088 |
| TN + MC (cov split L=4,8,12,16) | 20-seed sweep | ~80× worse than whitening | Closure bias dominates |
| ORF (QR blocks) + whitening | 20-seed sweep | k≈470, useless | QR overhead eats budget |
| Control variate (linear) | 3-seed | ρ=0.215 | Need ρ>0.71; failed |
| Full covariance propagation | local | ~1.16e-4 MSE | ~10× worse than MC |
| Mean propagation | local | ~1.78e-3 MSE | ~155× worse than MC |
| DLR / low-rank TN | local | worse than mean prop | Stochastic sketch too noisy |

---

## Method summaries (what each does)

### Whitened MC ★ production

1. Draw `k` samples `N(0, I)`.
2. Whiten batch: empirical mean → 0, empirical cov → I (`fnp.linalg.eigh`).
3. Forward pass + per-layer mean.
4. `_BUDGET_FRACTION = 0.092`, k ≈ 5571 at B=272B.

**Why it works:** unbiased toward grader ground truth; whitening removes leading
input moment error without closure bias.

### Shrinkage (rejected for production)

`pred = 0.95·μ̂_MC + 0.05·μ̂_cov`. Helped locally on worst-case; **hurt mean on
public grader** due to Gaussian-closure bias in cov propagation.

### Approaches ruled out

| Approach | Reason |
|----------|--------|
| Analytical cov / mean propagation | Irreducible closure bias vs MC ground truth |
| Unscented Transform (UT) | Same closure family; ~10⁶× final MSE vs prod @ depth=32 (gate 2026-06-23) |
| TN on weights | He-init weights incompressible (Marchenko-Pastur) |
| TN + MC by layer split | Bias accumulates; 80× worse |
| Antithetic sampling | Positive correlation post-ReLU; hurt public split |
| ORF / QR blocks | O(n³) per block; k collapses to ~470 |
| Control variates | ρ too low (0.215) for 2× cost of surrogate |
| BN / dropout / LayerNorm in forward | Changes the MLP; ground truth is fixed ReLU stack |
| L12 norm split-sample strat | **1.55×** worse MSE @ fixed k (`gate_strat_norm.py`) |
| Post-strat L0 \|\|u\|\| (same i.i.d. batch) | **1.07×** worse — aggregation alone doesn't help |
| Cumulant/cov head + MC tail switch | **39×** best cov_head; mc_head **1.41×** @ pivot=30 (`gate_cumulant_switch.py`) |

### Cumulant switch gate (`scripts/gate_cumulant_switch.py`, 2026-06-23)

**Thesis (arXiv:2605.05179):** K=2/K=3 cumulant propagation through hidden layer
``pivot``, then MC on the suffix (and reverse telescoping: MC prefix + cov suffix).

10 seeds × 8 batches, k=9942. **K=2** cov closure in-repo (vendor K=3 not vendored).

| method | best pivot | mean MSE | vs prod |
|--------|------------|---------:|--------:|
| **prod (whiten MC)** | — | 3.509e-06 | 1.000× |
| cov_full (K=2 all layers) | all | 8.689e-05 | 24.8× |
| **cov_head → MC_tail** (thesis) | 28 | 1.379e-04 | **39.3×** |
| **MC_head → cov_tail** (telescoping) | 30 | 4.941e-06 | **1.41×** |

Sampling ``h ~ N(μ,Σ)`` after analytical head injects massive interface bias
(pivot=0 ≈ L0 prior: **733×**). Reverse path degrades monotonically as cov suffix
grows (pivot=30 → only final layer analytical: **+41%** vs prod).

**Verdict — CLOSED.** No pivot beats prod; early switch is catastrophic. Vendor K=3
full stack already **~4×** worse than MC @ depth=32 — hybrid unlikely to invert.

---

**Question:** BN-style stratification **without** touching activations — stratify
sampling or aggregation by \|\|u\|\| (L0) or \|\|h_{12}\|\| (L12).

10 seeds × 12 batches, k=9942, prod Cholesky whiten forward unchanged.

| method | mean MSE | vs prod |
|--------|---------:|--------:|
| **prod** | 3.634e-06 | 1.000× |
| post_l0 (χ² tertiles, same samples) | 3.873e-06 | 1.066× |
| radial_l0 (stratified \|\|u\|\|², π-weighted) | 3.172e-06 | **0.873×** |
| split_l12 (pilot tertiles on \|\|h_{12}\|\|²) | 5.634e-06 | 1.550× |

**Verdict:** **BN/dropout/L12 CLOSED** for prod. **post_l0 CLOSED** (1.066× MSE @
build_mlp; grader **3.473e-7** vs 3.133e-7 plain). **L0 radial IS PROMOTED** —
`gate_strat_norm` / `gate_layer_particles` smc_l0_tilt **0.873×** MSE @ build_mlp;
**grader public 3.107e-7** (−0.8% vs plain prod). Candidate `estimator_radial_l0.py`
(π-weighted stratum mean) ≈ same estimator; prod uses explicit IS weights.

---

### Layer-wise particles gate (`scripts/gate_layer_particles.py`, 2026-06-23)

Offline gate for transcript option **E** (SMC / particles through depth):

| method | MSE vs prod | adj vs prod | resample rate |
|--------|------------:|------------:|--------------:|
| prod | 1.000× | 1.000× | 0% |
| particles_sanity | 1.000× | 1.000× | 0% (matches prod to ~1e-14) |
| **smc_l0_tilt** | **0.873×** | **0.873×** | 0% |
| smc_l0_resample | 0.873× | 0.873× | 0% |
| smc_pivot_is (L8/L16/L24) | 0.873× | 0.873× | 0% |
| smc_pivot_plain | 1.000× | 1.000× | 0% |

10 seeds × 12 batches, k=9942, build_mlp. Pivot resample **never triggered** (ESS/n
= 1.0 after L0 IS weights; deterministic ReLU preserves weights through depth).

**Verdict — pivot SMC CLOSED.** All SMC arms tie smc_l0_tilt or prod. Sequential
layer feedback adds nothing; only L0 radial IS matters (see grader **3.107e-7**).

---

### L0 radial IS gate (`scripts/gate_radial_strata.py`, 2026-06-23)

Same k=9942, build_mlp, 12 batches. Default hybrid gate: **radial_is_3** vs
**radial_is_3_10iid** (90% radial + 10% i.i.d., weights 1 / IS,
``μ̂ = (1/k)(Σ y_iid + Σ w_rad y_rad)``). Use ``--compare-strata`` for 5-strata arm.

#### 5 strata vs 3 (`--compare-strata`)

| method | MSE vs radial_is_3 | adj vs is_3 | ESS/n |
|--------|-------------------:|------------:|------:|
| iid_prod | 1.146× | 1.146× | 1.000 |
| **radial_is_3** | 1.000× | 1.000× | 1.000 |
| radial_is_5 | **1.086×** | **1.086×** | 1.000 |

**50 seeds:** radial_is_5 **1.079×** worse aggregate; per-seed median **1.053×** (p25 0.943,
p75 1.253); clear wins 14 / ties 9 / losses 27. Best is_5: seed 40 (**0.523×**); worst 22
(**1.850×**). **Verdict — 5 strata CLOSED.**

#### Hybrid 10% i.i.d. (`--alpha-iid 0.10`, 50 seeds)

Split **k_iid=994**, **k_rad=8948** (same total k, same FLOPs).

| method | MSE vs radial_is_3 | adj vs is_3 |
|--------|-------------------:|------------:|
| **radial_is_3** | 1.000× | 1.000× |
| radial_is_3_10iid | **1.091×** | **1.091×** |

Per-seed hybrid/is_3: median **1.024×** (p25 **0.878**, p75 **1.221**); min **0.563×** (seed 41),
max **1.888×** (seed 5). Clear wins **19** / ties **6** / losses **25** (±3% band).

**Verdict — 10% i.i.d. mix CLOSED.** More seeds than 5-strata case show hybrid wins on ~38% of
MLPs, but aggregate **~9% worse**; diluting radial IS with plain i.i.d. hurts mean.

---

### post_l0 low-k diagnostic (`scripts/diag_post_l0_low_k.py`, 2026-06-23)

post_l0 on i.i.d. samples: at prod k tertile counts stay within ~2% of ⅓ each, so
post_l0 ≈ plain mean. Swept k down to 1% of prod k: post/plain stays ~1.0× even when
tertile imbalance reaches ~7% — **post-stratification CLOSED** (no systematic win).

---

## Compute utilization vs leaderboard (2026-06-21)

Score = `final_layer_mse × max(0.1, C/B)`.  Below **10% util** the multiplier is
floored at 0.10 — extra FLOPs are cheap until you cross the floor.  Above 10%,
each 1% more compute raises the multiplier ~1%, but MC variance scales ~1/k so
**adjusted score can still improve** if all FLOPs go to samples.

| Who | util | mult | adj score | implied raw final MSE |
|-----|-----:|-----:|----------:|----------------------:|
| Leader (#1) | ~14.5% | ~0.145 | ~2.6e-7 | ~1.8e-6 |
| **Us @ frac=0.150 + antithetic** | **15.23%** | ~0.152 | **3.642e-7** | **2.39e-6** |
| Us @ frac=0.150 plain | 15.28% | ~0.153 | 4.136e-7 | 2.71e-6 |

Crossing the 10% floor paid off: raw final MSE **−44%** while mult only **+53%** → net adj **−14%**.

### Local frac sweep (20 seeds, whitened MC, B=272B)

| frac | k | util | mult | adj proxy | worst |
|------|--:|-----:|-----:|----------:|------:|
| 0.092 | 5571 | 9.2% | 0.10 | 8.71e-7 | 4.88e-5 |
| 0.100 | 6058 | 10.0% | 0.100 | 7.57e-7 | 3.64e-5 |
| 0.110 | 6667 | 11.0% | 0.110 | 7.19e-7 | 2.75e-5 |
| **0.145** | 8775 | **14.5%** | 0.145 | 7.33e-7 | 1.94e-5 |
| **0.150** | 9104 | 15.0% | 0.150 | **7.08e-7** | 1.54e-5 |
| **0.160** | 9713 | 16.0% | 0.160 | **6.19e-7** | 1.43e-5 |

**Production:** `frac=0.150` graded **4.136e-7**.  Local best adj at 0.160 — next grader try.

### Antithetic + whitening ★ confirmed on grader

| Method | Grader adj | vs plain @ 0.150 |
|--------|----------:|-----------------:|
| plain + white | 4.136e-7 | — |
| **anti + white** | **3.642e-7** | **−12.0%** |

Local 30-seed had ~6% gain; grader **12%** — antithetic + whitening is production.

### Sobol / QMC investigation

**Pregunta:** ¿reemplazar el muestreo Gaussiano iid del prod por **Sobol** (quasi-MC) reduce el error al estimar \(\mathbb{E}[\mathrm{ReLU}(z_L)]\)?

**Qué es Sobol aquí:** puntos en \([0,1]^{256}\) con baja discrepancia → \(\Phi^{-1}\) → normales → mismo pipeline prod (antithetic + fold-whiten). Implementación fnp en `scripts/sobol_fnp.py`. Script: `scripts/diag_sobol_ablation.py`.

**¿Se puede mandar scipy?** **Sí** — ver [`docs/troubleshooting/faq.md`](docs/troubleshooting/faq.md): scipy es dependencia del participante; hay que incluir `requirements.txt` y empaquetar la **carpeta** (`whest package --estimator .`), no solo `estimator.py`. El grader instala `requirements.txt` en el contenedor. Lo que **no** falló antes fue “scipy prohibido”, sino submits de **un solo archivo** sin deps (p.ej. `import numpy` → Evaluation error en EXPERIMENTS tabla “Failed runs”). Prod sigue siendo fnp-only por score, no por reglas del challenge.

**Cómo leer los números:** `1.000×` = igual que prod; `0.999×` = 0.1% mejor MSE; `1.20×` peor = 20% peor. MSE = error cuadrático medio vs verdad MC (80k muestras). **adj_proxy** = MSE × (compute/budget) — métrica del grader.

**Configs (tres palancas encendidas/apagadas):**

| Nombre | Cómo se muestrea x | Antithetic | Whitening |
|--------|-------------------|------------|-----------|
| **prod** | Gaussiano iid | sí `[u;-u]` | sí @ W₀ |
| **sobol_prod** | Sobol + Φ⁻¹ | sí | sí |
| sobol_iid | Sobol + Φ⁻¹ | no | no |
| gaussian_iid | Gaussiano | no | no |

Sin whitening, Sobol y Gaussiano iid son baselines malos; prod siempre incluye whiten+anti.

---

#### A) ¿Sobol ayuda en varianza pura? (mismo k, sin penalizar tiempo)

Setup: k=1024, 3 seeds × 160 batches. Solo compara calidad de puntos de integración.

| config | MSE vs prod |
|--------|------------:|
| **prod** | **1.000×** |
| **sobol_prod** | **0.999×** ← empate |
| sobol sin whiten | **~5× peor** |

**Lectura:** con whitening, Sobol no baja varianza de forma meaningful. Sin whiten, QMC empeora mucho (como LHS-only).

---

#### B) ¿Qué pieza del pipeline importa? (k=4096, 15 seeds)

Prueba todas las combinaciones Gauss/Sobol × {iid, anti, whiten, prod}.

| Lo importante | vs prod |
|---------------|--------:|
| prod | 1.00× |
| sobol_prod (Sobol + anti + whiten) | **0.98×** (ligero win en media, inestable por seed) |
| sobol sin whiten | **~15× peor** |
| whiten solo (Gauss o Sobol) | ~1.06× peor que prod |

**Lectura:** el win viene de **whiten+anti**, no de Sobol. Sobol solo aporta ruido seed-a-seed (0.55×–1.52×).

---

#### C) ¿A k de producción? (k≈9826, 5 seeds)

| config | vs prod |
|--------|--------:|
| sobol_prod | **1.04×** (media; a veces 0.81×, a veces 1.36×) |
| lhs_prod (referencia) | 1.10× |

**Lectura:** a k real, Sobol no gana de forma estable.

---

#### D) ¿Cuánto cuesta Sobol? (tiempo → menos muestras)

| Sampler | ms para generar k/2 puntos | k máximo @ mismo budget |
|---------|---------------------------:|------------------------:|
| Gaussiano | 10 | **9826** |
| Sobol | 55 (~5.5×) | 8778 (−11%) |
| LHS | 135 | 6902 |

Generar Sobol + Φ⁻¹ tarda más → el grader te deja correr **~1050 forwards menos**.

---

#### E) ¿Score final del challenge? (adj_proxy @ k=9826)

Aquí todos usan el mismo k pero Sobol/LHS pagan más wall-time en el multiplicador de compute.

| config | adj vs prod |
|--------|------------:|
| **prod** | **1.00×** |
| sobol_prod | **1.20× peor** |
| lhs_prod | 1.69× peor |

**Lectura:** aunque MSE a k fijo empate (parte A), **en condiciones reales del challenge Sobol pierde ~20%** por coste de muestreo.

---

**Conclusión en una frase:** Sobol no aporta nada que whitening no dé ya; sin whiten destruye el estimador; y es más lento → **CLOSED**, mantener `_SAMPLER="gaussian"`.

**Nota histórica (2026-06-21):** se probó LHS como proxy QMC en fnp antes del gate Sobol completo → CLOSED (ver secciones LHS). El comentario “scipy unavailable on grader” de esa fecha era **incorrecto** para folder+`requirements.txt`; aplicaba a venv local sin scipy o single-file submit.

**Código:** Sobol solo en `scripts/` — **no** en `estimator.py`.

#### Scipy cross-check @ k=9826 (`scripts/diag_sobol_scipy_check.py`, local)

Comparamos `sobol_prod` fnp vs `scipy.stats.qmc.Sobol(bits=32, scramble=True/False)`.
10 seeds × 16 batches, mismo pipeline (Acklam → anti → fold-whiten).

| config | MSE vs prod | ¿Grader? |
|--------|------------:|----------|
| **prod** | **1.000×** | sí (actual) |
| **scipy Owen** (`scramble=True`) | **0.953×** | **sí**, con `requirements.txt` + folder package |
| fnp digital-shift | 1.215× | sí (fnp-only) |
| scipy plain (`scramble=False`) | 1.312× | sí |

**Lectura:**

- **Owen (scipy)** baja MSE ~5% @ **mismo k** — submittable, pero **no** supera prod en condiciones reales del challenge.
- **fnp ≠ Owen** (digital shift); nuestro ablation fnp empata prod (~1.0×), este run fnp fue 1.21× (seed noise).

#### Owen packaged grader gate (`scripts/gate_sobol_owen_package.py`, 2026-06-23)

Gate completo: `whest validate`, wall-time, paired MSE @ **k propio de cada estimador** (10 seeds × 12 batches), adj_proxy, `whest run --runner subprocess --split mini`.

| métrica | prod (gaussian) | owen (scipy Owen) |
|---------|----------------:|------------------:|
| k @ budget | 9826 | 8772 (−10.7%, R_m trim) |
| predict wall | 142 ms | 174 ms (+32 ms) |
| MSE | 3.42e-06 | 4.32e-06 (**1.26× peor**) |
| adj_proxy | 7.09e-07 | 8.73e-07 (**1.23× peor**) |

- `whest validate` en `estimator_sobol_owen.py`: **OK**
- `whest run` mini subprocess prod vs owen: ambos exit 0
- **Gate adj:** FAIL (umbral PASS = owen adj < 0.97× prod)
- **Empaquetado:** single-file exige `estimator.py`; Owen A/B = folder package (`whest package --estimator .`) con `estimator.py` apuntando al sampler scipy + `requirements.txt` en la carpeta (el flag `--requirements` está deprecado — el archivo debe vivir en el folder).

**Veredicto final Sobol:** CLOSED — mantener `_SAMPLER="gaussian"`.

#### Sobol revisit post-Cholesky (`scripts/gate_sobol_revisit.py`, 2026-06-23)

Re-gate con prod **3.133e-7** (sym-einsum + Cholesky, k≈9942).

| | gaussian prod | scipy Owen |
|--|--:|--:|
| k @ budget | 9942 | 8880 (−10.7%) |
| sample wall | 5.2 ms | 47.5 ms |
| MSE @ **fixed k=9942** | 3.35e-06 | 3.99e-06 (**1.19× peor**) |
| paired MSE @ max k | 3.35e-06 | 4.28e-06 (**1.28× peor**) |
| adj_proxy | 5.26e-07 | 6.68e-07 (**1.27× peor**) |

- vs gate Owen @ eigh prod (2026-06-23): antes fixed-k Owen **0.953×** @ k=9826; ahora **1.19×** @ k=9942 con pipeline Cholesky
- **Veredicto revisit:** **FAIL reconfirmado** — no grader A/B; Cholesky no revierte el cierre Sobol

**Código:** Sobol en `scripts/` + `estimator_sobol_owen.py` (dev only) — **no** en prod.

#### Symmetric einsum cov (`estimator._batch_gram`, 2026-06-23)

[flopscope einsum guide](https://github.com/AIcrowd/flopscope/blob/main/website/content/docs/guides/einsum.mdx): `u.T @ u` cobra **2×** vs `fnp.einsum('ki,kj->ij', u, u, symmetry=…)`.

| | matmul (`u.T @ u`) | symmetric einsum |
|--|--:|--:|
| cov FLOPs @ n=4913, w=256 | 644M | 323M |
| k @ budget | 9826 | **9902** (+76) |
| cov max \|diff\| vs matmul | — | **0** (idéntico) |

- `whest validate`: OK
- `whest run` mini subprocess (5 MLPs): adj **2.78e-07**, exit 0
- adj_proxy estimado (1/k scaling): **0.992×** vs pre-fix — grader **3.206e-7** vs **3.357e-7** (**−4.5%**, better than local est)
- **Veredicto:** PROMOTED + **grader confirmed** — new official best.

#### Cholesky vs eigh whitening (`scripts/gate_cholesky_whiten.py`, 2026-06-23)

[flopscope linalg guide](https://github.com/AIcrowd/flopscope/blob/main/website/content/docs/guides/linalg.mdx): `cholesky` ~**5.6M** vs `eigh` ~**151M** FLOPs; fold via `solve(L.T, W0)`.

| | eigh (prod) | Cholesky A/B |
|--|--:|--:|
| fixed whiten FLOPs | 218M | 50M |
| k @ budget | 9902 | 9942 (+40) |
| full predict FLOPs | 42.10B | 42.10B (+1.5M — extra k domina) |
| L0 max \|Δ\| vs eigh | — | **0.90** (float32 drift) |
| paired MSE | 3.44e-06 | 3.35e-06 (**0.973×**) |
| adj_proxy | 7.64e-07 | 7.49e-07 (**0.981×**) |
| mini subprocess (3 MLPs) | 2.77e-07 | **2.43e-07** |

- `whest validate` en `estimator_cholesky_whiten.py`: OK
- **Gate adj (umbral PASS &lt;0.97×):** FAIL @ paired proxy (0.981×)
- **Mini subprocess** favorece Cholesky (~12%) — alta varianza vs public 50 MLPs
- **Veredicto:** **PROMOTED on public grader** (sub 311961 **3.136e-7**) — merge Cholesky into prod `estimator.py`.

#### Unscented Transform (`estimator_ut.py`, `scripts/gate_ut_vs_prod.py`, 2026-06-23)

**Hypothesis:** propagate `x ~ N(0,I)` with 2n+1 sigma points per ReLU layer (UT /
sigma-point filter) instead of MC — cheaper FLOPs, analytic closure.

**Implementation:** `estimator_ut.py` — fixed spread `n+λ=3`, **uniform weights**
`1/(2n+1)` (standard UT central weights are ≈−84 at n=256 and blow up Σ); PSD clip +
cov rescale; returns all layer UT means. Input **without** prod whitening (matches
grader truth definition). `whest validate`: OK.

| | prod MC | UT |
|--|--:|--:|
| predict FLOPs | 42.1B | 16.3B (**0.39×**) |
| wall predict | ~188 ms | ~556 ms |
| paired final MSE (5 seeds × 8 batches) | **3.64e-06** | **1.20e+00** (~3×10⁵× worse) |
| adj_proxy | **8.15e-07** | 3.16e-01 |

Per-layer UT MSE vs MC truth (8 seeds): L0≈0.25, L31≈**1.19** — error O(1) on
activations (~variance scale), not O(10⁻⁶) like prod.

**Hybrid UT-after-MC (conceptual):** MC already carries each trajectory L0→L31;
UT on `(μ_n, Σ_n)` of the batch is telescoping + Gaussian closure (see L20→31
+284% table) — not pursued as code.

**Veredict — CLOSED.** UT standalone (and UT-on-tail after MC) not viable at
depth=32; same bucket as covprop / telescoping. Artifacts kept for gate replay only.

### whest run wall-time check (2026-06-21, option B)

`whest run --split mini --runner subprocess --n-mlps 10 --seed 42` (apples-to-apples):

| Sampler | adj (mini) | mult | residual/MLP | effective |
|---------|----------:|-----:|-------------:|----------:|
| **gaussian** | **4.16e-7** | 0.1560 | 0.0157s | 4.24e11 |
| LHS | 4.50e-7 | 0.1554 | **0.0131s** | 4.23e11 |

On the **baked mini split**, gaussian wins despite **higher** residual wall-time.
LHS penalty is real but tiny; the issue is **MSE on mini doesn't improve** (4.50 vs 4.16).

Per-`predict()` on local build_mlp seeds still favored LHS — **local ≠ mini/public**.

**Verdict:** keep `_SAMPLER="gaussian"` (graded **3.642e-7**). LHS not recommended
for submit unless a future public A/B shows gain.

## Current production config (`estimator.py`)

```
Method:     L0 radial IS tilt + gaussian-antithetic + fold-Cholesky whiten
            (_sample_radial_antithetic + _radial_is_weights + weighted mean)
Fraction:   0.155  (k≈9942; ~15.75% util)
Graded best: **3.107e-7** (public split, 2026-06-23)
Prev best:   3.133e-7 (plain mean, sub 311962)
```

### Final-layer K=3 cumulant extrap (2026-06-21, local)

MC to depth L−1; estimate κ₁, κ₂, κ₃ of pre-activations `z = h @ W_L` from the batch;
final mean = `(1−β)·μ̂_MC + β·(E_G[ReLU] + Edgeworth κ₃ correction)` with Edgeworth
`(κ₃/6) ∫ relu(μ+σu) He₃(u) φ(u) du`.

| β | 20-seed final MSE | vs β=0 |
|---|------------------:|-------:|
| 0.00 | 8.712e-6 | — |
| 0.10 | 8.746e-6 | +0.4% worse |
| 0.50 | 9.157e-6 | +5.1% worse |
| 1.00 | 1.029e-5 | +18% worse |

At k=5571 (single seed): MC always beats gauss / extrap / blend for E[ReLU] mean.
Cumulant extrap helps in ARC paper mainly for **low-probability** (threshold), not here.

**Production:** `_EXTRAP_BETA=0` preserves grader score; code path ready for grader A/B.

### Layer-adaptive cov shrinkage (tried 2026-06-21, rejected locally)

Hypothesis: per-layer MSE differs → blend MC with cov means using
`α_l ∝ mc_var_l / (mc_var_l + cov_var_l)` plus final-layer Rao-Blackwell.

| Variant | 20-seed adj proxy | vs white 0.088 |
|---------|------------------:|---------------:|
| Layer-adapt shrinkage + RB | 6.63e-6 | ~7.5× worse |
| White 0.088 + RB final only | 6.52e-6 | ~7.4× worse |
| White 0.092 (no cov) | **8.71e-7** | ~1.02× better |

Per-layer MSE profile (layer-adapt, 8 seeds): L0≈1e-5, L1≈1.6e-5, L31≈7.4e-5 —
final layer dominates error (matches grader scoring focus). Cov variance tracks
MC batch variance scale but **cov means are biased**; shrinking toward them when
MC is noisy hurts. RB final layer adds closure bias too.

**Lesson:** use covariance as a *diagnostic* (where error concentrates), not as a
mean estimator — spend budget on more whitened MC samples instead.

---

## Shrinkage tuning (2026-06-21)

Grid over `frac ∈ {0.088…0.099}` × `α ∈ {0, 0.02, 0.03, 0.05, 0.08}` (12 seeds).

| frac | α | mean MSE (local) | util (analytical) | Notes |
|------|---|------------------:|------------------:|-------|
| 0.088 | 0.00 | 4.88e-6 | 8.22% | whitening-only baseline in sweep |
| 0.099 | 0.05 | **4.18e-6** | 9.92% | best local adj proxy; **mult≈1.06 on subprocess** |
| 0.092 | 0.05 | 4.59e-6 | ~9.2% | **chosen**: mult≈0.10007, subprocess adj≈3.72e-7 |
| 0.094 | 0.05 | — | ~9.4% | subprocess adj≈3.42e-7 but mult≈1.007 |

**Lesson:** push analytical FLOPs to ~9.2–9.8% effective, not 10%+ — wall-time
penalty (`λ·R`) pushes `frac=0.099` over the multiplier floor.

---

## ARC mlp_kprop official code benchmark (2026-06-21)

Cloned [mlp_cumulant_propagation](https://github.com/alignment-research-center/mlp_cumulant_propagation) locally (not shipped in this repo — clone separately to reproduce K=3 benchmarks).

| method | depth=4 mean MSE | depth=32 mean MSE |
|--------|-----------------:|------------------:|
| K=1 mean prop | 1.60e-1 | 3.83e-1 |
| K=2 cov (SIMPLE) | 1.82e-5 | 1.08e-4 |
| **K=3 factorized (paper best)** | **4.04e-6** | 1.22e-5 |
| naive MC (budget-matched k) | 1.01e-5 | 8.68e-6 |
| **whitened MC+anti (prod)** | 4.66e-6 | **2.89e-6** |

10 seeds @ depth=4 (k=51620); 5 seeds @ depth=32 (k=9104).

**Verdict:** Full paper K=3 (factorized + power cumulants + diagram summation) **beats our MC at depth=4** but **loses ~4× at depth=32**. Our naive Edgeworth final-layer extrap was the wrong slice of the paper; the win requires full-stack propagation. At challenge depth, whitened MC+anti remains best. K=3 still 9× better than K=2 @ depth=32 — depth is the bottleneck, not implementation quality.

---

## Δ = MC − CovProp diagnostic (2026-06-21, colleague hypothesis)

Script: `scripts/diag_mc_minus_covprop.py` — 20 seeds, depth=32, MC truth N=100k.

**Question:** Is CovProp bias stable across seeds (correctable) vs seed-specific noise?

### Per-layer CovProp MSE vs truth

| layer | cov MSE | mean-prop MSE | mean \|Δ_cov\| |
|-------|--------:|--------------:|---------------:|
| L00 | 6.8e-6 | 6.8e-6 | 2.08e-3 |
| L08 | 4.8e-5 | 9.2e-4 | 4.52e-3 |
| L31 | **9.5e-5** | 1.4e-3 | 5.75e-3 |

CovProp >> mean-prop, but final MSE **~9.5e-5** vs prod whitened MC **~2.9e-6** (~33× worse).

### Is Δ stable across seeds? **No.**

| metric @ L31 | value |
|--------------|------:|
| mean(Δ) | −4.87e-3 |
| pairwise corr(Δ_i, Δ_j) across seeds | **−0.006** (p90=0.08) |
| Oracle: subtract mean Δ per neuron (uses all seeds) | MSE 9.5e-5 → 6.8e-5 (**72% residual**) |
| R² predicting mean(Δ) from cov stats | **0.33** |

Δ is **not** a fixed bias vector — it varies almost independently per seed. Cross-seed correction is not viable.

### Control variate ρ² @ L31 (K=20k)

| surrogate (E known?) | mean ρ² | ceiling |
|----------------------|--------:|--------:|
| linear path (yes, E=0) | 0.002 | 1.00 |
| first-1-relu + linear (yes) | 0.003 | 1.00 |
| first-8-relu + linear (yes) | 0.031 | 1.03 |
| first-30-relu + linear (no) | 0.282 | 1.39 |
| cov/mean prop scalar (yes) | ~0 | 1.00 |

Surrogates with **known E[g]** have ρ²≈0 → **zero CV gain**. High-ρ surrogates need unknown means.

**Verdict:** Hybrid analytic+MC bias correction and control variates are **ruled out at depth=32**. Remaining levers: MC variance (frac tuning, orthogonal sampling), not structure exploitation.

---

## Telescoping MC — closure bias profile (10 seeds, k=9104)

Measured: MC through layers 0..pivot, then Gaussian-ReLU cov projection pivot→L31.

| pivot | mean_mse | vs MC-only | layers_cov |
|-------|----------|-----------|-----------|
| MC-only (k=9104) | 5.515e-06 | **baseline** | 0 |
| L30→31 | 7.009e-06 | +27% | 1 |
| L28→31 | 9.741e-06 | +76% | 3 |
| L26→31 | 1.250e-05 | +127% | 5 |
| L24→31 | 1.504e-05 | +173% | 7 |
| L20→31 | 2.116e-05 | +284% | 11 |
| L00→31 | 9.323e-05 | +1590% | 31 |

**Verdict:** Gaussian closure bias is monotonically increasing. Even 1 analytical layer (L30→31) adds +27% error. Telescoping MC and any hybrid analytical-projection approach are definitively ruled out. Pure whitened MC with antithetic sampling remains the best strategy.

---

## Orthogonal MC benchmark (2026-06-21, colleague direction #1)

**Hypothesis:** QR block-orthogonal samples reduce per-sample variance vs i.i.d. Gaussian.

20 seeds, K=9409, depth=32. Orthogonal blocks: [Q; −Q] for random 256×256 QR matrices.

| sampler | mean MSE | worst | p75 | vs prod |
|---------|--------:|------:|----:|--------:|
| **A: gaussian-anti+whiten (prod)** | **4.103e-6** | 2.40e-5 | 4.81e-6 | — |
| B: ortho-anti no-whiten (QR) | 4.189e-6 | 1.11e-5 | 5.92e-6 | +2% |
| C: ortho-anti+whiten | 5.065e-6 | 1.67e-5 | 6.58e-6 | +23% |

**Key findings:**
- Orthogonal sampling provides **no improvement** over production at depth=32 (20-seed confirmed).
- Whitening *destroys* orthogonal structure (C worse than B) — the eigh transform mixes rows.
- An initial 6-seed test suggested −24%; this was pure noise. Always use ≥20 seeds.
- **Colleague direction #1 closed.** Hadamard/QR/SORF ruled out experimentally.

**Effective rank collapse (why):** The activation batch collapses to ~3.4 effective dimensions by L31. Whitening already aligns samples with the dominant subspace — additional orthogonality between rows adds nothing once the subspace is covered.

| layer | eff_rank | note |
|-------|--------:|------|
| L00 | 254 | near-full (Gaussian input) |
| L08 | 21 | collapsed |
| L31 | **3.4** | ~3D output subspace |

---

## Final-layer-only: return zeros for L0–L30

**Insight** (confirmed by leader's `all-layers MSE = 0.754`): the grader only scores the
final layer.

**Analysis:** intermediate `fnp.mean` FLOPs cost only `width` per sample vs `2n²` for
each matmul — negligible. Skipping them with `frac=0.155` gives **0.0%** change in final
MSE (verified locally over 20 seeds). Bumping frac=0.155→0.160 (+304 samples) gave 7.2%
better MSE locally but +3.2% compute; net adjusted score ≈ break-even (MSE∝1/k for MC).

**Current code:** zeros for L0–30 + frac=0.155 (same as best graded 3.520e-7). Structure
is cleaner and matches the leader's signature (`all-layers MSE ≈ 0.75`).

---

## FLOP optimization: fold whitening + half-covariance (zero-bias, +4.4% samples)

`budget_summary()` showed matmul = **99.3%** of FLOPs (35 calls, 41.88B). Breakdown
per run @ k=9409: 32 forward matmuls (39.5B) + cov xᵀx (1.23B) + whiten transform
x@inv_sqrt (1.23B) + inv_sqrt build (33.5M). Everything else (eigh, ReLU, RNG, mean)
< 0.7% combined. `fnp.zeros`/`concatenate`/`stack`/`transpose` confirmed **0 FLOPs**.

**Two algebraically-exact rewrites (no bias — verified < 1e-6 vs separate path):**

1. **Fold whitening into W0:** `x_white @ W0 = x @ (inv_sqrt @ W0)`. Precompute
   `W0' = inv_sqrt @ W0` (one k-independent 2w³ matmul) → the per-sample transform
   matmul (2·k·w² = 1.23B) disappears.
2. **Half-covariance:** for antithetic `x = [u; -u]`, `xᵀx = 2·uᵀu` exactly, so cov
   is built from the first half (k·w² instead of 2·k·w²) → saves 0.61B.

**Result:** per-sample cost 68w² → 65w²; k **9409 → 9826** at the same frac=0.155
(flops_used 15.48%). Variance ∝ 1/k → expected final-layer MSE −4.2%, no compute
penalty. Fold + half-cov both confirmed exact (float32 roundoff only).

---

## Adaptive variance samplers (plan execution, 2026-06-21)

Implemented three flagged methods in `estimator.py` with default unchanged
(`_METHOD="baseline"`):

- `adaptive_is`: pilot + adaptive radial importance mixture (unbiased weights)
- `radial_stratified`: fixed radial mixture blocks + importance weights
- `internal_cv`: independent-pilot control variate with estimated `beta`

Used a paired temporary harness (fixed seeds, same truth) to report MSE p50/p90,
utilization, adjusted proxy, and ESS for IS methods. The harness was removed after
the methods failed promotion gates to keep production code clean.

20-seed benchmark (`truth_n=80k`, budget=272B):

| method | MSE mean | util | ESS ratio | adjusted proxy | vs baseline |
|--------|---------:|-----:|----------:|---------------:|------------:|
| **baseline** | **4.061e-6** | 0.1548 | 1.000 | **6.285e-7** | — |
| radial_stratified | 3.647e-4 | 0.1548 | 0.451 | 5.647e-5 | +8884% |
| adaptive_is | 2.575e-3 | 0.1556 | 0.328 | 4.006e-4 | +63643% |
| internal_cv | 1.600e-5 | 0.1559 | 1.000 | 2.494e-6 | +297% |

**Verdict / gates:**

- All three methods fail promotion gates (paired adjusted proxy and tail metrics).
- No method qualifies for grader A/B; production remains baseline fold-whiten + half-cov.
- Root cause for IS methods: low ESS and mismatch with whitening-dependent transform.
- Internal CV is stable but under-correlated; variance reduction is insufficient.

---

## Finite-width / analytical-closure ceiling study (decisive)

Goal: settle whether a *structural* method (NNGP / covariance propagation +
finite-width correction, as suggested by colleague) can beat MC. Instead of
building yet another biased estimator, we measured the **ceilings** directly by
feeding the *true* final pre-activation moments (from 1.5M-sample MC over 6
seeds) into closed-form ReLU-mean closures. Scripts: `scripts/diag_finite_width.py`
(ceilings) and `scripts/diag_gc_estimator.py` (real-budget estimator test).

**Ceilings (MSE on final-layer mean, exact moments):**

| Method | MSE | vs best graded 3.357e-7 | Notes |
|--------|-----|--------------------------|-------|
| Infinite-width const `sqrt(1/π)` | 1.003e0 | 3.0e6× | signal is 100% finite-width |
| Gaussian closure (2-mom: μ,σ)    | 1.503e-6 | 4.48× worse | non-Gaussianity dominates |
| Gram-Charlier (4-mom: +skew,kurt)| 3.311e-8 | **0.10× (10× better)** | tantalizing ceiling |

- Final pre-activations are clearly non-Gaussian: mean \|skew\|=0.41, mean \|excess-kurtosis\|=0.39.
- This explains *why every covariance/NNGP/finite-width method failed*: the bottleneck
  is the **Gaussian closure assumption**, not the accuracy of the propagated moments.
  Even perfect (finite-width-corrected) covariance tops out at 1.5e-6 — 4.5× worse than MC.

**Does the 10× Gram-Charlier ceiling survive moment estimation? (NO)**

At our real per-MLP budget (N≈9800 samples), estimating the 4 moments from the
*same* samples and plugging into Gram-Charlier (192 disjoint sub-batches, 4 seeds):

| Estimator | MSE @ N=9800 | vs direct MC |
|-----------|--------------|--------------|
| direct MC `mean(ReLU(z))` | 6.849e-6 | 1.000× |
| Gaussian (sample μ,σ)     | 8.276e-6 | 1.208× (worse) |
| Gram-Charlier (sample 4-mom) | 6.882e-6 | **1.005× (no gain)** |
| Gram-Charlier, skew/kurt shrunk ×0.5 | 7.238e-6 | 1.057× (worse) |

**Verdict — analytical direction is exhausted:**

- The 10× ceiling is **unreachable** because sample skew/kurtosis noise
  (std ≈ √(6/N), √(24/N)) cancels the closure benefit at our budget.
- Asymptotics confirm it: direct MC is unbiased (MSE→0 as 1/N), Gram-Charlier
  has a 3.3e-8 bias floor. They cross right around N≈9800 → neither wins.
- Predicting `E[ReLU]` is fundamentally a **first-moment** problem; MC's sample
  mean is already an efficient unbiased estimator. Closures either (a) are
  biased by non-Gaussianity, or (b) need high-order moments whose estimation
  variance eats the gain.
- Conclusion: no structural/analytical method (NNGP, cov-prop, cumulant K=3,
  Gram-Charlier, finite-width corrections) beats optimized MC at depth=32, N≈1e4.
  The remaining lever is **lowering MC per-sample variance** (the leader's edge),
  not replacing MC with a closure.

---

## Layer-skipping / multigrid-coarsening study (decisive)

Idea (PDE adaptive-mesh analogy): skip layers for a cheaper forward and spend the
saved FLOPs on more samples. Tested both regimes via `scripts/diag_layer_skip.py`
(coarse_m = `ReLU(a^(m) @ W_last)`, skipping hidden layers m+1..L-2). N=40k, 4 seeds.

| hidden kept | skipped | cost | corr(coarse,full) | bias² | Var(f−g)/Var(f) |
|-------------|---------|------|-------------------|-------|------------------|
| 30 | **1** | 97% | **0.134** | 1.4 | 1.37 |
| 24 | 7 | 78% | 0.118 | 1.4 | 1.55 |
| 16 | 15 | 53% | 0.095 | 1.3 | 1.86 |
| 8 | 23 | 28% | 0.061 | 1.2 | 3.21 |
| 1 | 30 | 6% | 0.010 | 0.7 | 8.04 |
| 31 | 0 | 100% | 1.000 | 0 | 0 (full) |

**Verdict — both regimes dead:**

- **Biased (replace fine with coarse):** bias² ≈ 0.7–1.4 vs MSE target ~1e-7.
  ~7 orders of magnitude too large; more sampling (1/N variance) can't compensate.
- **MLMC (unbiased telescoping):** needs Var(f−g)/Var(f) << 1; measured ≥ 1.35 at
  *every* level → the correction term is harder to estimate than f itself. MLMC
  would increase variance.
- **Root cause:** skipping a *single* hidden layer collapses corr 0.72→0.13. Each
  `ReLU(·@W)` with random W is a near-orthogonal mixing map; the final weight
  expects exactly `a^(L-2)`. There is no cheap coarse surrogate correlated with the
  deep net — depth cannot be short-circuited. Same wall as control variates (ρ²≈0)
  and analytic closures.

---

## Per-sample variance-reduction ladder + score-structure analysis (decisive)

Goal: find the leader's ~34% lower per-sample variance. Measured estimator MSE
(= variance) at fixed k=1024, 160 batches, 3 seeds (`scripts/diag_variance_reduction.py`).

| sampler | MSE | reduction vs plain | vs production |
|---------|-----|--------------------|----------------|
| plain (iid)              | 7.69e-5 | 1.00× | 0.44× |
| antithetic               | 6.36e-5 | 1.21× | 0.54× |
| **whiten**               | 3.73e-5 | **2.06×** | 0.91× |
| whiten+anti (production)  | 3.41e-5 | 2.26× | 1.00× |
| orth+whiten+anti          | 3.46e-5 | 2.23× | 0.99× (no gain) |

- **Whitening is the workhorse (2.06×)**; antithetic adds little (nonlinearity
  breaks input symmetry after layer 0). Orthogonal-Gaussian adds nothing (re-confirmed).
- `[u;-u]` makes **all odd input moments exactly 0**; whitening fixes the 2nd
  moment. So input moments 1,2,3 are already matched exactly to N(0,I). Only 4th
  order remains, which orthogonal sampling already probes — no gain.
- **We are at the generic unbiased variance-reduction ceiling.**

**Score-structure consequence.** With `mse ≈ V/k` and `F_m ≈ c·k + fixed`:

```
score(k) ≈ (V·c)/B  +  V·(fixed + λ·R_m)/(B·k)
```

- The score floors at the fundamental value **`V·c/B`** (V = variance/sample,
  c = forward FLOPs/sample, B = budget). Any k ≥ k* gives ≈ the same score.
- **V** (variance/sample): at ceiling (above).
- **c** (forward FLOPs/sample = `depth·2w²`): irreducible — identical for everyone
  under flopscope; layer-skipping to lower it is catastrophically biased (see above).
- **fixed + λ·R_m**: ours ≈ 2e9 of C_m=4.42e10 (~4.5%), mostly `rng.standard_normal`
  + Python loop overhead. This is the ONLY accessible lever, worth ~a few %.

**Verdict:** the MC approach is at its fundamental floor. The remaining gap to the
leader is small and only reachable via (a) a variance trick beyond all known
generic methods (the open research problem), or (b) shaving R_m/fixed costs for
marginal gains. No structural shortcut exists (analytical, MLMC, CV all blocked
by deep ReLU decorrelation).

---

## Fine frac sweep + pipeline audit (2026-06-21)

Scripts: `scripts/bench_frac_sweep.py`, `scripts/bench_pipeline_audit.py`
(10 seeds, 20 batches, numpy production path)

### Fine frac sweep (0.140–0.220, step 0.005)

| frac | k | adj_proxy |
|------|---|-----------|
| 0.140 | 8870 | 6.292e-07 |
| **0.150** | **9508** | **6.191e-07** ← local best |
| 0.155 (prod) | 9826 | 6.279e-07 |
| 0.220 | 13968 | 7.157e-07 |

- Local optimum **frac≈0.150** (not 0.155); improvement ~**1.4%** on adj_proxy vs 0.155.
- Above 0.170, adj_proxy rises monotonically (more util penalizes faster than MSE falls).
- Confirms grader A/B at frac=0.5 (3.611e-7): higher util hurts us; leader at 24.67%
  can afford more compute because their per-sample V is lower.

### Pipeline audit at k=9826 (per-sample variance)

| mode | MSE | V=mse·k | vs prod_fold |
|------|-----|---------|--------------|
| iid | 7.350e-06 | 0.0722 | 1.982× |
| anti_only | 6.470e-06 | 0.0636 | 1.745× |
| whiten_half | 3.708e-06 | 0.0364 | 1.000× |
| whiten_full | 3.708e-06 | 0.0364 | 1.000× |
| whiten_nofold | 3.708e-06 | 0.0364 | 1.000× |
| **prod_fold** | **3.708e-06** | **0.0364** | **1.000×** |

- **No variance inflation** from fold-whiten or half-covariance: all whiten paths tie exactly.
- Whitening accounts for ~2× gain vs antithetic-only; pipeline implementation is clean.
- Gap to new leader (~31% lower V) is **not** explained by a bug in our fold/half-cov path.

---

We tested the "effective-rank / active subspace" hypothesis directly before
building any sampler (`scripts/diag_active_subspace_stability.py`, 20 seeds,
pilot 4096 each, width=256 depth=32).

Method summary:
- For each seed, compute final-layer activation covariance and top output PCs.
- Build a mean sensitivity map `J_mean ~= Π_l (W_l * p_l)` where
  `p_l = P[z_l > 0]` from the pilot batch.
- Back-project top output PCs to input: `V_in = J_mean @ Q_top`, orthonormalize
  to get a rank-4 active input subspace `U_in`.
- Compare `U_in` across seed pairs via principal-angle affinity and chordal distance.

Results:
- Final-layer effective rank is low but not ultra-low:
  mean `eff_rank = 5.83` (p25=5.10, p75=6.95).
- PCs for 95% output variance: mean `r95 = 17.6` (median 17.5), not 3-4.
- Input active-subspace alignment across seeds is essentially random:
  - mean cos(principal) `0.1037` vs random `0.1009`
  - Fro affinity/rank `0.0159` vs random `0.0150`
  - chordal distance `1.9840` vs random `1.9849`

Verdict:
- There is low-dimensional structure per-seed, but **not stable across seeds**.
- Active-subspace sampler is unlikely to transfer on leaderboard distribution;
  do not invest in full implementation yet.

### Definitive oracle gate (2026-06-21, `scripts/diag_active_subspace_oracle.py`)

Revisited with the **correct** per-MLP question: even with the TRUE active input
subspace (oracle `E[J^T J]` from 1024 samples), does input-side structured sampling
beat production whiten+antithetic?

10 seeds, k=4096, 28 paired batches, rank=4.

| estimator | mean MSE | vs prod |
|-----------|----------|--------:|
| **prod (whiten+anti)** | **7.334e-06** | **1.000x** |
| pilot_active (no whiten) | 2.877e-05 | 3.923x worse |
| pilot_active_whiten | 1.300e-05 | 1.772x worse |
| **oracle_active (true U)** | 2.642e-05 | **3.603x worse** |
| oracle_active_aware | 1.404e-05 | 1.915x worse |

- Pilot/oracle subspace affinity within same MLP: **mean 0.964** (p25=0.963) — directions
  ARE recoverable per MLP (colleague correct on this point).
- But even the **oracle** (perfect active directions, no pilot error) is ~3.6× worse
  without global whiten, and ~1.9× worse with active-aware partial whiten.
- Output rank-r projection preserves sample mean exactly (ratio 1.000x) — low-rank
  output covariance does not help mean estimation via output PCA.

**Final verdict — active subspace CLOSED for this pipeline:**
- Structure exists and is estimable per MLP, but asymmetric input sampling in those
  directions **hurts** vs global whitening (which symmetrically matches batch moments
  in all 256 dims). Whitening and active-subspace sampling are in tension; production
  already captures the usable symmetric gain. Gram-Charlier revival in active coords
  has no path without a stable map from few scalar projections → 256 neuron means.

---

### Steps A & B: shrinkage whitening + final-layer CV (`scripts/diag_variance_ab.py`)

15 seeds, k=4096, 24 batches each, production fold-whiten pipeline.

#### A) Shrinkage whitening `cov ← (1−α)cov + αI` before `eigh`

| α | mean MSE | vs prod (α=0) | note |
|---|----------|---------------|------|
| **0.000** | **7.781e-06** | **1.000×** | baseline |
| **0.010** | **7.505e-06** | **0.965×** | ~3.5% lower V, no obvious bias |
| 0.025 | 9.043e-06 | 1.162× | biased |
| 0.050 | 1.610e-05 | 2.069× | biased |
| 0.100 | 4.281e-05 | 5.502× | biased |
| 0.200 | 1.209e-04 | 15.543× | biased |

- Sweet spot is narrow: **α=0.01 only**; α≥0.025 injects systematic error (over-shrinks ill-conditioned directions).
- Distinct from earlier layer-adapt cov shrinkage (rejected ~7.5× worse): this shrinks the **batch covariance used for whitening**, not propagated layer covs.
- **Verdict:** marginal (~3.5% MSE), below ~5% promotion gate; optional grader A/B if chasing leader V gap. Do not use α≥0.025.

#### B) Final-layer Gaussian-closure control variate

| metric | value |
|--------|-------|
| per-neuron ρ (MC vs batch GC) across batches | mean=0.612, p25=0, p75=1.0 |
| mean ρ² | 0.587 → theoretical ceiling **2.42×** |
| cross-vector ρ(MC−truth, GC−covprop) | mean=0.983, ρ²=0.967 |
| cov-prop final-layer bias MSE vs truth | **9.534e-05** (~13× raw MC MSE scale) |
| pilot CV (B=96, seed 0) | plain=GC-CV, **1.000×**, β=0.997 |

- Batch-level Gaussian closure is correlated with MC (ρ²≈0.59) but cov-prop anchor is **heavily biased** at depth 32.
- Optimal β→1 pulls estimate toward the biased control → **zero variance win** in pilot.
- **Verdict — final-layer GC CV CLOSED** (same family as global Δ=MC−CovProp ρ²≈0 finding; per-batch GC does not escape depth bias).

---

### Filtered PCA / CKM22 (`scripts/diag_filtered_pca.py`)

CS224 lec10 / Chen-Klivans-Meka: learn relevant input subspace via
`M_h = E[1[|F(x)|≥τ] · (xxᵀ−I)]` with `F(x)=‖z_L‖₂`, then sample antithetic in top‑r
eigen-directions (rank 4).

10 seeds, k=4096, 28 batches; pilot=512, oracle=4096.

| estimator | mean MSE | vs prod |
|-----------|----------|--------:|
| **prod (fold-whiten+anti)** | **6.870e-06** | **1.000×** |
| plain_pca (no filter, Attempt 1) | 2.565e-05 | 3.73× worse |
| fpca_pilot | 3.258e-05 | 4.74× worse |
| fpca_pilot_whiten | 2.034e-05 | 2.96× worse |
| fpca_oracle | 3.194e-05 | 4.65× worse |
| fpca_oracle_aware | 2.366e-05 | 3.45× worse |

- Top eigenvectors of `M_h` have **~random affinity** with CKM22 `span(W0)` (0.097) and
  Jacobian active basis (0.107) — filter uses deep `F(x)`, not first-layer structure.
- Filter pass rate ≈50% (τ = median |F|); structured sampling in filtered directions
  **hurts** vs symmetric global whitening at layer 0.

**Verdict — Filtered PCA CLOSED for mean estimation:** subspace recovery for *learning*
does not transfer to lower-variance MC for *E[ReLU(z_L)]*.

---

### LHS vs production (`scripts/diag_lhs_vs_prod.py`)

Latin Hypercube (fnp path, same as `estimator._lhs_normal`) vs Gaussian production.

15 seeds, 24 batches @ k=4096; confirm @ k≈9826 on seeds 0–4.

| config | mean MSE @ k=4096 | vs prod |
|--------|------------------:|--------:|
| **prod (Gauss+anti+fold-whiten)** | **7.239e-06** | **1.000×** |
| **lhs_only** (LHS, no whiten) | 1.030e-05 | **1.423× worse** |
| lhs_anti | 1.388e-05 | 1.918× worse |
| lhs_prod (LHS+anti+fold-whiten) | 7.772e-06 | 1.074× worse (mean) |
| gaussian_iid | 1.582e-05 | 2.185× worse |

@ k≈9826 (5 seeds): prod 4.13e-6, lhs_only 1.30× worse, **lhs_prod 0.912×** (marginal win).

- **LHS-only** clearly loses: stratification without whitening/anti is ~40% worse.
- **LHS + production whitening** ties or slightly wins at production k on small subset but
  loses on 15-seed mean @ k=4096; whitening already matches low-order moments QMC targets.
- Consistent with prior grader note: keep `_SAMPLER="gaussian"`.

**Verdict — LHS-only CLOSED; LHS+whiten marginal / not promoted.**

---

### LHS-prod @ max budget with R_m accounting (`scripts/bench_lhs_prod_budget.py`)

**Pipeline order (literature + our stack):**

1. LHS strata on `[0,1]^d` (independent marginals)
2. `Φ⁻¹` → `N(0,I)` (Iman/Conover; SILHS steps 1–2)
3. Antithetic `[u; -u]`
4. Empirical batch fold-whiten @ W₀ (**after** LHS, not before)

Whitening *before* LHS mixes dimensions and destroys stratification (Cholesky/correlation
must come **after** independent LHS→normal — Deutsch 1998, OpenTURNS correlated-LHS docs).
Our whitening is an unbiased batch moment correction on the integration domain `N(0,I)`;
QMC already targets that domain, so LHS adds little once whitening is on.

**Budget @ 272B, frac=0.155, λ=1e11:**

| quantity | gaussian (prod) | lhs (R_m-adjusted) |
|----------|----------------:|-------------------:|
| k | **9826** | **4438** (−54.8%) |
| configured ΔR | — | 0.23 s → **23.0e9** FLOP-equiv subtracted |
| measured ΔR (sample @ k=9826) | 6.9 ms | 206.7 ms → **20.0e9** |

15 seeds × 20 batches, paired vs prod:

| config | k | mean MSE | adj_proxy (MSE×C_m/B) | vs prod MSE |
|--------|--:|---------:|----------------------:|------------:|
| **prod @ k_g** | 9826 | **3.583e-06** | **7.687e-07** | **1.000×** |
| lhs_prod @ k_g (same k) | 9826 | 3.541e-06 | 1.047e-06 | 0.988× |
| lhs_prod @ k_l (budget k) | 4438 | 6.635e-06 | 1.401e-06 | 1.852× |
| lhs_wrong_order @ k_g | 9826 | 3.237e-06 | 9.575e-07 | 0.904× |

- **Same k:** LHS-prod MSE ties/slightly wins (0.99×) but **adj_proxy 1.36× worse** — R_m
  from ppf/argsort dominates any QMC gain.
- **Budget-adjusted k:** half the samples → **1.85× MSE**, **1.82× adj_proxy** — not viable.
- **Wrong order ablation** (whiten Gaussian then replace with LHS, no re-whiten before forward):
  MSE 0.90× at same k but adj_proxy still 1.25×; fold-whiten in forward partially recovers.
  Confirms order matters for theory; at production k the effect is drowned by R_m.

**Verdict — LHS-prod CLOSED for grader submit.** Keep `_SAMPLER="gaussian"`. Code path
ready (`_SAMPLER="lhs"`, `_sample_count(..., sampler="lhs")` subtracts λ·ΔR) for optional A/B.

---

### LHS R_m trim + production R_m audit (`bench_lhs_rm_trim.py`, `audit_prod_rm.py`)

**Question:** can faster ppf (Acklam) + permutation-without-argsort bring LHS R_m to
Gaussian levels before closing LHS?

**LHS stage breakdown @ n=4913, width=256:**

| stage | ms | note |
|-------|---:|------|
| strata build | 8 | cheap |
| argsort (fnp) | 69 | replaceable |
| perm cols (numpy) | 18 | 3.8× faster — **not grader-safe** |
| ppf flopscope | 66 | **dominant** |
| ppf Acklam (numpy) | 35 | 2.4× faster — max\|Δ\|≈0.18 on z |
| **lhs_current total** | **~199** | **38× gaussian (5 ms)** |
| **lhs_ceiling (np perm+Acklam)** | **~81** | **15× gaussian — best-case engineering** |

Even the **numpy ceiling** (infeasible on grader: pure numpy perm + Acklam) stays **15×**
slower than `standard_normal`. At **same k=9826**, projected adj_proxy still **~1.4–1.6×
worse** than prod (MSE 0.99× cannot compensate for +70–95 ms sample R_m). Permutation
alone in fnp does not help (column-wise argsort same asymptotics as matrix argsort).

**Production R_m audit @ k=9826:**

| stage | ms | % wall | in F_m? |
|-------|---:|-------:|---------|
| sample_inputs | 8 | 5% | partial |
| whiten_fold | 14 | 9% | yes (eigh tracked) |
| hidden L1–L30 | 140 | **87%** | yes |
| final+mean | 2 | 1% | yes |
| pack zeros | 0 | 0% | free |

- flopscope `ctx.residual_wall_time_s ≈ 0` — production path has **no hidden R_m** like LHS ppf.
- `eigh` inside `_whiten_fold`: 5.4 ms wall, but **already counted in F_m** (151M FLOPs @ w=256).
- What-if: halving sample R_m → **+94 samples (+1%)**; trimming eigh wall-time → **+94 samples** —
  negligible vs leader ~31% variance gap.

**Verdict — two different mechanisms:**

1. **LHS:** real variance gain (~1% MSE) swamped by **avoidable-but-uncloseable** ppf R_m
   (15× floor even with optimal engineering outside fnp).
2. **Production / leader gap:** **not** the same failure mode. Prod has no large untracked
   fixed cost; leader edge is likely **variance-per-FLOP** (method, frac, k tuning), not
   eigh/sample overhead hiding in R_m.

---

### LHS-prod FINAL with corrections (`bench_lhs_prod_budget.py`, 2026-06-22)

Implemented in `estimator.py`:
- `_acklam_ppf` — fnp-only Acklam Φ⁻¹ (max\|Δ\|≈0.18 vs flopscope ppf)
- `_lhs_normal_fast` — argsort + Acklam (`_SAMPLER="lhs_fast"`, grader-candidate)
- `_lhs_normal_ceil` — numpy column perm + Acklam (`_SAMPLER="lhs_ceil"`, diagnostic)

**Measured @ k=9826 (15 seeds × 20 batches):**

| sampler | sample ms | ΔR vs prod | k_budget | MSE @ k_g | adj @ k_g |
|---------|----------:|-----------:|---------:|----------:|----------:|
| **prod** | 7.5 | — | 9826 | **3.464e-06** | **7.145e-07 (1.00×)** |
| lhs_prod | 205.8 | +198 ms | 4438 | 3.314e-06 (0.96×) | 9.119e-07 (**1.28×**) |
| **lhs_fast** | 128.5 | +121 ms | 8068 | 3.335e-06 (0.96×) | 8.485e-07 (**1.19×**) |
| **lhs_ceil** | 77.4 | +70 ms | 8888 | **3.168e-06 (0.92×)** | 7.401e-07 (**1.04×**) |

@ budget-adjusted k: lhs_fast 1.23× adj, lhs_ceil 1.11× adj — both still lose.

- **Acklam fnp** saves **77 ms** sample vs lhs_prod (38% faster) but remains **16×** gaussian.
- **numpy perm ceiling** best case: **8.5% lower MSE** at same k, adj **1.04×** — closest but
  **fails 3% promotion gate** and is **not grader-safe** (numpy perm outside flopscope).
- **Verdict unchanged:** keep `_SAMPLER="gaussian"`. LHS statistically real, engineering
  ceiling insufficient for submit.

---

### Antithetic vs LHS — elección excluyente (2026-06-22)

**Pregunta:** si solo puedes tener whitening + **una** técnica de reducción de varianza,
¿antithetic o LHS? ¿Qué pasa si quitas antithetic?

Setup: k=9826, width=256, depth=32. Whitening siempre activo. Sin anti → `_whiten` +
matmul W₀; con anti → `_whiten_fold` + `[u;−u]`. LHS usa `lhs_fast` (Acklam fnp).

**Quitar antithetic (Gaussian):**

| config | MSE vs prod | adj vs prod | sample ms |
|--------|------------:|------------:|----------:|
| **gauss + anti + whiten (prod)** | 1.00× | **1.00×** | 9.8 |
| gauss + whiten, sin anti | 1.18× peor | 1.22× peor | 21.2 |

Grader confirma: anti+white **3.642e-7** vs white-only **4.136e-7** (−12% con antithetic).

**Elección excluyente (whitening fijo, solo una VR extra):**

| elección | MSE vs prod | adj vs prod | sample ms |
|----------|------------:|------------:|----------:|
| **Gaussian + antithetic** ✓ | 1.00× | **1.00×** | ~10 |
| LHS + antithetic | 1.14× peor | 1.47× peor | ~134 |
| Gaussian sin antithetic | 1.18× peor | 1.22× peor | ~21 |
| LHS sin antithetic | 1.19× peor | 1.94× peor | ~279 |

**Por qué no son intercambiables:**

- **Antithetic:** simetría exacta `[u;−u]` → media 0; encaja con fold-whiten + half-cov;
  costo ~0 (concatenar signos).
- **LHS:** estratifica marginales; whitening ya fuerza mean=0 y cov=I en el batch → poca
  ganancia extra; costo alto (ppf/argsort R_m).

**Regla práctica:** whitening (imprescindible, ~2×) → antithetic (sí, +12–18%) → LHS (no).
No quitar antithetic para poner LHS.

**Verdict — antithetic >> LHS.** Mantener prod (`gaussian` + anti + fold-whiten).

---

### L0 cumulant / analytical prior gate (`scripts/diag_l0_prior.py`, 2026-06-22)

**Pregunta:** ¿usar propagación analítica solo en L0 como prior del MC (L1–L31)?

**Hermite en L0:** **no** en este gate — usamos K=1/K=2 (mean/cov prop):
- `E[ReLU(N(μ,σ²))]` con Φ, φ (`examples/02`) = cierre **exacto de 1er momento** por neurona.
- Cov-prop gain en ReLU (`examples/03`) = K=2 (Hermite completo solo hace falta para **skew conjunto** K=3 + diagram summation del paper).

| config | MSE vs prod @ k=9826 |
|--------|---------------------:|
| **prod (whiten+anti MC)** | **1.000×** |
| l0_cov_gauss (h0~N(μ,Σ) cov-prop L0 + MC) | **696× peor** |
| l0_mean_diag (h0 diagonal mean-prop + MC) | **649× peor** |
| cv_meanprop (blend → mean-prop final) | **373× peor** |

L0 **mean** analítico vs truth (solo capa 0, sin whitening): MSE ≈ **7.8×10⁻⁵** (razonable).
Fallo al usarlo como prior: el híbrido **salta whitening + x@W0** y trata h0 como Gaussiana post-ReLU;
la post-ReLU **no es Gaussiana**; el target es L31, no L0.

**Verdict — L0 prior CLOSED.** Hermite/K=3 en L0 no cambiaría esto si K=2 Gaussiano ya colapsa.

---

### eigh FLOP coefficient bug + prod R_m audit (`scripts/diag_eigh_flops.py`, 2026-06-22)

**Hallazgo:** `_sample_count` usaba `151M` @ w=256 (≈ correcto) pero `1.51·w³` en el
`else` — **~6× bajo** vs flopscope real (`9·w³`, Golub & Van Loan).

| width | flopscope eigh | 9·w³ | old 1.51·w³ (bug) |
|------:|---------------:|-----:|------------------:|
| 128 | 18.9M | 18.9M | **3.2M** |
| 256 | 151.0M | 151.0M | 25.3M |
| 512 | 1208M | 1208M | 203M |

**Fix:** `_EIGH_FLOP_COEF = 9.0`, `_eigh_flops(width) = int(9·w³)` en `estimator.py`.
@ w=256 competition: **k sin cambio (9826)** — 151M vs 150_994_944 redondea igual.

**¿Varía width en el grader?** Phase-1 eval es **fijo 256×32** (`docs/how-to/use-evaluation-datasets.md`).
El bug era **inocuo para submit actual**; corregido por si width varía en validación local.

**Prod R_m (Gaussian path @ k=9826):**

| métrica | valor |
|---------|------:|
| `ctx.residual_wall_time_s` (predict completo) | **0.00 ms** |
| `ctx.residual` (`_whiten_fold` / eigh) | **0.00 ms** |
| eigh wall-time (fnp) @ w=256 | ~4.9 ms — **dentro de F_m**, no R_m oculto |
| LHS ppf (contraste) | ~200 ms **fuera** de F_m |

**Conclusión:** el coeficiente `1.51` era un bug real pero no explica el gap del líder
(en w=256 no corría). Prod no tiene fuga R_m tipo LHS en eigh; el líder sigue siendo
varianza/k/frac, no overhead LAPACK invisible.

**R_m riguroso (mismo protocolo que LHS, `scripts/diag_eigh_rm.py` @ k=9826):**

| stage | wall ms | F_m | ctx.residual | wall / (F_m/λ) |
|-------|--------:|----:|-------------:|---------------:|
| gaussian sample | 6.7 | 21M | **0** | ~3× |
| **eigh only** | **4.9** | **151M** | **0** | **~3×** |
| _whiten_fold | 9.8 | 2150M | **0** | ~5× |
| full predict | 145 | 42.1G | **0** | ~0× (matmul-bound) |
| lhs_fast sample (contraste) | 133 | 113M | **0** | **~117×** |

- flopscope `ctx.residual_wall_time_s = 0` para eigh y prod — **no hay R_m oculto** que
  `_sample_count` ignore (a diferencia de LHS, donde wall/F_m ratio ~117× en sample).
- eigh tiene ~5 ms wall pero **151M FLOPs ya en F_m** (`_eigh_flops` = 9·w³); el grader
  lo descuenta del budget analítico, no como residual.
- **k=9826 no está silenciosamente reducido** por eigh; la pregunta del líder queda cerrada
  en esta dirección.

---

## Next experiments to try (prioritized)

1. **Leader's ~31% lower per-sample variance** — shrinkage α=0.01 gives only ~3.5% locally; GC CV closed; still unexplained.
2. Optional grader A/B: **α=0.01 shrinkage whitening** at frac=0.155 (low risk, small upside).
3. **Tail MLPs** (e.g. michael-byrd 8.06e-7 worst) — per-MLP diagnostics; L0 IS helped mean but spread remains ~13× best/worst.
4. Keep **L0 radial IS** baseline unless a new method beats paired adjusted proxy on ≥20 seeds by ≥5% **and** grader public confirms.

---

## Changelog

| Date | Change |
|------|--------|
| 2026-06-23 | Radial hybrid gate @ 50 seeds: **10% i.i.d. mix 1.091×** vs is_3 (19 win / 25 lose) — CLOSED |
| 2026-06-23 | Radial strata gate @ **50 seeds**: is_5 **1.079×** vs is_3 (14 win / 27 lose) — CLOSED |
| 2026-06-23 | **Grader public: post_l0 3.473e-7** — regression vs plain prod; reverted to plain then superseded by radial IS |
| 2026-06-23 | Layer particles gate (`gate_layer_particles.py`): smc_l0_tilt 0.873× MSE; pivot SMC 0% resample — CLOSED; gain = L0 IS only |
| 2026-06-23 | post_l0 low-k diag (`diag_post_l0_low_k.py`): no win even at k≪prod — post-strat CLOSED |
| 2026-06-23 | whest local seed=42: radial fnp 1.47× worse adj (10 MLPs) — did **not** predict public; 50-MLP grader reversed |
| 2026-06-23 | Cumulant switch gate (`gate_cumulant_switch.py`): cov_head→MC CLOSED (39×); mc_head→cov best 1.41× @ L30 |
| 2026-06-23 | Norm strat gate (`gate_strat_norm.py`): BN/L12 CLOSED; radial_l0 0.873× MSE local @ fixed k — **grader confirmed** |
| 2026-06-23 | Diagonal whiten gate CLOSED: +88 k but 1.8× MSE @ fixed k |
| 2026-06-23 | Sobol revisit post-Cholesky: Owen adj **1.27×** @ k_owen=8880; fixed-k MSE **1.19×** — CLOSED reconfirmado |
| 2026-06-23 | **Grader public: prod single-file 3.133e-7** (sub 311962) — Cholesky merged into `estimator.py` |
| 2026-06-23 | **Grader public: Cholesky whiten 3.136e-7** (sub 311961) — folder A/B |
| 2026-06-23 | Cholesky whiten gate: paired adj 0.981× (FAIL &lt;0.97); mini 2.43e-7 — public A/B confirmed win |
| 2026-06-23 | **Grader public: sym-einsum cov 3.206e-7** — new official best (−4.5% vs 3.357e-7); k≈9902 |
| 2026-06-23 | Symmetric einsum cov (`_batch_gram`): k 9826→9902 (+76), cov FLOPs ~50%, adj ~0.8% est — PROMOTED prod |
| 2026-06-23 | Owen scipy packaged gate (`gate_sobol_owen_package.py`): validate OK; adj **1.23×** vs prod @ k_owen=8772 (R_m+k trim) — CLOSED; keep gaussian |
| 2026-06-23 | Full Sobol ablation (`diag_sobol_ablation.py`): ties prod @ fixed k (0.999× ladder) but adj **1.20×** @ k=9826 — CLOSED; keep gaussian |
| 2026-06-22 | L0 prior gate: cov/mean-prop L0 + MC 650–700× worse than prod; Hermite/K=3 not needed to close |
| 2026-06-22 | Antithetic vs LHS (excluyente): anti +12–18%, LHS 1.47× adj peor @ k_g — mantener anti, no LHS |
| 2026-06-22 | LHS FINAL w/ corrections: lhs_fast adj 1.19×, lhs_ceil (numpy) adj 1.04× @ k_g — gate FAIL, keep gaussian |
| 2026-06-21 | LHS R_m trim: ppf dominates; numpy ceiling still 15× gaussian; prod audit: R_m≈0, 87% matmul — leader gap not R_m |
| 2026-06-21 | LHS-prod budget bench: k_lhs=4438 vs k_g=9826; adj_proxy 1.36× worse @ same k, 1.82× @ budget k; order LHS→anti→whiten confirmed — CLOSED |
| 2026-06-21 | LHS vs prod (`diag_lhs_vs_prod.py`): lhs_only 1.42× worse; lhs_prod 1.07× @ k=4096, 0.91× on 5 seeds @ k=9826 — LHS-only CLOSED |
| 2026-06-21 | Filtered PCA (CKM22) gate: M_h eigen-sampling 3–5× worse than prod; aff≈0.10 vs W0/Jacobian — CLOSED |
| 2026-06-21 | Steps A&B (`diag_variance_ab.py`): shrinkage α=0.01 → 0.965× MSE (marginal); GC CV ρ²=0.59 but β→1, zero win — CLOSED |
| 2026-06-21 | Fine frac sweep: local best frac=0.150 (−1.4% adj vs 0.155); pipeline audit: fold=whiten paths, no V bug |
| 2026-06-21 | Active-subspace oracle gate (10 seeds): oracle input U is 3.6× worse than prod; pilot/oracle aff=0.964 but no variance win; direction CLOSED |
| 2026-06-21 | Active-subspace stability test (20 seeds): per-seed low-rank exists, but input subspaces are near-random across seeds; deprioritized |
| 2026-06-21 | Grader A/B: frac=0.5 scored 3.611e-7 (worse than 3.357e-7); reverted to frac=0.155 |
| 2026-06-21 | frac 0.155→0.5: score strictly ↓ in frac (fixed-cost amortization); model predicts ~3.24e-7 (−3.5%), util~0.5 (safe); ready for A/B |
| 2026-06-21 | R_m trim: draw `standard_normal(dtype=float32)` (no f64→f32 cast); RNG 7.70→5.15 ms (−33%) locally; ready for grader A/B |
| 2026-06-21 | Variance ladder: whiten 2.06×, +anti 2.26×, orthogonal 0× extra; score floor V·c/B reached; only R_m (~4.5%) left |
| 2026-06-21 | Layer-skip/MLMC study: skipping 1 layer collapses corr 0.72→0.13, Var(f−g)/Var(f)≥1.35; coarsening dead |
| 2026-06-21 | Finite-width ceiling study: 2-mom closure 4.5× worse, 4-mom ceiling 10× better but unreachable (moment noise); analytical direction closed |
| 2026-06-21 | Executed adaptive plan (pilot IS, radial stratified, internal CV): all failed gates; no grader promotion |
| 2026-06-21 | Fold whiten + half-cov graded **3.357e-7** (sub 311690) — new best (−3.9% vs 3.494e-7) |
| 2026-06-21 | Fold whitening into W0 + half-cov from antithetic: k 9409→9826 (+4.4%), zero-bias |
| 2026-06-21 | Zeros L0-30 (fnp.zeros+concat), frac=0.155 → graded **3.494e-7** — new best (−0.74%) |
| 2026-06-21 | Return zeros L0-30, frac=0.155 (safe); zeros vs means = 0% MSE diff confirmed locally |
| 2026-06-21 | Δ=MC−CovProp diagnostic: corr(Δ)≈0 across seeds; CV ρ²≈0; hybrid ruled out |
| 2026-06-21 | frac=0.155 graded **3.520e-7** — new best (−3.3% vs 0.150) |
| 2026-06-21 | frac=0.100 A/B graded **3.837e-7** — worse than 0.150; reverted |
| 2026-06-21 | Anti+white @ 0.150 graded **3.642e-7** — new best (−12% vs plain 0.150) |
| 2026-06-21 | Antithetic+[u;-u]+whitening enabled; local then grader confirmed |
| 2026-06-21 | frac 0.092→0.150 (~15% util) after leader util analysis + local sweep |
| 2026-06-21 | Final-layer K=3 cumulant extrap implemented; local sweep → β=0 best, disabled |
| 2026-06-21 | Whitening frac=0.092 graded **4.803e-7** — new official best on public split |
| 2026-06-21 | Layer-adapt cov shrinkage + RB rejected locally (~7.5× worse); prod → white 0.092 |
| 2026-06-21 | Shrinkage frac=0.092 α=0.05 graded **5.008e-7** — best shrinkage, still below whitening |
| 2026-06-21 | Shrinkage retuned: frac=0.092, α=0.05; grid + subprocess multiplier check |
| 2026-06-21 | Created log; whitening-only official best **4.94e-7** |
| 2026-06-21 | Shrinkage α=0.05 @ frac=0.085 graded **5.43e-7** (under-utilized) |
