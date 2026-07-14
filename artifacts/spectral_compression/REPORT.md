# Spectral compression in deep random ReLU MLPs

Setup: width=256, depth=32, batch k=4096, seeds=20, laws=['gaussian', 'sphere', 'student_t5'].

## Per-law L31 summary (mean ± std)

| law | r_eff | r95 | λ1/tr | λ3/tr | frac_active | frac_dead |
|-----|------:|----:|------:|------:|------------:|----------:|
| gaussian | 2.46±0.43 | 17±4 | 0.63±0.06 | 0.77±0.05 | 0.50±0.03 | 0.30±0.05 |
| sphere | 2.56±0.48 | 18±4 | 0.62±0.07 | 0.76±0.05 | 0.50±0.03 | 0.30±0.05 |
| student_t5 | 2.29±0.39 | 16±4 | 0.66±0.06 | 0.78±0.05 | 0.50±0.03 | 0.30±0.05 |

## Decay fits on mean r_eff(layer)

- **gaussian**: best=power_law, R²=0.9944, params=[181.80853152666302, 0.6684031942736258, -18.650235412115745]
- **sphere**: best=power_law, R²=0.9951, params=[182.36407967493432, 0.65503612572516, -19.347530682033135]
- **student_t5**: best=power_law, R²=0.9932, params=[180.42553913414127, 0.6987166832396721, -17.022348378586784]

## Hypotheses

### H1 — intrinsic compression (universal trajectories)

Max spread in mean r_eff across laws @ any layer: **3.14**. L31 spread: **0.27**. Small spread supports universal trajectories.

### H2 — early-layer compression

Gaussian mean r_eff drop L0→L8: **138.3**; L8→L31: **18.5**. Fraction of total drop before L8: **88.2%**.

### H3 — low-dim attractor

L31 stable rank (gauss): **2.46**; entropy rank: **5.82**; seed std @ L31: **0.43**. Laws agree within ~0.3 stable rank.

### H4 — ReLU sparsity drives compression

Corr(mean r_eff, mean frac_active) across layers: **0.016**. Strong negative correlation would support sparsity mechanism.

## Research answers (provisional)

See hypothesis section; numeric details in summary.json and plots.
