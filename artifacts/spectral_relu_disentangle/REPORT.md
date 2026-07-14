# Disentangling spectral compression — pre vs post ReLU

Gaussian input, k=4096, 20 seeds, width=256, depth=32.

## Baseline (ReLU) — entropy rank

- pre-ReLU z @ L0: **151.9**, @ L31: **6.0**
- post-ReLU h @ L0: **193.9**, @ L31: **5.8**
- Total drop pre (L0→L31): **146**
- Total drop post (L0→L31): **188**
- Sum of per-step Δrank(ReLU) entropy: **-86.1**
- Sum of per-step Δrank(matmul) entropy: **232.2**
- Sum full-step Δrank(h_l→h_{l+1}): **188.1**

## Ablations @ L31 post entropy rank

| mode | post entropy rank | post stable rank |
|------|------------------:|-----------------:|
| relu | 5.8 | 2.4 |
| linear | 11.4 | 7.6 |
| abs | 8.5 | 2.8 |
| leaky | 5.9 | 2.5 |

## Questions

### Q1 — rank collapse pre vs post

Per-step **matmul** (h_l→z_l) drops entropy rank by ΣΔ=232; **ReLU** (z_l→h_{l+1}) net ΣΔ=-86 (negative = rank *increases* at ReLU). L0 ReLU expands rank: pre **152** → post **194**. Full-step drop h_l→h_{l+1}: **188**, dominated by matmul early (L0–7 matmul **189** vs ReLU **-87**). Late layers: both small; ReLU contributes ~27% of full-step drop.

### Q2 — λ1/tr at ReLU

L0 ReLU *decreases* λ1/tr (Δ=-0.003). Positive λ1/tr jumps accumulate at ReLU mainly L1–L15; sum of positive Δλ1: **0.500**. At L31, pre λ1/tr **0.624** already high; ReLU adds **0.013**.

### Q3 — mean at ReLU

L0 ReLU *reduces* mean-share r=1 (0.109→0.061). Largest ReLU jumps at L1–L3 (+0.24, +0.35). Mean concentration is driven by **early ReLU steps after L0**, not the first gating.

### Q4 — gradual vs gated

Compression is **gradual** across alternating W and ReLU. Matmul compresses z relative to incoming h each step; ReLU sometimes expands rank (early) then aids compression (late). Neither isolated operation matches the ReLU-network trajectory.

## Final verdict

**(C) Emergent W–ReLU dynamical system.** Matmul is the primary per-step rank reducer (ΣΔmatmul=232); ReLU alone often *increases* rank early (L0: 152→194). Full compression requires composition: linear-only L31 entropy rank **11.4** vs ReLU **5.8**. Hard zero truncation is not essential (abs **8.5**, leaky **5.9** ≈ ReLU); nonlinear gating is.
