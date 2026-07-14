# Spectral attractor — eigenvector alignment vs eigenvalue collapse

Gaussian input, k=4096, 20 seeds, width=256, depth=32.

## Experiment 1 — Eigenvector flow (layer l → l+1)

- Mean PC1 overlap @ L30→L31: **0.439**
- Mean top-3 subspace overlap @ L30→L31: **0.339**
- Mean top-10 overlap @ L30→L31: **0.180**
- Peak PC1 overlap (any step): **0.439**

## Experiment 2 — Mean alignment (same-layer PCs)

- r=1: L08 share **0.953**, L31 share **0.995**
- r=3: L08 share **0.964**, L31 share **0.998**
- r=5: L08 share **0.976**, L31 share **0.999**
- r=10: L08 share **0.987**, L31 share **1.000**

## Experiment 3 — Covariance dynamics

- Mean Frobenius step @ L0→L1: **0.972**
- Mean Frobenius step @ L30→L31: **1.334**
- Early/Late frob ratio (L0→L1 / L30→L31): **0.73x**

## Hypotheses

### H1 — eigenspace alignment

PC1 overlap L0→L1 **0.363**, L30→L31 **0.439**; top-3 **0.303** → **0.339**. Random orthonormal baseline in 256-d: PC1≈0.35, top-3≈0.30, top-10≈0.17. Direct L0↔L31 overlap ≈ random — no global attractor eigenspace.

### H2 — mean lags rank

Entropy rank @ L8: **44.7** vs @ L31: **5.8**. Mean share r=1 @ L8: **0.953** vs @ L31: **0.995**. Mean concentrates on same-layer PCs by L2–L3 — **does not lag** rank collapse.

### H3 — cov convergence

Spectral step early **0.288** → late **0.121** (eigenvalue profile stabilizes). Frobenius step stays high: **0.972** → **1.334** — covariance does not converge to a fixed matrix.

### final

**Primarily eigenvalue collapse, not eigenspace stabilization.** Consecutive PC overlaps match the random-subspace baseline; L0↔L31 overlap is indistinguishable from random. Each layer's dominant directions rotate almost independently while eigenvalues concentrate. The mean μ tracks the instantaneous top PCs at each layer (95% on PC1 by L8), but those directions do not persist.

## Final answer

**Primarily eigenvalue collapse, not eigenspace stabilization.** Consecutive PC overlaps match the random-subspace baseline; L0↔L31 overlap is indistinguishable from random. Each layer's dominant directions rotate almost independently while eigenvalues concentrate. The mean μ tracks the instantaneous top PCs at each layer (95% on PC1 by L8), but those directions do not persist.
