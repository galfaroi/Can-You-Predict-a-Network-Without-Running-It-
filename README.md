# Can You Predict a Network Without Running It?

**ARC White-Box Estimation Challenge 2026** — Global South AI Safety Hackathon entry.

Given white-box access to random 256×32 ReLU MLPs and a fixed FLOP budget (~272B), estimate expected final-layer activations under Gaussian inputs. Our approach: **whitened antithetic Monte Carlo** with folded whitening and half-covariance.

| Metric | Value |
|--------|------:|
| **Best adjusted score (public split)** | **3.357×10⁻⁷** |
| vs MC baseline | 1.9× better |
| vs leaderboard top | ~1.3× gap |
| Submission id | 311690 |

## Repository layout

```
estimator.py          # Production estimator (submit this to AIcrowd)
EXPERIMENTS.md        # Full experiment log and grader results
report/
  submission.md       # Hackathon write-up (source)
  submission.docx       # Hackathon write-up (Word)
scripts/              # Diagnostic benchmarks (see scripts/README.md)
examples/             # Bundled baselines from the official starter kit
docs/                 # Challenge documentation (upstream starter kit)
```

## Quick start

Based on the [official starter kit](https://github.com/AIcrowd/whest-starterkit).

```bash
git clone https://github.com/galfaroi/Can-You-Predict-a-Network-Without-Running-It-.git
cd Can-You-Predict-a-Network-Without-Running-It-
uv sync
uv run python estimator.py
```

Validate and submit:

```bash
uv run whest validate --estimator estimator.py
uv run whest submit --estimator estimator.py
```

## Method (summary)

1. **Antithetic sampling** — `[u; −u]` pairs, exact zero batch mean.
2. **Input whitening (layer 0)** — match batch to N(0, I) via empirical covariance.
3. **Fold whitening into W₀** — absorb transform into first weight matrix (saves FLOPs).
4. **Half-covariance** — compute Σ from antithetic half only.
5. **Final layer only** — return zeros for layers 0–30; grader scores layer 31.

See `report/submission.md` for the full write-up and `EXPERIMENTS.md` for all benchmarks.

## Diagnostics

Thirteen scripts under `scripts/` test analytical closures, variance reduction, active subspaces, compression, and layer skipping. Run any script directly:

```bash
uv run python scripts/diag_variance_reduction.py
```

## Links

- [Challenge on AIcrowd](https://www.aicrowd.com/challenges/arc-white-box-estimation-challenge-2026)
- [Official starter kit](https://github.com/AIcrowd/whest-starterkit)
- [Competing with sampling (ARC)](https://www.alignment.org/blog/competing-with-sampling/)
- [K=3 cumulant propagation code](https://github.com/alignment-research-center/mlp_cumulant_propagation) (benchmarked externally; not vendored here)

## Author

German Alfaro — independent researcher.

Hackathon report: [`report/submission.md`](report/submission.md)

## License

Same as the upstream [whest-starterkit](https://github.com/AIcrowd/whest-starterkit) unless noted otherwise.
