# Phase 7 — Conditional on-manifold Shapley (H2) and multi-seed tabular/counterfactual repeats

Backlog: XAI-007/008/009 (H2 correlation-aware attribution + multi-seed tabular) and XAI-016 (multi-seed counterfactuals), IN PROGRESS.

## Plan
1. **Conditional on-manifold Shapley (`explainers.py`):** add train-fitted Gaussian `conditional_shapley` (sampling absent features $X_{\bar S} \mid X_S = x_S$ from the training Gaussian conditional distribution) alongside `fixed_reference_shapley`, plus `ranking_agreement` (top-1 agreement and per-case Spearman rank correlation).
2. **Multi-seed tabular & counterfactual repeatability (`cli.py`, `experiment.py`, `cf_experiment.py`):** separate `data_seed` (fixed cohorts, verified by exact `input_hashes`) from `seed` (model training & counterfactual search seed), and expose `xai run repeat --target {image,synthetic,counterfactuals}`.

## Reproduce
```bash
xai run repeat --target synthetic --seeds 41 42 43 --output runs/rep-syn
xai run repeat --target counterfactuals --seeds 41 42 43 --output runs/rep-cf
```

## Measured synthetic pilot results (3 seeds: 41, 42, 43; fixed `data_seed=42`, clean environment)
### H2: `conditional_shapley` vs. `fixed_reference_shapley`
| Model | `fixed_reference` proxy \|attr\| | `conditional` proxy \|attr\| | Top-1 agreement | Mean Spearman rank corr |
|---|---|---|---|---|
| `informative_oracle` | 0.0000 | **0.0789** | 0.708 | 0.641 |
| `logistic` | 0.0177 | **0.0637** | 0.896 | 0.796 |
| `boosted` | 0.0337 | **0.0736** | 0.771 | 0.741 |

### Multi-seed constrained counterfactuals (budget=200, 32 cases/seed)
| Model | Valid & feasible rate (mean ± SD) | Mean normalized L2 (mean ± SD) |
|---|---|---|
| `informative_oracle` | 1.000 ± 0.000 | 0.432 ± 0.008 |
| `logistic` | 0.885 ± 0.018 | 1.087 ± 0.034 |
| `tree` | 0.615 ± 0.130 | 0.640 ± 0.087 |
| `boosted` | 0.396 ± 0.018 | 0.608 ± 0.015 |
| `shortcut_oracle` | 0.000 ± 0.000 | — |

## Verification and adversarial review
- Unit tests: 22 passed (`test_conditional_repeat.py` verifies that `conditional_shapley` assigns credit to `proxy_a` on `informative_oracle` where `fixed_reference_shapley` gives exact 0, and verifies `xai run repeat --target synthetic` and `--target counterfactuals`).
- **Interpretation (H2):** correlation-aware conditional perturbations expose large proxy-credit and ranking differences from independent fixed-reference perturbations—even on an oracle that ignores `proxy_a`. Multi-seed counterfactual repeats also reveal high split-sensitivity in `tree` (`SD=0.130`) that a single seed obscured.
- **Limitations:** Gaussian conditional approximation does not capture non-Gaussian/binary feature conditionals exactly, is not a causal attribution, and uses synthetic tabular data only.
