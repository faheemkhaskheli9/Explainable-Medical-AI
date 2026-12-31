# Phase 5 — Constrained counterfactual feasibility & search benchmark (X05–X07)

Backlog: XAI-013, XAI-014, XAI-015, XAI-016, IN PROGRESS.

## Plan
1. **Specification & independent validator (`counterfactuals.py`):** fit `CounterfactualSpec` strictly on training data—immutable features (`shortcut`, `immutable`), training min/max ranges, feature SDs, and observed linear dependency (`proxy_a` given `signal_a` with 95th-percentile training residual tolerance). Judge every candidate with `validate_counterfactual` independently of the optimizer.
2. **Matched-budget comparators:** compare `nearest_valid` (closest training reference with flipped prediction), `unconstrained` (derivative-free minimal-change search ignoring constraints), and `constrained` (constraint-aware search preserving immutable features, training ranges, and observed `proxy_a | signal_a` dependency) under the same model-evaluation budget (`budget=200`).
3. **All-attempt denominator & negative controls (`cf_experiment.py`):** evaluate across `logistic`, `tree`, `boosted`, `informative_oracle`, and `shortcut_oracle` (infeasibility negative control) on both `clean` and `shifted` (`proxy_corr=0.2`, `shortcut_sign=-1.0`) environments.

## Reproduce
```bash
xai run counterfactuals --output runs/cf-pilot
```

## Measured synthetic pilot results (seed=42, 32 cases/environment, budget=200)
| Environment | Model | Method | Outcome valid | Valid & feasible | Mean norm L2 (valid) |
|---|---|---|---|---|---|
| clean | `logistic` | `unconstrained` | 1.00 | 0.00 | 0.561 |
| clean | `logistic` | `constrained` | 0.88 | 0.88 | 1.075 |
| clean | `tree` | `constrained` | 0.47 | 0.47 | 0.554 |
| clean | `boosted` | `constrained` | 0.41 | 0.41 | 0.611 |
| clean | `informative_oracle` | `constrained` | 1.00 | 1.00 | 0.424 |
| clean | `shortcut_oracle` | `constrained` | 0.00 | 0.00 | — |
| shifted | `logistic` | `constrained` | 0.84 | 0.84 | 0.860 |
| shifted | `tree` | `constrained` | 0.31 | 0.31 | 0.375 |
| shifted | `boosted` | `constrained` | 0.28 | 0.28 | 0.219 |
| shifted | `informative_oracle` | `constrained` | 1.00 | 1.00 | 0.317 |

`nearest_valid` and `unconstrained` reached 1.00 outcome validity on all models but 0.00 valid-and-feasible because they edit the non-actionable `shortcut` / `immutable` features or violate the training `proxy_a | signal_a` dependency.

## Verification and adversarial review
- Unit tests: 18 passed (including immutability, range, dependency, and non-finite validator checks; `shortcut_oracle` infeasibility negative control; and CLI smoke run).
- **Interpretation (H3):** constrained search improves feasibility on the synthetic structural model while exposing both a **distance trade-off** (`logistic`: 1.075 vs 0.561 normalized L2) and a **validity trade-off** on shortcut-reliant models (`tree`: 0.47, `boosted`: 0.41; dropping further under shift to 0.31 and 0.28).
- **Limitations:** observed linear proxy dependency is a statistical constraint, not a causal intervention or treatment recommendation. Single training seed and synthetic tabular data only; manifold/evolutionary comparators and authorized clinical data remain future work.
