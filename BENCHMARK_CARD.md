# Explainable Medical AI — Benchmark Card (v0.2.x Research Pilot)

> **Intended use & clinical boundary:** Research software for measuring faithfulness, negative controls, stability, and counterfactual feasibility of ML explanations. **Not clinical decision support, not diagnostic software, and never causal treatment advice.**

## 1. Benchmark Suite Overview
| Experiment | CLI command | Data | Models & controls | Primary metrics (reported separately; no composite trust score) |
|---|---|---|---|---|
| **X01–X02 (Tabular attribution)** | `xai run synthetic --profile pilot --output runs/xai-pilot` | Synthetic 6-feature tabular (`signal_a`, `signal_b`, `proxy_a`, `distractor`, `shortcut`, `immutable`), clean + shifted environments | `logistic`, `tree`, `boosted`, `informative_oracle`, `shortcut_oracle`, `random_label_logistic` | AUROC, Brier, top-feature deletion drop, Shapley completeness error, distractor/shortcut attribution, grouped perturbation drop, permutation Brier delta |
| **X03–X04 (Image attribution)** | `xai run image --profile pilot --output runs/image-pilot` | Synthetic 28×28 shapes (clean + inverted shortcut) or verified local binary NPZ (e.g. MedMNIST) | Tiny NumPy CNN + `random_parameter_gradcam`, `edge_control`, `random_control` | AUROC, 20% pixel deletion logit drop & insertion logit gain (zero & train-mean baselines), IG completeness error, synthetic signal/shortcut concentration |
| **Phase 3 (Fixed-data repeatability)** | `xai run repeat --output runs/repeat` | Fixed synthetic data or verified local binary NPZ across training seeds (`--seeds`) | Same TinyCNN contract across training seeds | Per-seed descriptive mean, sample SD, min, max, condition-matched contrasts vs. `random_control`; strict input-hash invariance check |
| **X05–X07 (Counterfactuals)** | `xai run counterfactuals --output runs/cf-pilot` | Synthetic 6-feature tabular (clean + shifted) | `logistic`, `tree`, `boosted`, `informative_oracle`, `shortcut_oracle` (infeasibility control) | All-attempt outcome validity, constraint feasibility (immutable, range, observed `proxy_a \| signal_a`), valid+feasible rate, normalized L2, sparsity, evaluation count |
| **Viewer (XAI-017)** | `xai view --runs runs/xai-pilot runs/cf-pilot --output runs/viewer.html` | Completed local run directories | Renders all runs offline with provenance & limitations | Side-by-side aggregate tables + filterable failure/infeasible case inspector |

## 2. Measured Pilot Highlights & Representative Failure Cases
1. **Shortcut collapse (X01–X02, [examples/pilot/README.md](examples/pilot/README.md)):** The deliberately shortcut-dependent logistic baseline achieves AUROC `0.978` in the clean synthetic environment and collapses to `0.120` under the inverted shortcut/proxy shift, illustrating H5 (high in-distribution accuracy does not guarantee robustness under shift).
2. **Image attribution controls (X03–X04, [examples/phase3/README.md](examples/phase3/README.md)):** Across fixed-data training seeds, class-specific Grad-CAM, Integrated Gradients, and block occlusion are compared against `random_control`, `edge_control`, and `random_parameter_gradcam` under two replacement schemes (`zero`, `train_mean`). Localization of synthetic shapes is reported separately from faithfulness.
3. **Counterfactual feasibility vs. distance/validity trade-off (X05–X07, [experiments/phase5_counterfactuals.md](experiments/phase5_counterfactuals.md)):** Under a matched 200-evaluation budget, `nearest_valid` and `unconstrained` achieve `1.00` outcome validity with `0.00` valid-and-feasible (editing non-actionable `shortcut`/`immutable` features or breaking `proxy_a | signal_a`). `constrained` reaches `1.00` on `informative_oracle`, `0.88` (`0.84` shifted) on `logistic` at ~2× normalized L2 distance (`1.075` vs `0.561`), `0.41–0.47` (`0.28–0.31` shifted) on shortcut-reliant `tree`/`boosted`, and `0.00` on the `shortcut_oracle` negative control.

## 3. Environment & Reproducibility
- **Dependencies:** pinned in `pyproject.toml` and `requirements-lock.txt` (`numpy==2.3.5`, `scipy==1.17.0`, `scikit-learn==1.8.0`, dev `ruff==0.11.13`).
- **Provenance:** every run refuses to overwrite existing directories and writes `run.json` with `git_commit`, `config_sha256`, `input_hashes`, `source_sha256`, Python/package versions, duration, `clinical_validation: false`, and explicit `limitations`.
- **Verification:** `ruff check .`, `python -m unittest discover -s tests -v`, and CI smoke runs in `.github/workflows/ci.yml`.

## 4. Literature & Prior-Art Context
See [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) and [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md). This repository does not claim synthetic ground-truth attribution evaluation, SHAP fragility, or Grad-CAM benchmarking as novel; it explicitly contrasts XAI-TRIS, distance-controlled SHAP fragility, and medical explainability metric validation studies.

## 5. Applicable CLAIM-Style Transparency Checklist (Research Software Subset)
- **Study design & scope:** clearly labeled as synthetic / local research software; clinical deployment and human-subject comprehension (XAI-022) are out of scope.
- **Data provenance & splits:** deterministic synthetic generators with disjoint ID checks (`verify_disjoint`); local NPZ loader enforces SHA-256, terms confirmation, and cross-split exact-duplicate checks (`load_binary_npz`); patient-level grouping is explicitly marked `unknown` for MedMNIST NPZ files.
- **Leakage controls:** scalers, imputation/reference means, and counterfactual constraint specs are fit strictly on `train`.
- **Failure analysis:** all-attempt denominators in counterfactuals, explicit negative controls (`random_label_logistic`, `edge_control`, `random_parameter_gradcam`, `shortcut_oracle`), and failure-only triage in `xai view`.
- **Clinical items (prospective validation, patient demographics, clinical workflow impact):** N/A — no patient data or clinical study has been executed.
