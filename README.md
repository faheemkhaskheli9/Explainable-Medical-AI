# Explainable Medical AI

**Status:** Version 0.8.0: synthetic tabular, image, conditional Shapley, local attribution fragility, paired frozen-model reliability-explanation audit, Adebayo parameter/label randomization sanity checks, TCAV concept & shortcut-concept sensitivity audit, constrained counterfactual, multi-seed repeatability with cross-seed pixel-map rank agreement, prior-art contrast (`XAI-002`), and offline viewer implemented; real medical-image and broader research validation remain pending.

## Quickstart: implemented synthetic pilot (v0.1.0)

Synthetic generator with informative, correlated, distractor and shortcut features; train-only logistic, shallow tree and boosted classifiers, known-function oracles and random-label control. Exact fixed-reference Shapley enumeration (not conditional SHAP), occlusion, global permutation importance, grouped perturbation and random-ranking control.

```bash
python -m venv .venv
# Activate the virtual environment for your operating system.
python -m pip install -c requirements-lock.txt -e .
python -m unittest discover -s tests -v
xai run synthetic --profile pilot --config configs/x01_x02_pilot.json --output runs/xai-pilot
```

The output directory must be new; choose another path for repeat runs. It contains a run manifest, case-level CSV and metric summary. See [measured synthetic example](examples/pilot/README.md), [metrics](examples/pilot/metrics.csv) and [provenance](examples/pilot/run.json). Two independent synthetic environments, six predictors including negative controls, 36 aggregate and 1,728 explanation-case rows. One deliberately shortcut-dependent logistic baseline has AUROC 0.978 in the clean synthetic environment and 0.120 under the changed shortcut/proxy environment. Not a medical result.

Local source tests, wheel build and installed CLI reproduction passed on Python 3.12; Ruff was unavailable locally; the v0.1.0 hosted CI completed successfully. Synthetic pilot only, not patient care or a claim of research novelty. The [backlog](BACKLOG.md) tracks incomplete scope.

## Phase 2: image explanations

```bash
python -m pip install -c requirements-lock.txt -e .
xai run image --profile pilot --output runs/image-pilot
```
A trainable tiny NumPy CNN uses a 3×3 convolution, ReLU, global average pooling and logistic output. The model contract and synthetic data generator are identical to the reliability repository. Evaluations compare class-specific Grad-CAM, Integrated Gradients and block occlusion against edge, random ranking and random-parameter Grad-CAM controls, two declared replacements (zero and train-only mean), and a fixed 20% pixel deletion/insertion budget. Target class is frozen before perturbation; IG completeness is measured on logits. Localization of synthetic signal/shortcut regions is reported separately from faithfulness. [Measured example](examples/phase2/metrics.csv) includes 24 aggregate and 288 case/attribution rows across clean and inverted-shortcut synthetic conditions. Exact finite-difference gradient and known-function tests are included. This is one small CNN, one seed and synthetic shapes, not a clinical study or comparison of modern foundation models.

### Optional verified local dataset

The [official MedMNIST repository](https://github.com/MedMNIST/MedMNIST) documents the train/val/test arrays, dataset terms and [official Zenodo distribution](https://doi.org/10.5281/zenodo.10519652). Select a binary 28×28 grayscale subset, e.g. PneumoniaMNIST, verify the original source/terms and correct release, and compute the downloaded file's SHA256. Do not infer patient grouping from split names. No file is downloaded automatically.
```bash
xai run image --profile pilot --dataset data/pneumoniamnist.npz --sha256 YOUR_VERIFIED_SHA256 --confirm-data-terms --output runs/local-image
```
The loader verifies file hash, six required arrays, uint8 grayscale shape, binary labels and exact cross-split duplicates. Patient-level grouping is unknown unless independently audited. Case tables, model parameters and images are not committed. This path was exercised using a synthetic NPZ fixture, not real medical images.


## Mission
Develop a reproducible framework to measure whether explanations of medical machine-learning predictions are faithful to a model, stable under plausible perturbations, appropriately uncertain, and useful for understanding errors. The central output is evidence about explanation quality, not attractive heatmaps or an automated diagnostic system.

## Research objectives
1. Compare interpretable-by-design models with post-hoc feature attributions and counterfactual explainers for the same prediction task.
2. Establish whether explanations change appropriately when model parameters or labels are randomized, and remain reasonably stable under label-preserving changes.
3. Measure failure cases: shortcut learning, correlated features, distribution shift, low confidence, out-of-distribution examples and implausible counterfactuals.
4. Investigate whether counterfactuals constrained by observed feature dependencies are more plausible than unconstrained changes, without treating them as causal effects.
5. Build an interactive research viewer that presents predictions, uncertainty, explanations, limitations and comparisons explicitly.
6. Publish configurations, code, aggregate results, negative findings and an evaluation report that independent researchers can reproduce.

## Scope and boundaries
V0: supervised binary classification with synthetic tabular data and a small biomedical image dataset. V1: tabular risk modeling with an authorized clinical dataset; image explanation experiments with patient-level splitting. V2: dynamic risk trajectories and constrained counterfactual analysis, subject to adequate longitudinal labels and approvals. V3: external validation and structured human evaluation with appropriate approvals. A demonstration is not clinical decision support, and no explanation should be presented as treatment advice or a causal effect. Do not use employer/client records or publish identifiable health data.

## Research hypotheses (to test, not claims)
- H1: model-aware explanation methods pass parameter-randomization sanity checks more consistently than image-only edge maps.
- H2: correlation-aware perturbations expose differences in ranking and stability from independent feature perturbations.
- H3: constrained counterfactual search improves feasibility on a known synthetic structural model while exposing a trade-off in distance and validity.
- H4: uncertainty-aware displays reduce overinterpretation in a controlled comprehension study; defer this hypothesis until a legitimate human-subject protocol is available.
- H5: impressive predictive accuracy does not guarantee explanation robustness under shift.

## Initial data and experiments
| Dataset | Purpose | Access and limits |
|---|---|---|
| Locally generated synthetic tabular data | Known causal/data-generating graph, distractor features, label mechanism, ground-truth dependencies | No patient data; document generator and seeds; not a medical cohort |
| MedMNIST (e.g. BreastMNIST or PneumoniaMNIST) | Small image classification and explainer smoke test | Review original terms and dataset-specific split metadata; not a clinical accuracy study |
| MIMIC-IV-ED, optional | Research on tabular prediction from time-indexed observations | Credentialing, training and data-use agreement required; define target, prediction time, available features, follow-up and exclusions before extraction |
| Authorized image dataset with lesion annotations, later | Localization sanity checks | Choose only after terms, patient grouping, label meaning and annotation coverage are verified |

Do not interpret synthetic examples as evidence of clinical utility. The initial task is chosen for feasibility, not scientific novelty. Restrict the first study to one tabular and one image target.

## Methods
- Prediction: logistic regression with standardized features; shallow decision tree; gradient-boosted trees; small CNN or pretrained lightweight convolutional model. Report predictive performance before evaluating explanations.
- Tabular attribution: model coefficients where meaningful, permutation importance, exact or sampled SHAP with documented background data; distinguish global and local attributions.
- Image attribution: occlusion, Integrated Gradients, Grad-CAM and a non-model-aware edge-map control; verify implementation against artificial fixtures.
- Counterfactuals: nearest valid reference, unconstrained minimal-change optimizer, constrained search (immutable attributes, allowed ranges, dependencies); later compare manifold or evolutionary search under matched evaluation budgets.
- Explanation stress tests: model/label randomization, irrelevant-feature insertion, plausible noise, correlated-feature grouping, seed variation, background selection, shift and false predictions.
- User interface: side-by-side local explanations, uncertainty, counterfactual constraints and provenance; aggregate metrics and slice-level failure gallery. No clinical recommendations.

## Architecture (planned)
```
config + versioned manifest -> data adapter -> split validation
  -> predictor + calibrator -> frozen model artifact
  -> explainer adapters / counterfactual search
  -> metrics + stress tests -> analysis tables + viewer + report
```
Python package modules: `data`, `models`, `explainers`, `counterfactuals`, `evaluation`, `reporting`, `viewer`. All methods implement typed interfaces; registry/config determines method and budget. Store run artifacts outside git by default. Use scikit-learn, PyTorch, Captum/SHAP as candidates, pandas/NumPy, pytest and optional Streamlit. Pin compatible versions after a clean installation.

## Success criteria for first release
- A CPU-friendly synthetic end-to-end run and small image smoke run execute without private data.
- Every comparison has fixed split, same held-out sample set, recorded method budget, seed and configuration.
- At least one transparent baseline and two post-hoc methods per applicable modality, plus appropriate negative controls.
- Faithfulness, stability and counterfactual validity reported separately with uncertainty and limitations; no single composite “trust score”.
- Unit tests for leakage checks, metrics and explanation controls; deterministic fixtures and rerunnable report.
- Explicit case analysis of failures, not only selected successful explanations.

See [research protocol](RESEARCH_PROTOCOL.md) and [implementation backlog](BACKLOG.md) for specifications. Sources are listed in the protocol. This is research software only, not for patient care.

### Fixed-data repeatability study

Run `xai run repeat --output runs/repeat` for three training seeds and fixed synthetic data, or pass `--dataset ... --sha256 ... --confirm-data-terms` to repeat on a verified local binary NPZ dataset. See [phase 3 plan](experiments/phase3.md) and [measured results](examples/phase3/README.md). Seed SD is descriptive, not a patient-level confidence interval.

### Public dataset acquisition

See [Phase 4 dataset workflow](experiments/phase4.md) for official sources, checksums, commands and limitations.

### Constrained counterfactual benchmark (X05–X07)

Run `xai run counterfactuals --output runs/cf-pilot` to compare `nearest_valid`, `unconstrained`, and `constrained` counterfactual search under a matched evaluation budget with an independent constraint validator (immutable features, training ranges, and observed `proxy_a | signal_a` dependency). See [Phase 5 plan and measured results](experiments/phase5_counterfactuals.md). Observed dependencies are statistical constraints, not causal treatment effects.

### Research viewer and benchmark card (XAI-017–018)

Generate an offline, self-contained HTML viewer from completed runs:
```bash
xai view --runs runs/xai-pilot runs/cf-pilot --output runs/viewer.html
```
See [BENCHMARK_CARD.md](BENCHMARK_CARD.md) for the dataset/method summary, representative failure cases, reproducibility contract, and limitations.

### Conditional on-manifold Shapley (H2) and multi-seed tabular/counterfactual repeats

`xai run synthetic` now includes train-fitted Gaussian `conditional_shapley` alongside `fixed_reference_shapley` and ranking-agreement metrics. Run fixed-data multi-seed repeatability on tabular attributions or counterfactuals via:
```bash
xai run repeat --target synthetic --seeds 41 42 43 --output runs/rep-syn
xai run repeat --target counterfactuals --seeds 41 42 43 --output runs/rep-cf
```
See [Phase 7 plan and measured results](experiments/phase7_conditional_repeat.md).

## License

[MIT](LICENSE)
