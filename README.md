# Explainable Medical AI

**Status:** Basic CPU synthetic tabular pilot implemented and executed; medical images, full attribution comparison and clinical validation are pending.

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

Local source tests, wheel build and installed CLI reproduction passed on Python 3.12; Ruff and hosted CI are configured but were not executed locally. Synthetic pilot only, not patient care or a claim of research novelty. The [backlog](BACKLOG.md) tracks incomplete scope.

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
