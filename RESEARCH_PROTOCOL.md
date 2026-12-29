# Preregistered research protocol (draft)

## Design
The first confirmatory comparison will use a binary target in a synthetic tabular environment and a small image-classification task. Choose the real dataset and precise target before inspecting held-out performance. Document all changes to the protocol. Synthetic truth concerns the known generator and is not evidence of real causation.

### Data and splits
- Synthesize at least two independently sampled environments with causal/informative features, correlated proxies, immutable attributes, irrelevant features, and a spurious feature whose association changes. Version the structural equations and known valid interventions. Include a noiseless unit-test fixture and stochastic research run.
- For MedMNIST select one task and lock published splits when adequate. Document whether patient identifiers are available; do not claim independently split patients without evidence. Do not mix resolutions or sources silently. For credentialed longitudinal data establish patient grouping, cohort, index time, feature cutoff, outcome horizon, missingness, censoring and permissions before extraction.
- Train/validation/test split once by group. Fit scaler, imputer, feature encoders, attribution background and model calibration inside train/validation only. Never select explanation methods using final test results. Track seed, dataset hash and split hash.
- Produce datasheets: provenance, license/DUA, units, labels, sampling, prevalence, missingness, known biases, access restrictions and exclusions. Never commit protected data or unauthorized examples.

## Experiment matrix
| ID | Comparison | Primary endpoint | Controls / additional endpoints |
|---|---|---|---|
| X01 | Logistic vs tree vs boosted model on synthetic data | AUROC plus Brier | Accuracy, calibration, AUPRC, prevalence and known feature dependencies |
| X02 | Coefficient / permutation / SHAP | Faithfulness under predefined grouped perturbations | Synthetic truth, random ranking, agreement and runtime |
| X03 | CNN + occlusion vs IG vs Grad-CAM | Deletion/insertion curve under fixed masking or inpainting | Edge-map/random heatmap, sensitivity to perturbation representation |
| X04 | Explanation randomization | Rank/structural similarity to unrandomized attributions | Progressive parameter randomization, random-label trained model; repeats and prediction change |
| X05 | Stability under plausible changes | Top-k overlap / rank correlation or attribution distance | Stratify similar predictions; report prediction shift; compare with repeated runs |
| X06 | Unconstrained vs constrained counterfactual | Validity and feasibility rate | Distance, sparsity, diversity, target confidence, failure to find, budget |
| X07 | Grouped-feature and shift robustness | Change in faithfulness/stability from locked baseline | Correlation strength, proxy intervention, out-of-domain uncertainty |
| X08 | Optional research viewer evaluation | Predefined comprehension or error-detection outcome | Randomization of display order, consent, blinded scoring; only with required approval |

### Operational definitions
- Predictive calibration: Brier = mean squared error between binary probabilities and labels; NLL uses clipped probabilities with epsilon recorded. Report reliability bins, not merely ECE.
- Faithfulness: quantify a change in the specified model's prediction when selected features are removed/replaced. Use identical perturbation budgets, backgrounds, sample subset and score direction; compare against random and least-important feature ranking. Feature replacement may leave the data manifold, so repeat using conditional/grouped replacements where feasible.
- Attribution stability: compare rank correlations and overlap between explanations to matched inputs, seeds and backgrounds, treating signed/magnitude rankings explicitly. Distinguish identical-model stability from between-model disagreement.
- Image localization: use only if spatial annotations and task alignment are valid. Region overlap is a distinct property, not proof of model faithfulness. Never use an attractive heatmap as ground truth.
- Counterfactual validity: frozen model crosses a predeclared target boundary; feasibility is independent, checked against immutable/range/dependency constraints. Report all attempts, including no solution, and conditional success among feasible examples. Distance uses documented scaled feature costs. Counterfactuals are model hypotheticals, not treatment effects, and changing protected attributes or medically inappropriate features is not recommended.
- Statistical units: patient/volume or base synthetic case; cluster bootstrap when related examples exist, compare methods on identical examples, report 95% intervals and paired differences; identify exploratory metrics. Predeclare primary comparison and sample-size rationale or label pilot results exploratory. Use three training seeds where feasible, report resource ceilings and incomplete runs.

## Implementation interfaces
- Dataset adapter returns sample ID, group ID if permissible, modality, feature/input tensors, labels and permitted metadata. IDs in published artifacts are anonymized synthetic or aggregate only.
- Predictor: fit(config, train) -> model; predict(batch) -> logits/probabilities; explainers accept frozen model and declared reference set, produce attribution tensor with feature IDs.
- Counterfactual result: original prediction, target, candidate, constraint check, objective, steps, success/failure code. Failure must not disappear from denominators.
- All reports carry run_id, code commit, data/version/split, config hash, baseline, sample counts, seeds, method/budget, metric definition, CI, hardware, timestamp and explicit missing/failed status.

## Reproduction and safeguards
Establish tests for leakage, fit-only training, attribution shape/alignment and metric direction; synthetic oracle attribution and randomized-model fixtures; constraint validation; empty/missing groups. Pin dependencies and expose one CLI command per experiment with a toy CPU profile. Export aggregate tables, per-run config and safe visuals only. No clinical care interface, no claims about patient benefit. Avoid publishing private case-level records, even if de-identified, unless access agreement permits it.

## References and verification queue
- MedMNIST official data/code: https://medmnist.com/v2 and https://github.com/MedMNIST/MedMNIST
- Adebayo et al., *Sanity Checks for Saliency Maps* (2018): https://proceedings.neurips.cc/paper_files/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html
- MIMIC access/credentialing: https://mimic.mit.edu/docs/faq/how-to-get-access.html ; ED dataset: https://physionet.org/content/mimic-iv-ed/2.2/
- Metrics Reloaded (2024): https://www.nature.com/articles/s41592-023-02151-z
- CLAIM reporting checklist: https://github.com/RSNA/claim
Before implementing SHAP, integrated gradients, Grad-CAM and counterfactual baselines, review the original papers and pinned library documentation, summarize assumptions, record citation and reproduce reference examples. Do not assert originality until literature search and adversarial comparison are completed.
