# Changelog

All notable changes to `explainable-medical-ai` are documented in this file.
This repository is research software only and is not validated for clinical care.

## [0.8.0] - 2027-01-02

### Added
- TCAV-style Concept Activation Vector and shortcut-concept sensitivity audit (`xai run concepts`, `src/medical_xai/concepts.py`) on `TinyCNN` quadrant-pooled activations comparing `signal_shape`, `shortcut_corner`, and a 10-seed `random_concept_control` across shortcut-trained vs. neutral-trained models, flagging weak CAVs (`cav_val_auroc < 0.70`) as invalid (#16).

## [0.7.0] - 2027-01-02

### Added
- Adebayo et al. parameter and label randomization sanity checks (`xai run sanity`, `src/medical_xai/sanity_checks.py`) comparing trained `TinyCNN` attributions (Grad-CAM, Integrated Gradients, block occlusion) against cascading top-layer / full parameter randomization and label-randomization controls via Spearman rank correlation, SSIM, and top-20% pixel Jaccard overlap (#14).

## [0.6.0] - 2027-01-02

### Added
- Paired frozen-model reliability and explanation stability audit (`xai run paired`, `src/medical_xai/paired_audit.py`) linking case-level prediction error, validation-calibrated probability shift, and IG/Grad-CAM map stability across corruptions on the shared `TinyCNN` contract (#12).

## [0.5.0] - 2027-01-02

### Added
- Distance- and prediction-conditioned local attribution fragility (`local_attribution_fragility` in `explainers.py` and `experiment.py`, measuring top-1 flip rate and Spearman rank correlation across nearby neighbors with `|Δp| <= 0.05`) (#10).

## [0.4.0] - 2027-01-02

### Added
- Cross-seed pixel-map rank agreement (`map_agreement.csv`, Spearman rank correlation & top-20% pixel Jaccard overlap, reported overall and prediction-matched) in `xai run repeat --target image` with saved `attributions.npz` (#8).
- Full-method prior-art contrast table (`XAI-002` closed for the synthetic/local suite) in `LITERATURE_REVIEW.md` and updated `BENCHMARK_CARD.md` (#7).

## [0.3.0] - 2027-01-02

### Added
- `H2` train-fitted Gaussian conditional Shapley explainer (`conditional_shapley`) and `ranking_agreement` diagnostics for correlated tabular features (#5).
- Multi-seed repeatability support across `image`, `synthetic`, and `counterfactuals` targets via `xai run repeat --target {image,synthetic,counterfactuals}` (#5).
- Constrained counterfactual validator (`XAI-013`–`016`) and `X05`–`X07` matched-budget benchmark via `xai run counterfactuals` (#2).
- Zero-dependency offline HTML research viewer (`xai view`, `XAI-017`) and `BENCHMARK_CARD.md` (`XAI-018`) summarizing benchmark scope, failures, and limitations (#3).
- Verified local `--dataset` support in `xai run repeat` (#1).
- MIT License (#4).
- Wheel build and installed-CLI verification step in GitHub Actions CI.

## [0.2.0] - 2026-04-01

### Added
- Pinned public dataset acquisition and SHA-256 verification (`xai data acquire` / `verify`).
- Fixed-data multi-seed repeatability evaluation (`xai run repeat`).
- Image CNN attribution benchmark and local dataset adapter (`xai run image`).

## [0.1.0] - 2026-03-01

### Added
- Initial synthetic tabular attribution and explanation benchmark (`xai run synthetic`).
- Research governance documents (`RESEARCH_PLAN.md`, `LITERATURE_REVIEW.md`, `IMPLEMENTATION_BLUEPRINT.md`, `BACKLOG.md`).
