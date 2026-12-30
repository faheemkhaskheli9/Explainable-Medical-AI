# Phase 3: fixed-data repeated training pilot

Backlog: XAI-010–012 (partial engineering acceptance only).

## Predeclared plan
1. Freeze the existing synthetic train/validation/test data and perturbation realizations.
2. Run three distinct training seeds; retain each child run manifest and metric/case table.
3. Compare IG, Grad-CAM and occlusion against the existing random baseline on the same cases, reporting deletion and insertion logit differences; repeat training with fixed data and fixed random maps.
4. Export seed-level rows, descriptive mean, sample SD, range and valid count; compare matched conditions within each seed before summarizing.
5. Test duplicate seeds, missing/mismatched conditions and undefined endpoints. Retain all results, including negative ones.

Prior-art anchor: [existing literature review source](https://doi.org/10.1007/s10994-025-06919-6); see the repository's LITERATURE_REVIEW.md for context. This is a repeatability engineering extension, not a verified novel medical method or new full-text review.

## Adversarial review
A fixed held-out dataset across training seeds is not independent population sampling. SD quantifies observed training-run variability only, not a patient confidence interval. No pooling case-seed rows as independent observations. Three seeds are exploratory; no significance tests or clinical conclusions. Keep methods and conditions separate; undefined metrics remain missing with explicit valid counts. No authorized medical datasets are available in this execution, and actual data terms/grouping audit and external validation remain open. This does not complete M0/M1.

## Executed results

72 seed-level and 176 descriptive/contrast metric rows; on the shifted toy set with zero masker, IG minus random mean deletion logit drop was +0.624 (seed SD 0.123). This compares conditional metric averages, not cross-model map agreement. Nor does it establish clinical faithfulness.

Tests: 11 passed. See [example evidence](../examples/phase3/README.md).

Next: audit dataset terms and patient grouping; add fixed-target cross-seed map agreement and prediction-conditioned explanations before authorized image benchmarking.
