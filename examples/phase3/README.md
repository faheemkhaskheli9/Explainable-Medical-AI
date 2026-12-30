# Phase 3 reproducibility artifacts

Generated locally with `xai run repeat --output runs/phase3` on synthetic data only.
See [protocol](../../experiments/phase3.md) for the predeclared plan and caveats.
Child manifests reference the parent commit at execution time; their source digest identifies the tested working-tree implementation. Runtime/platform may differ on rerun. The command retains complete child metric/case tables and models (where applicable) locally; only aggregate tables and manifests are versioned here.

72 seed-level and 176 descriptive/contrast metric rows; on the shifted toy set with zero masker, IG minus random mean deletion logit drop was +0.624 (seed SD 0.123). This compares conditional metric averages, not cross-model map agreement. Nor does it establish clinical faithfulness.

Tests: 11 passed. No clinical validation.
