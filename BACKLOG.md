# Ordered implementation backlog

## Execution policy
Tasks below are OPEN unless explicitly tracked in the implementation status; this is the authoritative backlog. Work in dependency order, pick the earliest unblocked priority, and update task status with commit, tests, actual artifacts and unresolved limitations. One logical change per commit; run relevant tests, lint and smoke run before committing. Do not mark experiments complete before real execution and inspection. Record literature/source links and adversarial review in an experiment note before implementing each method. Do not regenerate the backlog instead of implementing open work. Reassess scope after actual pilot data, resource measurements and research review.

Statuses: OPEN / IN PROGRESS / BLOCKED / DONE. P0 = foundation/MVP; P1 = core research; P2 = expansion conditional on evidence/access. All acceptance criteria are engineering/research targets, not clinical standards. Every experiment must have versioned configuration, data provenance, fixed splits, actual results, code commit, reproduced commands and limitations. Negative results count; fabricated values never count.

## Implementation status — basic code (2026-12-29)

XAI-001 and XAI-003–009: IN PROGRESS (synthetic split checks, baseline and oracle comparisons, four tests, wheel and installed CLI verified). XAI-002 remains OPEN; full evidence/method audit, dataset registry, multi-seed stability and uncertainty, conditional explainers, standard SHAP/Captum adapters, medical image study and complete M0 evaluation are pending.

**Actual verification:** `python -m unittest discover -s tests -v`, source compilation, offline wheel build, wheel installation without fetching dependencies, and installed CLI rerun with byte-identical aggregate metrics passed. The [example report](examples/pilot/run.json) records actual configuration/source/input hashes and limitations. Ruff was unavailable locally; v0.1.0 hosted CI subsequently completed successfully. No clinical data used. Two independent synthetic environments, six predictors including negative controls, 36 aggregate and 1,728 explanation-case rows. One deliberately shortcut-dependent logistic baseline has AUROC 0.978 in the clean synthetic environment and 0.120 under the changed shortcut/proxy environment. Not a medical result.

Next: finish incomplete foundation acceptance criteria and full method/rights review before expanding. Do not mark M0 complete from this smoke pilot.

## Implementation status — phase 2 (v0.2.0)

XAI-010–012: IN PROGRESS with a trainable tiny CNN and binary local NPZ adapter, IG, Grad-CAM, occlusion, random/edge/randomized-parameter controls, two fixed masking representations, fixed 20% deletion/insertion budgets and known-gradient/completeness tests. Existing tabular results remain byte-identical. Local tests 9/9, wheel build and local NPZ fixture path passed. The tiny CNN uses a versioned reproducible contract identical to Medical-AI-Reliability; both produced the identical model-parameter digest in the toy benchmark. XAI-002 and full-method review remain OPEN. No real MedMNIST data was downloaded; patient-level grouping, external validation, repeated-seed results, imaging-wide architecture/method comparisons and clinical evidence remain incomplete.

**Measured phase-2 evidence:** 24 aggregate and 288 explanation rows; 80 independent clean and 80 inverted-shortcut synthetic shape examples, 12 explained per environment, one seed. [Metrics](examples/phase2/metrics.csv) and [provenance](examples/phase2/run.json). Do not interpret high toy AUROC as clinical accuracy, or localization as faithfulness. Next: verify official dataset and terms and group/split metadata, reproduce image baseline on authorized data, repeat multiple seeds and assess explanations under independent corruption/shortcut conditions; counterfactuals remain subsequent. M0 and M1 remain incomplete.


## Implementation status — phase 3 (2026-12-29)

XAI-010–012: IN PROGRESS. Three fixed-data training-seed repetitions implemented and executed. Fixed input hashes verified; condition-matched contrasts, per-seed metrics, descriptive mean/sample SD/range/valid counts, child manifests and regression tests available. [Plan and adversarial review](experiments/phase3.md); [actual results](examples/phase3/README.md). 72 seed-level and 176 descriptive/contrast metric rows; on the shifted toy set with zero masker, IG minus random mean deletion logit drop was +0.624 (seed SD 0.123). This compares conditional metric averages, not cross-model map agreement. Nor does it establish clinical faithfulness.

Local tests: 11 passed. Hosted CI repeat smoke configured; remote status pending. Next: audit dataset terms and patient grouping; add fixed-target cross-seed map agreement and prediction-conditioned explanations before authorized image benchmarking. M0/M1 remain incomplete.

## Implementation status — phase 4 acquisition (2026-12-30)

XAI-010–012: IN PROGRESS. Pinned public dataset acquisition, checksum gate, local verification/import and offline fixture tests implemented. [Plan, sources, commands and limitations](experiments/phase4.md). Tests: 13 passed. Real downloads/training not completed; patient-level grouping and clinical validation remain open. Next: acquire verified real files and execute held-out baseline, then advance model/benchmark methods after inspection.

## Implementation status — phase 5 counterfactuals (2026-12-31)

XAI-013–016: IN PROGRESS. Implemented `counterfactuals.py` (train-fitted `CounterfactualSpec`, independent `validate_counterfactual`, and matched-budget `nearest_valid`, `unconstrained`, and `constrained` search), `cf_experiment.py`, and `xai run counterfactuals` CLI. Tests: 18 passed; ruff clean. [Plan, commands and measured synthetic results](experiments/phase5_counterfactuals.md). On the synthetic structural benchmark (32 cases/env, budget=200), `nearest_valid` and `unconstrained` achieve 1.00 outcome validity with 0.00 valid-and-feasible, whereas `constrained` reaches 1.00 on `informative_oracle`, 0.88 (0.84 shifted) on `logistic` at roughly 2× normalized L2 distance, 0.41–0.47 on shortcut-reliant `tree`/`boosted` models (0.28–0.31 shifted), and 0.00 on the `shortcut_oracle` infeasibility negative control. Multi-seed counterfactual sweeps, viewer (XAI-017), XAI-002, and real MedMNIST execution remain OPEN.

## Implementation status — phase 6 viewer & benchmark card (2026-12-31)

XAI-017 and XAI-018: IN PROGRESS. Implemented `viewer.py` (`xai view --runs ... --output viewer.html`: zero-dependency offline HTML viewer with non-clinical banner, provenance, explicit limitations, separate aggregate metrics, and filterable failure/infeasible case inspector) and `BENCHMARK_CARD.md` (dataset/method summary, measured failure cases, reproducibility contract, and applicable CLAIM transparency items). Tests: 20 passed; ruff clean; CI smoke generates a combined HTML viewer from attribution and counterfactual runs. Real MedMNIST execution, full XAI-002 prior-art contrast, and P2 clinical/human studies remain OPEN.

## Implementation status — phase 7 H2 conditional Shapley & tabular/CF repeats (2027-01-02)

XAI-007–009 and XAI-016: IN PROGRESS. Added train-fitted Gaussian `conditional_shapley` and `ranking_agreement` to `explainers.py` and `experiment.py` (testing H2), and extended `xai run repeat` with `--target {image,synthetic,counterfactuals}` using strict `data_seed` vs. `seed` separation. Tests: 22 passed; ruff clean. [Plan and measured 3-seed results](experiments/phase7_conditional_repeat.md). On the synthetic benchmark, `conditional_shapley` shifts `mean_proxy_abs_score` from `0.0000 → 0.0789` on `informative_oracle` (top-1 agreement `0.708`, rank corr `0.641`), `0.0177 → 0.0637` on `logistic`, and `0.0337 → 0.0736` on `boosted`; 3-seed constrained counterfactuals expose high split-sensitivity in `tree` (`0.615 ± 0.130`). Real MedMNIST execution, full XAI-002 prior-art contrast, and P2 clinical/human studies remain OPEN.

## Implementation status — phase 8 v0.3.0 release & XAI-002 prior-art gate (2027-01-02)

XAI-002: DONE for the `v0.3.0` synthetic/local suite (external-package `SHAP`/`Captum`/`Quantus` and real-data cross-checks remain conditional). Added the full-method prior-art contrast table to [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md), updated [BENCHMARK_CARD.md](BENCHMARK_CARD.md) to `v0.3.0`, published [CHANGELOG.md](CHANGELOG.md), and added CI wheel-build + installed-CLI verification (`v0.3.0` released). Real MedMNIST execution (`--local-file`), cross-seed pixel-map rank agreement, and P2 clinical/human studies (`XAI-022`) remain OPEN.

## Active implementation cycle — 2026-12-29

**Focus:** X01–X02, reproducible synthetic explanation benchmark. This is the second two-week block (weeks 3–4) of a six-week portfolio cycle across the three medical research repositories, approximately 40 focused hours (4 hours/day, 5 days/week). These are estimates, not completion claims. Task statuses are tracked below; no experiment is complete until verified.

| Working block | Existing tasks | Concrete output and acceptance check |
|---|---|---|
| 1 (6 h) | XAI-001,003 | Installable Python package, typed config/CLI, locked dependencies, pytest/ruff CI; local synthetic dataset registry with source/version/group/label schema. CPU-only smoke run with no downloads. |
| 2 (8 h) | XAI-002 | Evidence table of at least 10 relevant original studies on attribution faithfulness, model/label randomization, perturbation validity, correlated features and benchmark design. Compare controls and metrics; verify papers/docs; formulate a falsifiable gap and record objections before method implementation. |
| 3 (8 h) | XAI-004,005 | Define a documented synthetic data-generating process: informative variables, correlated proxies, irrelevant features and a spurious feature with changed association across environments. Freeze grouped train/validation/test manifests; test leakage, train-only transform fitting, deterministic generation and known dependency fixture. |
| 4 (8 h) | XAI-006,007 | Fit logistic, shallow tree and a small boosted model; record predictions and calibration; implement coefficient, permutation and applicable SHAP adapters with consistent feature IDs, fixed train-only background and documented evaluation budget. Test attribution contracts and toy fixtures. |
| 5 (10 h) | XAI-008,009 | Implement grouped/independent perturbation comparison, random ranking and model randomization controls, rank/stability checks and invalid-case flags; run X01–X02 on locked held-out cases. Export per-case scores, paired aggregate differences, uncertainty intervals, failure examples and resource profile. |

**Literature-driven refinement (2026-12-29):** See the [evidence matrix and prior-art review](LITERATURE_REVIEW.md). XAI-002 has a preliminary 12-study evidence matrix but remains OPEN pending full-method/rights verification and novelty contrast. XAI-004–009 must distinguish generator truth from frozen-model behavior and explanation behavior; use a known-function model oracle, null/shortcut controls, independent versus grouped perturbations, matched budgets and output-conditioned stability. XAI-010–012 must record class-specific versus agnostic targets, compare two predeclared masking schemes and include seed and randomization checks. For XAI-013–016 compare existing counterfactual benchmark designs, with independent feasibility checks. Do not claim synthetic ground-truth evaluation, SHAP robustness or Grad-CAM benchmarking as novel; contrast XAI-TRIS, recent medical explainability metric validation and distance-controlled SHAP fragility work.

**First executable result:** one CPU command (proposed `xai run synthetic --profile pilot`) writes a run manifest, predictions, attribution results and benchmark table/plots. Compare at least the specified transparent and post-hoc baselines where applicable; specify local/global attribution separately, comparator budgets, sign/ranking policy, background and perturbation scheme. Target three training seeds if feasible; record any incomplete runs and report the actual seed count. Include random ranking and a randomized-model control; no single composite trust score.

**Gate to the following cycle:** complete XAI-001–009 with test/CI status and inspected X01–X02 artifacts. If the schedule runs out, report exactly which comparators or controls are missing; do not label M0 complete. Next prioritize XAI-010–012 (small image task, CNN, occlusion, Integrated Gradients and Grad-CAM with edge/random and model-randomization controls). Coordinate a potential common image task with Medical-AI-Reliability: reuse only authorized data manifests/split conventions and frozen model artifacts after checking task compatibility. Keep counterfactuals and viewer deferred until explanation results exist.

**Adversarial review:** synthetic causal structure is known but attribution of a learned model is not necessarily identical to causal importance. Correlated proxies and perturbations outside the data manifold can make metrics misleading; compare grouped/conditional perturbation controls and prediction sensitivity. A method may merely reflect the model's shortcut, not patient physiology. Inspect failure cases and changes in model predictions; do not use heatmaps or correlations as causal or clinical validation. If methods cannot be meaningfully compared under the same perturbation budget, narrow the primary endpoint before expanding.


## Implementation blueprint — first 90 days

This expands the active cycle within the authoritative backlog. Portfolio sequencing: QMI weeks 1–2 and 7–8, XAI weeks 3–4 and 9–10, REL weeks 5–6 and 11–12. Budget is 20 h/week total, approximately 80 h per repository; gates take precedence over dates. First releases remain independent. Shared models or data are optional and require rights/task compatibility.

### Phase A: controlled tabular explanation benchmark (weeks 3–4, XAI-001–009)
| Checkpoint | Build and verify |
|---|---|
| A1 | Establish installable package, offline CI and CLI, `src/xai/data.py`, `models.py`, `explainers.py`, `evaluation.py`, `reporting.py`, `cli.py` (split modules if warranted), `configs/x01_x02_pilot.yaml`, `tests/`, data/artifact ignore rules; manifest schema and leakage checks. |
| A2 | Specify synthetic generator equations and seeds with informative, correlated proxy, distractor, immutable and changed-shortcut features, plus known-function informative and shortcut-dependent predictors. Freeze grouped split and alternate environments before model fit; test deterministic labels, generator-truth versus model-truth, train-only transforms, null features and oracle predictions. |
| A3 | Fit logistic, shallow tree and small boosted baselines with recorded probabilistic outputs. Implement applicable coefficient, permutation and SHAP adapters; independently test attribution shape, feature IDs, expected oracle response and sign/reference conventions. Fix explanation budget, background and evaluation cases. |
| A4 | Implement independent/grouped perturbation, random/least-important ranking, null/shortcut and randomized-model controls. Compare attribution change to prediction change; predeclare comparable-distance/prediction filters, sensitivity to masker, separate ranking/faithfulness/stability and failures. Record seed counts; target 3 if feasible. |
| A5 | Execute X01–X02 via `xai run synthetic --profile pilot`; save predictions, attribution table, metric tables, paired differences/intervals, false-positive attribution and failure cases, run manifest, runtime and test logs. Complete focused full-method comparison of XAI-TRIS, SHAP fragility and recent medical metric validation. |

**Release A gate:** testable known-model oracle plus real held-out X01–X02 comparison; XAI-001–009 complete. An incomplete comparator or seed is explicitly flagged; do not claim M0 complete prematurely.

### Phase B: controlled image explanation benchmark (weeks 9–10, XAI-010–012)
| Checkpoint | Build and verify |
|---|---|
| B1 | Lock one small binary MedMNIST dataset after rights/grouping audit (candidate same task as REL when compatible, not required). Document image resolution, standard split, labels and grouping limits. Train lightweight CNN or use frozen compatible authorized REL baseline; record exact checkpoint hash and held-out set. |
| B2 | Implement occlusion, Integrated Gradients and Grad-CAM with common feature alignment, fixed class target and matched case sets; include random map, edge control, model-parameter randomization; test artificial spatial fixture and attribution shape/alignment. |
| B3 | Execute X03–X04: deletion/insertion or other predeclared perturbation outcome using two declared replacement schemes; compare explanation stability across seeds and plausible nuisance/shortcut changes. Separate class-specific and agnostic explanations, flag method ranking reversals and prediction changes. No anatomical localization claims without valid annotations. |
| B4 | Save `configs/x03_x04_pilot.yaml`, report comparing per-case and aggregate metrics, failed controls, actual runtime, example synthetic/rights-approved images and commands. If image data blocked, perform synthetic image fixture separately and mark M1 incomplete. |

**Release B gate:** XAI-010–012 actual held-out runs, negative-control checks and method assumptions verified. After 90 days: XAI-013–016 counterfactual feasibility and robustness, using independent constraint validator, all-attempt denominator, nearest-valid baseline and matched search budgets. XAI-017 viewer only after measured results; authorized clinical and human studies remain conditional.

### Engineering and evidence contract
- The synthetic pilot command is implemented; additional planned commands are not. CI: `ruff check .`, `pytest -q`, offline CPU toy smoke; pin installed dependencies and keep SHAP/Captum/PyTorch versions reproducible. No private images or employer clinical data.
- Each `runs/<run_id>/` includes `run.json` (commit/config/data hashes, model/background/masker versions, seeds, hardware, duration, status), `metrics.csv`, `cases.csv` (synthetic or permitted identifiers), attribution outputs and failure log; publish only rights-approved aggregate or synthetic outputs. Add `experiments/X01_X02.md` and `experiments/X03_X04.md` with protocol, prior-art comparison and actual limitations.
- If perturbations leave the distribution or an oracle/negative control fails, investigate before reporting. Avoid equating attribution with causal effects or agreement with clinical truth. Keep CPU tabular first, small image models on 16 GB RAM/6 GB VRAM; measure actual memory before larger model use.


## P0 — foundations and pilot
| ID | Task | Depends | Definition of done |
|---|---|---|---|
| XAI-001 | Establish Python project, CLI, config, dependency lock, gitignore and CI | — | Clean install; format/lint/test and CPU fixture command pass; private files and artifacts excluded |
| XAI-002 | Literature and competing benchmark review | — | Evidence table of at least 10 directly relevant original studies; compare task/method/metric/limitations, identify testable gap and adversarial objections |
| XAI-003 | Dataset registry, license checklist and manifest | XAI-001 | Version/terms/source hash/grouping/label schema validated; reject data with unknown rights |
| XAI-004 | Synthetic tabular generator and causal/association fixture | XAI-001 | Deterministic features, proxies, noise, immutable fields and alternate environment; known ground truth tests |
| XAI-005 | Split and preprocessing pipeline | XAI-003,004 | No cross-group contamination; encoders fit only on train; automated regression test |
| XAI-006 | Transparent predictors and reporting | XAI-005 | Logistic/short tree and boosted baseline; probability outputs, baseline performance/calibration, seeds and test fixtures |
| XAI-007 | Tabular explanation adapters | XAI-006 | Coefficients/permutation/SHAP supported where applicable; known synthetic fixture, clear reference/background and shape contracts |
| XAI-008 | Faithfulness, controls and stability metrics | XAI-007 | Grouped/random perturbations, ranking agreement, model randomization, missing/constant cases and metric direction tests |
| XAI-009 | First experiment X01-X02 | XAI-002,008 | Locked config, paired comparison, CIs, actual artifacts, failure analysis, repeatable command |
| XAI-010 | MedMNIST image adapter and CNN baseline | XAI-003,005 | One selected task, documented official split and grouping limits; small training run and model/report |
| XAI-011 | Image explainers and negative controls | XAI-010 | Occlusion/IG/Grad-CAM plus edge/random controls; synthetic saliency alignment, budget documentation |
| XAI-012 | X03-X04 evaluation | XAI-008,011 | Deletion/insertion + randomization test result and failure cases on fixed sample set |

## P1 — counterfactuals and robustness
| ID | Task | Depends | Definition of done |
|---|---|---|---|
| XAI-013 | Counterfactual specification and candidate validator | XAI-004,006 | Immutable/range/dependency constraints and outcome predicates; invalid and infeasible examples tested |
| XAI-014 | Nearest-valid and unconstrained search | XAI-013 | Budget/failure logs and reproducible baselines, all attempts counted |
| XAI-015 | Constrained optimization | XAI-014 | At least one constraint-aware algorithm; match search budget, enforce validation independent of optimizer |
| XAI-016 | Counterfactual and stability experiments X05-X07 | XAI-012,015 | Paired results, coverage/all attempts, shift and correlation sweep, adversarial review |
| XAI-017 | Research explanation viewer | XAI-009,012,016 | Compare methods and failures; clearly disclose uncertainty, no clinical instructions, no restricted data |
| XAI-018 | Benchmark card and first research report | XAI-016 | Dataset/method cards, source citations, representative failure cases, environment/commands, limitations and CLAIM checklist where applicable |

## P2 — expanded research (conditional)
| ID | Task | Depends | Definition of done |
|---|---|---|---|
| XAI-019 | Authorized longitudinal cohort protocol | XAI-018 | Access/DUA confirmed, endpoint and time cutoff approved, leakage audit, group boundaries; otherwise remain blocked |
| XAI-020 | Dynamic risk explanation study | XAI-019 | Time-aware prediction baselines, horizon-specific explanation evaluation, calibration and temporal/group holdout |
| XAI-021 | Generative/causal-manifold counterfactual comparison | XAI-015, literature review | Defined structural assumptions, comparable budgets and feasibility metrics; explicitly no treatment-effect claims |
| XAI-022 | Human-comprehension study design | XAI-017 | Ethics/consent/approval and scoring plan before recruitment; no study if unavailable |
| XAI-023 | External validation and research manuscript | XAI-018 + approved data | Independent dataset or held-out setting, robust uncertainty, peer critique, cited validated results |
 
## Milestone gates
M0 = 001–009; M1 = 010–012; M2 = 013–018; M3 = approved P2. First prioritize genuine synthetic and image results; avoid building a complicated viewer before explanation quality is measured.
