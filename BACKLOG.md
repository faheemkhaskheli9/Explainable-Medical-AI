# Ordered implementation backlog

## Execution policy
All tasks below are open; this is the authoritative backlog. Work in dependency order, pick the earliest unblocked priority, and update task status with commit, tests, actual artifacts and unresolved limitations. One logical change per commit; run relevant tests, lint and smoke run before committing. Do not mark experiments complete before real execution and inspection. Record literature/source links and adversarial review in an experiment note before implementing each method. Do not regenerate the backlog instead of implementing open work. Reassess scope after actual pilot data, resource measurements and research review.

Statuses: OPEN / IN PROGRESS / BLOCKED / DONE. P0 = foundation/MVP; P1 = core research; P2 = expansion conditional on evidence/access. All acceptance criteria are engineering/research targets, not clinical standards. Every experiment must have versioned configuration, data provenance, fixed splits, actual results, code commit, reproduced commands and limitations. Negative results count; fabricated values never count.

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
