"""X05-X07 counterfactual feasibility, distance, and shift benchmark."""
from pathlib import Path
from time import perf_counter

import numpy as np

from .counterfactuals import (
    CounterfactualSpec,
    constrained_search,
    nearest_valid_search,
    unconstrained_search,
)
from .data import FEATURES, generate, verify_disjoint
from .models import fit_models, informative_oracle, predict, shortcut_oracle
from .reporting import array_hash, write_run

DEFAULT_CF_CONFIG = {
    "experiment": "x05_x07_counterfactuals",
    "profile": "pilot",
    "seed": 42,
    "train_n": 600,
    "validation_n": 200,
    "test_n": 200,
    "explain_n": 32,
    "budget": 200,
    "proxy_corr": 0.85,
    "shifted_proxy_corr": 0.2,
    "shifted_shortcut_sign": -1.0,
    "residual_quantile": 0.95,
}


def run_counterfactuals(output: Path, config=None, *, seed: int | None = None, data_seed: int | None = None):
    t0 = perf_counter()
    cfg = DEFAULT_CF_CONFIG.copy() if config is None else {**DEFAULT_CF_CONFIG, **config}
    if seed is not None:
        cfg["seed"] = int(seed)
    train_seed = int(cfg["seed"])
    d_seed = train_seed if data_seed is None else int(data_seed)
    cfg["data_seed"] = d_seed
    budget = int(cfg["budget"])
    if not 1 <= cfg["explain_n"] <= cfg["test_n"]:
        raise ValueError("explain_n must be between 1 and test_n")
    if budget < 2:
        raise ValueError("budget must be >= 2")

    train = generate(cfg["train_n"], d_seed, "train", proxy_corr=cfg["proxy_corr"])
    validation = generate(cfg["validation_n"], d_seed + 1, "validation", proxy_corr=cfg["proxy_corr"])
    clean = generate(cfg["test_n"], d_seed + 2, "test_clean", proxy_corr=cfg["proxy_corr"])
    shifted = generate(
        cfg["test_n"],
        d_seed + 3,
        "test_shift",
        shortcut_sign=cfg["shifted_shortcut_sign"],
        proxy_corr=cfg["shifted_proxy_corr"],
    )
    verify_disjoint(train, validation, clean, shifted)

    spec = CounterfactualSpec.fit(
        train.x,
        residual_quantile=float(cfg["residual_quantile"]),
    )
    models = fit_models(train, train_seed)
    predictors = {name: (lambda x, m=m: predict(m, x)) for name, m in models.items()}
    predictors.update({
        "informative_oracle": informative_oracle,
        "shortcut_oracle": shortcut_oracle,
    })

    hashes = {
        role: array_hash(np.column_stack([cohort.x, cohort.y]))
        for role, cohort in [
            ("train", train),
            ("validation", validation),
            ("clean", clean),
            ("shifted", shifted),
        ]
    }
    hashes["spec_bounds"] = array_hash(np.vstack([spec.lower_bounds, spec.upper_bounds]))

    rows, cases = [], []
    for env, cohort in [("clean", clean), ("shifted", shifted)]:
        eval_x = cohort.x[: cfg["explain_n"]]
        eval_ids = cohort.ids[: cfg["explain_n"]]
        eval_y = cohort.y[: cfg["explain_n"]]
        for model_name, fn in predictors.items():
            base_probs = np.asarray(fn(eval_x), dtype=float)
            for method_name in ("nearest_valid", "unconstrained", "constrained"):
                method_cases = []
                for i, (x0, cid, y_true, p0) in enumerate(zip(eval_x, eval_ids, eval_y, base_probs)):
                    pred_class = 1 if float(p0) >= spec.decision_threshold else 0
                    target_class = 1 - pred_class
                    case_seed = train_seed * 1000 + i
                    if method_name == "nearest_valid":
                        res = nearest_valid_search(x0, target_class, fn, train.x, spec, budget=budget)
                    elif method_name == "unconstrained":
                        res = unconstrained_search(x0, target_class, fn, spec, budget=budget, seed=case_seed)
                    else:
                        res = constrained_search(x0, target_class, fn, spec, budget=budget, seed=case_seed)

                    v = res.validation
                    entry = {
                        "environment": env,
                        "model": model_name,
                        "method": method_name,
                        "case": cid,
                        "label": int(y_true),
                        "original_probability": float(p0),
                        "target_class": target_class,
                        "evaluations": res.evaluations,
                        "budget": res.budget,
                        "candidate_found": v is not None,
                        "outcome_valid": bool(v.outcome_valid) if v is not None else False,
                        "immutable_ok": bool(v.immutable_ok) if v is not None else False,
                        "range_ok": bool(v.range_ok) if v is not None else False,
                        "dependency_ok": bool(v.dependency_ok) if v is not None else False,
                        "feasible": bool(v.feasible) if v is not None else False,
                        "valid_and_feasible": bool(v.valid_and_feasible) if v is not None else False,
                        "cf_probability": float(v.predicted_probability) if v is not None else None,
                        "normalized_l2": float(v.normalized_l2) if v is not None else None,
                        "l1_distance": float(v.l1_distance) if v is not None else None,
                        "sparsity": int(v.sparsity) if v is not None else None,
                        "violations": ";".join(v.violations) if v is not None else "no_candidate_found",
                    }
                    method_cases.append(entry)
                    cases.append(entry)

                n_att = len(method_cases)
                valid_list = [c for c in method_cases if c["outcome_valid"]]
                vf_list = [c for c in method_cases if c["valid_and_feasible"]]
                found_list = [c for c in method_cases if c["candidate_found"]]
                rows.append({
                    "environment": env,
                    "model": model_name,
                    "method": method_name,
                    "n_attempts": n_att,
                    "budget": budget,
                    "candidate_found_rate": len(found_list) / n_att,
                    "outcome_validity_rate": len(valid_list) / n_att,
                    "feasibility_rate": sum(c["feasible"] for c in method_cases) / n_att,
                    "valid_and_feasible_rate": len(vf_list) / n_att,
                    "immutable_violation_rate": (
                        sum(not c["immutable_ok"] for c in found_list) / len(found_list)
                        if found_list else None
                    ),
                    "range_violation_rate": (
                        sum(not c["range_ok"] for c in found_list) / len(found_list)
                        if found_list else None
                    ),
                    "dependency_violation_rate": (
                        sum(not c["dependency_ok"] for c in found_list) / len(found_list)
                        if found_list else None
                    ),
                    "mean_normalized_l2_valid": (
                        float(np.mean([c["normalized_l2"] for c in valid_list]))
                        if valid_list else None
                    ),
                    "mean_normalized_l2_valid_and_feasible": (
                        float(np.mean([c["normalized_l2"] for c in vf_list]))
                        if vf_list else None
                    ),
                    "mean_sparsity_valid": (
                        float(np.mean([c["sparsity"] for c in valid_list]))
                        if valid_list else None
                    ),
                    "mean_evaluations": float(np.mean([c["evaluations"] for c in method_cases])),
                })

    manifest_cfg = {
        **cfg,
        "immutable_features": [FEATURES[i] for i in spec.immutable_indices],
        "dependencies": [
            {
                "source": FEATURES[d.source_idx],
                "target": FEATURES[d.target_idx],
                "slope": d.slope,
                "intercept": d.intercept,
                "residual_tol": d.residual_tol,
            }
            for d in spec.dependencies
        ],
    }
    write_run(
        output,
        manifest_cfg,
        rows,
        cases,
        hashes,
        perf_counter() - t0,
        [
            "Observed linear proxy dependency is a statistical constraint fit on train, not a causal treatment effect.",
            "All validity and feasibility rates use the all-attempt denominator; infeasible cases are never dropped.",
            "shortcut_oracle depends only on the non-actionable shortcut feature and serves as an infeasibility negative control.",
            "Synthetic tabular data and single training seed; not clinical decision support.",
        ],
    )
    return rows
