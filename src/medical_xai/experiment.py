"""Synthetic XAI pilot, distinguishing data-generating truth and model response."""
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score

from .data import FEATURES, generate, verify_disjoint
from .explainers import (conditional_shapley, fixed_reference_shapley, grouped_perturbation,
                         local_attribution_fragility, occlusion, permutation_importance,
                         ranking_agreement, top_feature_drop)
from .models import fit_models, informative_oracle, predict, shortcut_oracle
from .reporting import array_hash, write_run

DEFAULT_CONFIG = {
    "experiment": "x01_x02_synthetic", "profile": "pilot", "seed": 42,
    "train_n": 600, "validation_n": 200, "test_n": 200, "explain_n": 48,
    "proxy_corr": .85, "shifted_proxy_corr": .2, "shifted_shortcut_sign": -1.0,
    "conditional_samples": 16,
}


def run(output: Path, config=None, *, seed: int | None = None, data_seed: int | None = None):
    t0 = perf_counter()
    cfg = DEFAULT_CONFIG.copy() if config is None else {**DEFAULT_CONFIG, **config}
    if seed is not None:
        cfg["seed"] = int(seed)
    train_seed = int(cfg["seed"])
    d_seed = train_seed if data_seed is None else int(data_seed)
    cfg["data_seed"] = d_seed
    if not 1 <= cfg["explain_n"] <= cfg["test_n"]:
        raise ValueError("explain_n must be between 1 and test_n")
    train = generate(cfg["train_n"], d_seed, "train", proxy_corr=cfg["proxy_corr"])
    validation = generate(cfg["validation_n"], d_seed + 1, "validation",
                          proxy_corr=cfg["proxy_corr"])
    clean = generate(cfg["test_n"], d_seed + 2, "test_clean", proxy_corr=cfg["proxy_corr"])
    shifted = generate(cfg["test_n"], d_seed + 3, "test_shift",
                       shortcut_sign=cfg["shifted_shortcut_sign"],
                       proxy_corr=cfg["shifted_proxy_corr"])
    verify_disjoint(train, validation, clean, shifted)
    reference = train.x.mean(axis=0)
    # Train-only mean reference deliberately creates a simple interventional game.
    models = fit_models(train, train_seed)
    predictors = {name: (lambda x, m=m: predict(m, x)) for name, m in models.items()}
    predictors.update({"informative_oracle": informative_oracle, "shortcut_oracle": shortcut_oracle})
    # Random-label negative control, trained on the same training inputs only.
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    random_label_model = make_pipeline(
        StandardScaler(), LogisticRegression(random_state=train_seed)
    ).fit(train.x, np.random.default_rng(train_seed + 11).permutation(train.y))
    predictors["random_label_logistic"] = lambda x: predict(random_label_model, x)
    rows, cases = [], []
    hashes = {role: array_hash(np.column_stack([cohort.x, cohort.y]))
              for role, cohort in [("train", train), ("validation", validation),
                                   ("clean", clean), ("shifted", shifted)]}
    hashes["reference"] = array_hash(reference)
    for env, cohort in [("clean", clean), ("shifted", shifted)]:
        x = cohort.x[:cfg["explain_n"]]
        feature_scale = np.maximum(train.x.std(axis=0), 1e-6)
        for name, fn in predictors.items():
            predictions = fn(cohort.x)
            discrimination = (float(roc_auc_score(cohort.y, predictions))
                              if len(np.unique(cohort.y)) == 2 else None)
            brier = float(np.mean((predictions - cohort.y) ** 2))
            shap = fixed_reference_shapley(fn, x, reference)
            cond_shap = conditional_shapley(
                fn, x, train.x, n_samples=int(cfg["conditional_samples"]), seed=d_seed + 19
            )
            oc = occlusion(fn, x, reference)
            random_scores = np.random.default_rng(d_seed + 7).normal(size=x.shape)
            group = grouped_perturbation(fn, x, reference, [(0, 2), (4,)])
            perm = permutation_importance(fn, cohort.x, cohort.y, d_seed + 6)
            completeness = float(np.max(np.abs(
                shap.sum(axis=1) - (fn(x) - fn(np.broadcast_to(reference, x.shape)))
            )))
            frag_by_method = {
                "fixed_reference_shapley": local_attribution_fragility(
                    fn, lambda arr, f=fn: fixed_reference_shapley(f, arr, reference),
                    x, shap, feature_scale=feature_scale, seed=d_seed + 29,
                ),
                "occlusion": local_attribution_fragility(
                    fn, lambda arr, f=fn: occlusion(f, arr, reference),
                    x, oc, feature_scale=feature_scale, seed=d_seed + 29,
                ),
            }
            for method, attrs in [
                ("fixed_reference_shapley", shap),
                ("conditional_shapley", cond_shap),
                ("occlusion", oc),
                ("random_ranking_control", random_scores),
            ]:
                drop = top_feature_drop(fn, x, reference, attrs)
                agree = ranking_agreement(attrs, shap)
                frag = frag_by_method.get(method)
                rows.append({
                    "environment": env, "model": name, "method": method,
                    "n_predictions": len(cohort.y), "n_explained": len(x),
                    "auroc": discrimination, "brier": brier,
                    "mean_top_feature_abs_probability_drop": float(drop.mean()),
                    "score_kind": "unitless_random_ranking" if method == "random_ranking_control" else "probability_attribution",
                    "mean_proxy_abs_score": None if method == "random_ranking_control" else float(np.abs(attrs[:, 2]).mean()),
                    "mean_distractor_abs_score": None if method == "random_ranking_control" else float(np.abs(attrs[:, 3]).mean()),
                    "mean_shortcut_abs_score": None if method == "random_ranking_control" else float(np.abs(attrs[:, 4]).mean()),
                    "top1_agreement_with_fixed_shapley": agree["top1_agreement"],
                    "mean_rank_corr_with_fixed_shapley": agree["mean_rank_corr"],
                    "fragility_matched_neighbors": frag["matched_neighbors"] if frag else None,
                    "fragility_top1_flip_rate": frag["top1_flip_rate"] if frag else None,
                    "fragility_mean_rank_corr": frag["mean_rank_corr"] if frag else None,
                    "fragility_mean_abs_pred_delta": frag["mean_abs_pred_delta"] if frag else None,
                    "group_signal_proxy_abs_drop": float(np.abs(group[(0, 2)]).mean()),
                    "group_shortcut_abs_drop": float(np.abs(group[(4,)]).mean()),
                    "shapley_completeness_max_error": completeness if method == "fixed_reference_shapley" else None,
                    "permutation_brier_delta_shortcut": float(perm[4]),
                })
                for i, attr in enumerate(attrs):
                    cases.append({"environment": env, "model": name, "method": method,
                                  "case": cohort.ids[i], "label": int(cohort.y[i]),
                                  "probability": float(predictions[i]), "top_feature": FEATURES[int(np.argmax(np.abs(attr)))],
                                  "top_feature_abs_probability_drop": float(drop[i]),
                                  **{f"attr_{key}": float(val) for key, val in zip(FEATURES, attr)}})
    write_run(output, cfg, rows, cases, hashes, perf_counter() - t0, [
        "Synthetic post-outcome shortcut is intentional; not a clinical predictor.",
        "Compares off-manifold fixed-reference Shapley with train-fitted Gaussian conditional Shapley (H2); neither is causal.",
        "Global permutation importance and local probability attributions are different quantities.",
        "Single training seed per run (use xai run repeat --target synthetic for multi-seed dispersion).",
        "Random scores are ranking controls, not calibrated probability attributions.",
    ])
    return rows
