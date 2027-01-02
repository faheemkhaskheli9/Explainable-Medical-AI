"""Exact fixed-reference Shapley values for small-dimensional synthetic fixtures.

This is an enumerated reference game, not conditional SHAP or a causal attribution.
All methods compare the same frozen predictor probability unless stated otherwise.
"""
from itertools import combinations
from math import factorial

import numpy as np


def fixed_reference_shapley(predict, x, reference):
    x, ref = np.asarray(x, float), np.asarray(reference, float)
    if x.ndim != 2 or ref.shape != (x.shape[1],) or not 1 <= x.shape[1] <= 10:
        raise ValueError("fixed-reference Shapley supports 1–10 features")
    n, d = x.shape
    values = {}
    for k in range(d + 1):
        for subset in combinations(range(d), k):
            masked = np.broadcast_to(ref, x.shape).copy()
            if subset:
                masked[:, subset] = x[:, subset]
            out = np.asarray(predict(masked), dtype=float)
            if out.shape != (n,) or not np.isfinite(out).all():
                raise ValueError("predictor must return finite vector")
            values[frozenset(subset)] = out
    result = np.zeros((n, d))
    for i in range(d):
        for subset, value in values.items():
            if i not in subset:
                k = len(subset)
                w = factorial(k) * factorial(d - k - 1) / factorial(d)
                result[:, i] += w * (values[subset | {i}] - value)
    return result


def occlusion(predict, x, reference):
    x = np.asarray(x)
    original = np.asarray(predict(x))
    result = np.empty_like(x, dtype=float)
    for i in range(x.shape[1]):
        removed = x.copy()
        removed[:, i] = reference[i]
        result[:, i] = original - predict(removed)
    return result


def grouped_perturbation(predict, x, reference, groups):
    original = np.asarray(predict(x))
    result = {}
    for group in groups:
        modified = x.copy()
        modified[:, list(group)] = np.asarray(reference)[list(group)]
        result[tuple(group)] = original - predict(modified)
    return result


def top_feature_drop(predict, x, reference, rankings):
    if rankings.shape != x.shape:
        raise ValueError("ranking shape mismatch")
    moved = x.copy()
    index = np.argmax(np.abs(rankings), axis=1)
    moved[np.arange(len(x)), index] = np.asarray(reference)[index]
    return np.abs(predict(x) - predict(moved))


def permutation_importance(predict, x, y, seed):
    """Global Brier increase after shuffling a feature on evaluation samples."""
    rng = np.random.default_rng(seed)
    base = np.mean((predict(x) - y) ** 2)
    values = []
    for i in range(x.shape[1]):
        altered = x.copy()
        altered[:, i] = rng.permutation(altered[:, i])
        values.append(float(np.mean((predict(altered) - y) ** 2) - base))
    return np.asarray(values)


def conditional_shapley(predict, x, train_x, *, n_samples: int = 16, seed: int = 42, reg: float = 1e-6):
    """Exact Shapley enumeration using train-fitted Gaussian conditional expectations/samples.

    Unlike ``fixed_reference_shapley`` (which replaces absent features with a fixed vector),
    absent features X_{\\bar S} are sampled from the train-fitted conditional Gaussian
    N(mu_{\\bar S | S}(x_S), Sigma_{\\bar S | S}). Correlated proxies therefore share credit
    with informative signals (testing H2). Not a causal attribution.
    """
    x_arr = np.asarray(x, dtype=float)
    tr = np.asarray(train_x, dtype=float)
    if x_arr.ndim != 2 or tr.ndim != 2 or x_arr.shape[1] != tr.shape[1] or not 1 <= x_arr.shape[1] <= 10:
        raise ValueError("conditional Shapley supports 1–10 matching features")
    if len(tr) < 5 or n_samples < 1:
        raise ValueError("need at least 5 training rows and n_samples >= 1")
    n, d = x_arr.shape
    mu = tr.mean(axis=0)
    cov = np.cov(tr, rowvar=False) + reg * np.eye(d)
    rng = np.random.default_rng(seed)
    values = {}

    for k in range(d + 1):
        for subset in combinations(range(d), k):
            s_idx = list(subset)
            c_idx = [j for j in range(d) if j not in subset]
            if not c_idx:
                out = np.asarray(predict(x_arr), dtype=float)
            elif not s_idx:
                draws = rng.multivariate_normal(mu, cov, size=n_samples)
                mean_pred = float(np.mean(predict(draws)))
                out = np.full(n, mean_pred, dtype=float)
            else:
                cov_ss = cov[np.ix_(s_idx, s_idx)]
                cov_cs = cov[np.ix_(c_idx, s_idx)]
                cov_cc = cov[np.ix_(c_idx, c_idx)]
                gain = cov_cs @ np.linalg.inv(cov_ss)
                cond_cov = cov_cc - gain @ cov_cs.T
                cond_cov = 0.5 * (cond_cov + cond_cov.T) + reg * np.eye(len(c_idx))
                # Conditional mean for each case: (n, len(c_idx))
                delta_s = x_arr[:, s_idx] - mu[s_idx]
                cond_mean = mu[c_idx] + delta_s @ gain.T
                if n_samples == 1:
                    filled = x_arr.copy()
                    filled[:, c_idx] = cond_mean
                    out = np.asarray(predict(filled), dtype=float)
                else:
                    eps = rng.multivariate_normal(
                        np.zeros(len(c_idx)), cond_cov, size=(n_samples, n)
                    )
                    # Evaluate all (n_samples * n, d) in one batch
                    tiled = np.broadcast_to(x_arr[None, :, :], (n_samples, n, d)).copy()
                    tiled[:, :, c_idx] = cond_mean[None, :, :] + eps
                    preds = np.asarray(predict(tiled.reshape(n_samples * n, d)), dtype=float)
                    out = preds.reshape(n_samples, n).mean(axis=0)
            if out.shape != (n,) or not np.isfinite(out).all():
                raise ValueError("predictor must return finite vector")
            values[frozenset(subset)] = out

    result = np.zeros((n, d), dtype=float)
    for i in range(d):
        for subset, value in values.items():
            if i not in subset:
                k = len(subset)
                w = factorial(k) * factorial(d - k - 1) / factorial(d)
                result[:, i] += w * (values[subset | {i}] - value)
    return result


def ranking_agreement(attrs_a, attrs_b) -> dict:
    """Compare absolute feature-attribution rankings across two explainers (H2)."""
    from scipy.stats import spearmanr

    a = np.abs(np.asarray(attrs_a, dtype=float))
    b = np.abs(np.asarray(attrs_b, dtype=float))
    if a.shape != b.shape or a.ndim != 2 or not len(a):
        raise ValueError("matching non-empty 2-D attribution matrices required")
    top1 = float(np.mean(np.argmax(a, axis=1) == np.argmax(b, axis=1)))
    corrs = []
    for row_a, row_b in zip(a, b):
        if np.std(row_a) > 0 and np.std(row_b) > 0:
            corrs.append(float(spearmanr(row_a, row_b).statistic))
    return {
        "top1_agreement": top1,
        "mean_rank_corr": float(np.mean(corrs)) if corrs else None,
    }


def local_attribution_fragility(
    predict,
    explain_fn,
    x,
    base_attrs,
    *,
    feature_scale,
    radius: float = 0.15,
    max_prob_delta: float = 0.05,
    n_neighbors: int = 6,
    seed: int = 42,
) -> dict:
    """Measure local attribution fragility conditioned on distance and small prediction change.

    Draws nearby perturbations at standardized L2 distance ``radius`` and retains only
    neighbors that preserve the predicted class and satisfy ``|p(x') - p(x)| <= max_prob_delta``.
    Reports top-1 flip rate and Spearman rank correlation separately from ``|Δp|``.
    """
    from scipy.stats import spearmanr

    x_arr = np.asarray(x, dtype=float)
    base = np.abs(np.asarray(base_attrs, dtype=float))
    scale = np.maximum(np.asarray(feature_scale, dtype=float), 1e-6)
    if x_arr.ndim != 2 or base.shape != x_arr.shape or scale.shape != (x_arr.shape[1],):
        raise ValueError("mismatched shapes for local_attribution_fragility")
    if radius <= 0 or max_prob_delta < 0 or n_neighbors < 1:
        raise ValueError("invalid fragility parameters")

    rng = np.random.default_rng(seed)
    n, d = x_arr.shape
    base_p = np.asarray(predict(x_arr), dtype=float)
    base_top1 = np.argmax(base, axis=1)

    # Generate all candidate neighbors in one vectorized batch: (n, n_neighbors, d)
    dirs = rng.normal(size=(n, n_neighbors, d))
    norms = np.linalg.norm(dirs, axis=2, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    cand = x_arr[:, None, :] + (dirs / norms) * (radius * scale[None, None, :])
    cand_flat = cand.reshape(n * n_neighbors, d)
    cand_p = np.asarray(predict(cand_flat), dtype=float).reshape(n, n_neighbors)

    matched_x = []
    matched_case_idx = []
    matched_deltas = []
    for i in range(n):
        for j in range(n_neighbors):
            delta_p = abs(float(cand_p[i, j] - base_p[i]))
            same_class = bool((cand_p[i, j] >= 0.5) == (base_p[i] >= 0.5))
            if same_class and delta_p <= max_prob_delta:
                matched_x.append(cand[i, j])
                matched_case_idx.append(i)
                matched_deltas.append(delta_p)

    if not matched_x:
        return {
            "matched_neighbors": 0,
            "top1_flip_rate": None,
            "mean_rank_corr": None,
            "mean_abs_pred_delta": None,
        }

    pert_attrs = np.abs(np.asarray(explain_fn(np.stack(matched_x, axis=0)), dtype=float))
    flips = []
    corrs = []
    for idx_m, case_i in enumerate(matched_case_idx):
        p_attr = pert_attrs[idx_m]
        b_attr = base[case_i]
        flips.append(int(np.argmax(p_attr) != base_top1[case_i]))
        if np.std(p_attr) > 0 and np.std(b_attr) > 0:
            rho = spearmanr(b_attr, p_attr).statistic
            if np.isfinite(rho):
                corrs.append(float(rho))

    return {
        "matched_neighbors": len(matched_x),
        "top1_flip_rate": float(np.mean(flips)),
        "mean_rank_corr": float(np.mean(corrs)) if corrs else None,
        "mean_abs_pred_delta": float(np.mean(matched_deltas)),
    }

