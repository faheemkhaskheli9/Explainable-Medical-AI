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

