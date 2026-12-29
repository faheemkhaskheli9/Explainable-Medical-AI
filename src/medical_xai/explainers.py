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
