"""Synthetic binary classification with controllable proxy and shortcut."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

FEATURES = ("signal_a", "signal_b", "proxy_a", "distractor", "shortcut", "immutable")


@dataclass(frozen=True)
class Cohort:
    x: np.ndarray
    y: np.ndarray
    ids: tuple[str, ...]


def generator_probability(x):
    """Known generator uses two signals and their interaction, not proxies."""
    return expit(1.7 * x[:, 0] - x[:, 1] + .75 * x[:, 0] * x[:, 1])


def generate(n: int, seed: int, role: str, shortcut_sign=1., proxy_corr=.85):
    if n < 2 or not -1 <= proxy_corr <= 1:
        raise ValueError("invalid size or correlation")
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, len(FEATURES)))
    y = (rng.random(n) < generator_probability(x)).astype(int)
    x[:, 2] = proxy_corr * x[:, 0] + np.sqrt(1 - proxy_corr**2) * x[:, 2]
    # Deliberate post-outcome shortcut in a synthetic stress test, never a clinical feature.
    x[:, 4] = shortcut_sign * (2 * y - 1) + .8 * x[:, 4]
    x[:, 5] = (x[:, 5] > 0).astype(float)
    return Cohort(x, y, tuple(f"{role}-{i:05d}" for i in range(n)))


def verify_disjoint(*cohorts):
    seen = set()
    for c in cohorts:
        if len(c.ids) != len(c.x) or len(c.y) != len(c.x) or len(set(c.ids)) != len(c.ids):
            raise ValueError("invalid or duplicate identifiers")
        if seen.intersection(c.ids):
            raise ValueError("split overlap")
        seen.update(c.ids)
