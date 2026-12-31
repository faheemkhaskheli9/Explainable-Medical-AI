"""Counterfactual specification, independent validator, and matched-budget search.

All constraints (feature ranges, scaling, and observed proxy-signal dependency) are fit
strictly on training data. Observed dependencies are statistical constraints, not causal
treatment effects. Every candidate is judged by ``validate_counterfactual`` independently
of the optimizer that produced it.
"""
from dataclasses import dataclass

import numpy as np

from .data import FEATURES

DEFAULT_IMMUTABLE = (4, 5)  # shortcut (post-outcome non-actionable) and immutable


@dataclass(frozen=True)
class LinearDependency:
    """Observed linear relationship target ~= intercept + slope * source."""
    source_idx: int
    target_idx: int
    slope: float
    intercept: float
    residual_tol: float


@dataclass(frozen=True)
class CounterfactualSpec:
    immutable_indices: tuple[int, ...]
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    feature_stds: np.ndarray
    dependencies: tuple[LinearDependency, ...]
    decision_threshold: float = 0.5
    immutable_tol: float = 1e-9

    @classmethod
    def fit(
        cls,
        train_x: np.ndarray,
        *,
        immutable_indices: tuple[int, ...] = DEFAULT_IMMUTABLE,
        dependency_pairs: tuple[tuple[int, int], ...] = ((0, 2),),
        residual_quantile: float = 0.95,
        decision_threshold: float = 0.5,
    ) -> "CounterfactualSpec":
        x = np.asarray(train_x, dtype=float)
        if x.ndim != 2 or x.shape[0] < 5:
            raise ValueError("training matrix with at least 5 rows required")
        if not np.isfinite(x).all():
            raise ValueError("training matrix must be finite")
        stds = x.std(axis=0)
        stds = np.where(stds > 1e-8, stds, 1.0)
        deps = []
        for src, tgt in dependency_pairs:
            s_col, t_col = x[:, src], x[:, tgt]
            var = float(np.var(s_col))
            slope = float(np.cov(s_col, t_col, ddof=0)[0, 1] / var) if var > 1e-12 else 0.0
            intercept = float(t_col.mean() - slope * s_col.mean())
            residuals = np.abs(t_col - (intercept + slope * s_col))
            tol = float(np.quantile(residuals, residual_quantile))
            deps.append(LinearDependency(src, tgt, slope, intercept, tol))
        return cls(
            immutable_indices=tuple(sorted(set(immutable_indices))),
            lower_bounds=x.min(axis=0).astype(float),
            upper_bounds=x.max(axis=0).astype(float),
            feature_stds=stds.astype(float),
            dependencies=tuple(deps),
            decision_threshold=float(decision_threshold),
        )


@dataclass(frozen=True)
class ValidationResult:
    outcome_valid: bool
    immutable_ok: bool
    range_ok: bool
    dependency_ok: bool
    feasible: bool
    valid_and_feasible: bool
    predicted_probability: float
    l1_distance: float
    l2_distance: float
    normalized_l2: float
    sparsity: int
    violations: tuple[str, ...]


@dataclass(frozen=True)
class SearchResult:
    method: str
    candidate: np.ndarray | None
    evaluations: int
    budget: int
    validation: ValidationResult | None


def normalized_l2(x0: np.ndarray, candidate: np.ndarray, stds: np.ndarray) -> float:
    diff = (candidate - x0) / stds
    return float(np.sqrt(np.mean(diff * diff)))


def validate_counterfactual(
    x0: np.ndarray,
    candidate: np.ndarray,
    target_class: int,
    predict_fn,
    spec: CounterfactualSpec,
) -> ValidationResult:
    """Validate a candidate independently of the search algorithm."""
    x0_arr = np.asarray(x0, dtype=float)
    cand = np.asarray(candidate, dtype=float)
    if cand.shape != x0_arr.shape or x0_arr.ndim != 1:
        raise ValueError("x0 and candidate must be 1-D arrays of equal length")
    if target_class not in (0, 1):
        raise ValueError("target_class must be 0 or 1")

    finite = bool(np.isfinite(cand).all())
    violations: list[str] = []
    if not finite:
        return ValidationResult(
            outcome_valid=False,
            immutable_ok=False,
            range_ok=False,
            dependency_ok=False,
            feasible=False,
            valid_and_feasible=False,
            predicted_probability=float("nan"),
            l1_distance=float("inf"),
            l2_distance=float("inf"),
            normalized_l2=float("inf"),
            sparsity=len(x0_arr),
            violations=("non_finite",),
        )

    prob = float(predict_fn(cand[None, :])[0])
    pred_class = 1 if prob >= spec.decision_threshold else 0
    outcome_valid = pred_class == target_class
    if not outcome_valid:
        violations.append("outcome_not_flipped")

    immutable_ok = True
    for idx in spec.immutable_indices:
        if abs(cand[idx] - x0_arr[idx]) > spec.immutable_tol:
            immutable_ok = False
            name = FEATURES[idx] if idx < len(FEATURES) else f"f{idx}"
            violations.append(f"immutable:{name}")

    range_ok = bool(
        np.all(cand >= spec.lower_bounds - 1e-9) and np.all(cand <= spec.upper_bounds + 1e-9)
    )
    if not range_ok:
        violations.append("out_of_range")

    dependency_ok = True
    for dep in spec.dependencies:
        expected = dep.intercept + dep.slope * cand[dep.source_idx]
        if abs(cand[dep.target_idx] - expected) > dep.residual_tol + 1e-9:
            dependency_ok = False
            violations.append(f"dependency:{dep.source_idx}->{dep.target_idx}")

    diff = cand - x0_arr
    feasible = immutable_ok and range_ok and dependency_ok
    return ValidationResult(
        outcome_valid=outcome_valid,
        immutable_ok=immutable_ok,
        range_ok=range_ok,
        dependency_ok=dependency_ok,
        feasible=feasible,
        valid_and_feasible=outcome_valid and feasible,
        predicted_probability=prob,
        l1_distance=float(np.abs(diff).sum()),
        l2_distance=float(np.linalg.norm(diff)),
        normalized_l2=normalized_l2(x0_arr, cand, spec.feature_stds),
        sparsity=int(np.sum(np.abs(diff) > 1e-6)),
        violations=tuple(violations),
    )


def _is_target(prob: float, target_class: int, threshold: float) -> bool:
    return (prob >= threshold) if target_class == 1 else (prob < threshold)


def nearest_valid_search(
    x0: np.ndarray,
    target_class: int,
    predict_fn,
    reference_x: np.ndarray,
    spec: CounterfactualSpec,
    *,
    budget: int = 200,
) -> SearchResult:
    """Find the closest reference training point that flips the prediction within budget."""
    if budget < 1:
        raise ValueError("budget must be >= 1")
    ref = np.asarray(reference_x, dtype=float)
    dists = np.sqrt(np.mean(((ref - x0) / spec.feature_stds) ** 2, axis=1))
    order = np.argsort(dists, kind="stable")[:budget]
    batch = ref[order]
    probs = np.asarray(predict_fn(batch), dtype=float)
    evals = len(batch)
    for idx, prob in enumerate(probs):
        if _is_target(float(prob), target_class, spec.decision_threshold):
            cand = batch[idx].copy()
            val = validate_counterfactual(x0, cand, target_class, predict_fn, spec)
            return SearchResult("nearest_valid", cand, evals, budget, val)
    return SearchResult("nearest_valid", None, evals, budget, None)


def _project_constrained(x0: np.ndarray, cand: np.ndarray, spec: CounterfactualSpec) -> np.ndarray:
    """Project a candidate onto immutable, range, and linear dependency constraints."""
    out = np.asarray(cand, dtype=float).copy()
    for idx in spec.immutable_indices:
        out[idx] = x0[idx]
    out = np.clip(out, spec.lower_bounds, spec.upper_bounds)
    for dep in spec.dependencies:
        expected = dep.intercept + dep.slope * out[dep.source_idx]
        low = max(float(spec.lower_bounds[dep.target_idx]), expected - dep.residual_tol)
        high = min(float(spec.upper_bounds[dep.target_idx]), expected + dep.residual_tol)
        if low <= high:
            out[dep.target_idx] = float(np.clip(out[dep.target_idx], low, high))
        else:
            out[dep.target_idx] = float(
                np.clip(expected, spec.lower_bounds[dep.target_idx], spec.upper_bounds[dep.target_idx])
            )
    for idx in spec.immutable_indices:
        out[idx] = x0[idx]
    return out


def _budgeted_search(
    method_name: str,
    x0: np.ndarray,
    target_class: int,
    predict_fn,
    spec: CounterfactualSpec,
    *,
    constrained: bool,
    budget: int = 200,
    seed: int = 42,
) -> SearchResult:
    """Derivative-free minimal-change search under a strict model-evaluation budget."""
    if budget < 2:
        raise ValueError("budget must be >= 2")
    rng = np.random.default_rng(seed)
    d = len(x0)
    stds = spec.feature_stds
    mutable = [i for i in range(d) if (not constrained) or (i not in spec.immutable_indices)]
    if not mutable:
        return SearchResult(method_name, None, 0, budget, None)

    best_cand = None
    best_dist = float("inf")
    evals = 0

    # Phase 1: multi-scale exploration around x0 (75% of budget)
    explore_budget = max(1, int(budget * 0.75))
    scales = (0.25, 0.5, 1.0, 2.0, 3.5)
    batch_size = max(1, explore_budget // len(scales))
    for scale in scales:
        remaining = explore_budget - evals
        if remaining <= 0:
            break
        k = min(batch_size, remaining)
        proposals = np.broadcast_to(x0, (k, d)).copy()
        noise = rng.normal(0.0, scale, size=(k, len(mutable))) * stds[mutable]
        proposals[:, mutable] += noise
        if constrained:
            for i in range(k):
                proposals[i] = _project_constrained(x0, proposals[i], spec)
        probs = np.asarray(predict_fn(proposals), dtype=float)
        evals += k
        for i, prob in enumerate(probs):
            if _is_target(float(prob), target_class, spec.decision_threshold):
                dist = normalized_l2(x0, proposals[i], stds)
                if dist < best_dist:
                    best_dist = dist
                    best_cand = proposals[i].copy()

    # Phase 2: line-search shrinkage toward x0 + local refinement within remaining budget
    if best_cand is not None and evals < budget:
        lo, hi = 0.0, 1.0
        shrink_steps = min(8, budget - evals)
        for _ in range(shrink_steps):
            mid = 0.5 * (lo + hi)
            cand = x0 + mid * (best_cand - x0)
            if constrained:
                cand = _project_constrained(x0, cand, spec)
            prob = float(predict_fn(cand[None, :])[0])
            evals += 1
            if _is_target(prob, target_class, spec.decision_threshold):
                hi = mid
                dist = normalized_l2(x0, cand, stds)
                if dist < best_dist:
                    best_dist = dist
                    best_cand = cand.copy()
            else:
                lo = mid

    if best_cand is not None and evals < budget:
        rem = budget - evals
        proposals = np.broadcast_to(best_cand, (rem, d)).copy()
        step_scale = max(0.05, best_dist * 0.25)
        proposals[:, mutable] += rng.normal(0.0, step_scale, size=(rem, len(mutable))) * stds[mutable]
        if constrained:
            for i in range(rem):
                proposals[i] = _project_constrained(x0, proposals[i], spec)
        probs = np.asarray(predict_fn(proposals), dtype=float)
        evals += rem
        for i, prob in enumerate(probs):
            if _is_target(float(prob), target_class, spec.decision_threshold):
                dist = normalized_l2(x0, proposals[i], stds)
                if dist < best_dist:
                    best_dist = dist
                    best_cand = proposals[i].copy()

    validation = (
        validate_counterfactual(x0, best_cand, target_class, predict_fn, spec)
        if best_cand is not None
        else None
    )
    return SearchResult(method_name, best_cand, evals, budget, validation)


def unconstrained_search(
    x0: np.ndarray,
    target_class: int,
    predict_fn,
    spec: CounterfactualSpec,
    *,
    budget: int = 200,
    seed: int = 42,
) -> SearchResult:
    """Minimal-change search ignoring immutability, range, and dependency constraints."""
    return _budgeted_search(
        "unconstrained", x0, target_class, predict_fn, spec,
        constrained=False, budget=budget, seed=seed,
    )


def constrained_search(
    x0: np.ndarray,
    target_class: int,
    predict_fn,
    spec: CounterfactualSpec,
    *,
    budget: int = 200,
    seed: int = 42,
) -> SearchResult:
    """Constraint-aware search respecting immutable features, training ranges, and dependencies."""
    return _budgeted_search(
        "constrained", x0, target_class, predict_fn, spec,
        constrained=True, budget=budget, seed=seed,
    )
