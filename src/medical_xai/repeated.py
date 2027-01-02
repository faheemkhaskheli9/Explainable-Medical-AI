"""Fixed-data repeatability study; seed variability is not a population CI."""
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .reporting import write_csv

DEFAULT_SEEDS = (41, 42, 43)


def _top_k_jaccard(a: np.ndarray, b: np.ndarray, fraction: float = 0.2) -> float:
    fa = np.abs(a).ravel()
    fb = np.abs(b).ravel()
    k = max(1, int(round(fraction * len(fa))))
    top_a = set(np.argsort(-fa, kind="stable")[:k].tolist())
    top_b = set(np.argsort(-fb, kind="stable")[:k].tolist())
    union = len(top_a | top_b)
    return float(len(top_a & top_b) / union) if union else 1.0


def _abs_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    fa = np.abs(a).ravel()
    fb = np.abs(b).ravel()
    if np.all(fa == fa[0]) or np.all(fb == fb[0]):
        return None
    rho = spearmanr(fa, fb).statistic
    return float(rho) if np.isfinite(rho) else None


def compute_map_rank_agreement(child_dirs: dict[int, Path], *, top_fraction: float = 0.2) -> list[dict]:
    """Compute cross-seed attribution-map rank agreement across seed pairs (all and prediction-matched)."""
    if len(child_dirs) < 2:
        return []
    if not all((d / "attributions.npz").exists() for d in child_dirs.values()):
        return []

    loaded = {}
    for seed, d in sorted(child_dirs.items()):
        with np.load(d / "attributions.npz", allow_pickle=False) as data:
            loaded[seed] = {k: data[k] for k in data.files}

    seeds = sorted(loaded.keys())
    map_keys = sorted(k for k in loaded[seeds[0]] if k.startswith("map__"))
    rows = []
    for key in map_keys:
        _, environment, baseline, method = key.split("__", 3)
        target_key = f"targets__{environment}"
        spearman_all, spearman_same = [], []
        jaccard_all, jaccard_same = [], []
        n_pairs, n_same = 0, 0
        for s1, s2 in combinations(seeds, 2):
            m1, m2 = loaded[s1][key], loaded[s2][key]
            t1, t2 = loaded[s1][target_key], loaded[s2][target_key]
            if m1.shape != m2.shape:
                raise ValueError(f"attribution map shape mismatch across seeds for {key}")
            for i in range(len(m1)):
                n_pairs += 1
                same_pred = bool(t1[i] == t2[i])
                rho = _abs_spearman(m1[i], m2[i])
                jac = _top_k_jaccard(m1[i], m2[i], fraction=top_fraction)
                if rho is not None:
                    spearman_all.append(rho)
                jaccard_all.append(jac)
                if same_pred:
                    n_same += 1
                    if rho is not None:
                        spearman_same.append(rho)
                    jaccard_same.append(jac)
        rows.append({
            "environment": environment,
            "baseline": baseline,
            "method": method,
            "n_seed_pairs": len(seeds) * (len(seeds) - 1) // 2,
            "n_case_pairs": n_pairs,
            "n_same_pred_pairs": n_same,
            "prediction_agreement_rate": float(n_same / n_pairs) if n_pairs else None,
            "mean_abs_spearman_all": float(np.mean(spearman_all)) if spearman_all else None,
            "mean_abs_spearman_same_pred": float(np.mean(spearman_same)) if spearman_same else None,
            "mean_top20_jaccard_all": float(np.mean(jaccard_all)) if jaccard_all else None,
            "mean_top20_jaccard_same_pred": float(np.mean(jaccard_same)) if jaccard_same else None,
        })
    return rows


def summarize(runs, group_keys, metric_keys, comparator=None):
    """Return descriptive statistics over seeds; require matching condition grids."""
    if len(runs) < 2:
        raise ValueError("at least two distinct training seeds required")
    grids = {}
    for seed, rows in runs.items():
        grid = {tuple(row[k] for k in group_keys): row for row in rows}
        if not grid or len(grid) != len(rows):
            raise ValueError("empty or duplicate condition grid")
        if grids and set(grid) != set(next(iter(grids.values()))):
            raise ValueError("condition grid differs across seeds")
        grids[seed] = grid

    def stats(condition, metric, values, contrast):
        valid = np.asarray([x for x in values if x is not None], dtype=float)
        if not np.isfinite(valid).all():
            raise ValueError("nonfinite metric")
        return {
            **dict(zip(group_keys, condition)), "metric": metric, "contrast": contrast,
            "n_seeds": len(runs), "n_valid": len(valid),
            "mean": float(valid.mean()) if len(valid) else None,
            "sample_sd": float(valid.std(ddof=1)) if len(valid) > 1 else None,
            "min": float(valid.min()) if len(valid) else None,
            "max": float(valid.max()) if len(valid) else None,
        }

    output = []
    for condition in next(iter(grids.values())):
        for metric in metric_keys:
            values = [grid[condition][metric] for grid in grids.values()]
            output.append(stats(condition, metric, values, "none"))
            if comparator is not None:
                index, reference = comparator
                if condition[index] == reference:
                    continue
                ref = list(condition)
                ref[index] = reference
                ref = tuple(ref)
                if ref not in next(iter(grids.values())):
                    raise ValueError("missing matched comparator")
                diffs = [
                    None if grid[condition][metric] is None or grid[ref][metric] is None
                    else grid[condition][metric] - grid[ref][metric]
                    for grid in grids.values()
                ]
                output.append(stats(condition, metric, diffs, f"minus_{reference}"))
    return output


def run_repeated(output, runner, *, seeds=DEFAULT_SEEDS, data_seed=41,
                 group_keys, metric_keys, comparator=None,
                 synthetic=True, runner_kwargs=None):
    """Run fixed-data repeatability across seeds; preserve child reports and exact input hashes."""
    seeds = tuple(seeds)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("at least two distinct training seeds required")
    if any(not isinstance(s, int) or s < 0 for s in (*seeds, data_seed)):
        raise ValueError("seeds must be nonnegative integers")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    runs, child_dirs, manifest_hashes, fixed_hashes = {}, {}, {}, None
    extra = dict(runner_kwargs or {})
    for seed in seeds:
        child = output / f"seed-{seed}"
        child_dirs[seed] = child
        runs[seed] = runner(child, seed=seed, data_seed=data_seed, **extra)
        raw = (child / "run.json").read_bytes()
        manifest = json.loads(raw)
        hashes = manifest["input_hashes"]
        if fixed_hashes is None:
            fixed_hashes = hashes
        elif hashes != fixed_hashes:
            raise ValueError("input hashes changed across training seeds")
        manifest_hashes[str(seed)] = hashlib.sha256(raw).hexdigest()
    summary = summarize(runs, group_keys, metric_keys, comparator)
    write_csv(output / "seed_metrics.csv", [
        {"training_seed": seed, **row} for seed, rows in runs.items() for row in rows
    ])
    write_csv(output / "summary.csv", summary)
    map_agreement = compute_map_rank_agreement(child_dirs)
    if map_agreement:
        write_csv(output / "map_agreement.csv", map_agreement)
    limitations = (
        ["Fixed synthetic cases across seeds; SD is not a population CI.",
         "Contrasts are condition-matched within each seed.",
         "No clinical dataset or external validation."]
        if synthetic else
        ["Fixed local cases across training seeds; SD is not a population CI.",
         "Contrasts are condition-matched within each seed.",
         "Local dataset repeatability pilot; patient grouping unverified and not clinical validation."]
    )
    payload = {
        "status": "completed_synthetic_repeatability_pilot" if synthetic else "completed_local_repeatability_pilot",
        "clinical_validation": False, "training_seeds": seeds, "data_seed": data_seed,
        "input_hashes": fixed_hashes, "child_manifest_sha256": manifest_hashes,
        "group_keys": group_keys, "metric_keys": metric_keys, "comparator": comparator,
        "summary_rows": len(summary),
        "limitations": limitations,
    }
    if map_agreement:
        payload["map_agreement_rows"] = len(map_agreement)
    (output / "repeat.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary
