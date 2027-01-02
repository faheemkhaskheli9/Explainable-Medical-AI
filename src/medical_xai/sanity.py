"""Adebayo et al. (2018) model-parameter and data-label randomization sanity checks.

Compares saliency maps from a trained TinyCNN against:
  1. ``param_randomization``: freshly initialized random-weight TinyCNN
  2. ``label_randomization``: TinyCNN trained on randomly permuted training labels

An explanation that stays highly correlated with the trained model's map under
random weights or random labels (e.g., ``edge_control``) is insensitive to the
learned model/data relationship and fails the sanity check. Not clinical software.
"""
from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.stats import spearmanr

from .image_data import load_binary_npz, toy_splits
from .image_explainers import edge_map, integrated_gradients, occlusion_map
from .image_model import TinyCNN
from .reporting import array_hash, stable_hash, write_run


def _abs_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    fa = np.abs(a).ravel()
    fb = np.abs(b).ravel()
    if np.std(fa) <= 1e-12 or np.std(fb) <= 1e-12:
        return None
    val = spearmanr(fa, fb).statistic
    return float(val) if np.isfinite(val) else None


def _abs_cosine(a: np.ndarray, b: np.ndarray) -> float | None:
    fa = np.abs(a).ravel()
    fb = np.abs(b).ravel()
    denom = float(np.linalg.norm(fa) * np.linalg.norm(fb))
    if denom <= 1e-12:
        return None
    return float(np.dot(fa, fb) / denom)


def _explain_all(model: TinyCNN, image: np.ndarray, baseline: np.ndarray, sign: float, ig_steps: int) -> dict[str, np.ndarray]:
    ig, _ = integrated_gradients(model, image, baseline, sign, ig_steps)
    return {
        "integrated_gradients": ig,
        "gradcam": model.gradcam(image[None], sign)[0],
        "occlusion": occlusion_map(model, image, baseline, sign),
        "edge_control": edge_map(image),
    }


def run_sanity_checks(
    output,
    path=None,
    sha256: str | None = None,
    terms_confirmed: bool = False,
    seed: int = 41,
    *,
    data_seed: int | None = None,
    explain_n: int = 12,
    ig_steps: int = 16,
    sensitivity_threshold: float = 0.70,
) -> list[dict]:
    """Run parameter-randomization and label-randomization sanity checks on TinyCNN."""
    t0 = perf_counter()
    data_seed = seed if data_seed is None else data_seed
    if path is not None:
        splits, digest = load_binary_npz(path, sha256 or "", terms_confirmed=terms_confirmed)
    else:
        splits, digest = toy_splits(data_seed), None

    train, test = splits["train"], splits["test"]
    trained = TinyCNN.initialize(seed).fit(train.images, train.labels, seed=seed)
    random_param = TinyCNN.initialize(seed + 99)
    rng = np.random.default_rng(seed + 199)
    permuted_y = rng.permutation(train.labels)
    random_label = TinyCNN.initialize(seed).fit(train.images, permuted_y, seed=seed + 1)

    baseline_val = float(train.images.mean())
    n_exp = min(int(explain_n), len(test.labels))
    trained_probs = trained.predict(test.images[:n_exp])
    methods = ("integrated_gradients", "gradcam", "occlusion", "edge_control")
    checks = (("param_randomization", random_param), ("label_randomization", random_label))

    cases = []
    for i in range(n_exp):
        img = test.images[i]
        base = np.full_like(img, baseline_val)
        sign = 1.0 if trained_probs[i] >= 0.5 else -1.0
        ref_maps = _explain_all(trained, img, base, sign, ig_steps)
        for check_name, alt_model in checks:
            alt_maps = _explain_all(alt_model, img, base, sign, ig_steps)
            for method in methods:
                rho = _abs_spearman(ref_maps[method], alt_maps[method])
                cos = _abs_cosine(ref_maps[method], alt_maps[method])
                cases.append({
                    "condition": check_name,
                    "method": method,
                    "case": test.ids[i],
                    "label": int(test.labels[i]),
                    "trained_prob": float(trained_probs[i]),
                    "abs_spearman_vs_trained": rho,
                    "abs_cosine_vs_trained": cos,
                })

    rows = []
    for check_name, _ in checks:
        for method in methods:
            sub = [c for c in cases if c["condition"] == check_name and c["method"] == method]
            rhos = [c["abs_spearman_vs_trained"] for c in sub if c["abs_spearman_vs_trained"] is not None]
            coss = [c["abs_cosine_vs_trained"] for c in sub if c["abs_cosine_vs_trained"] is not None]
            mean_rho = float(np.mean(rhos)) if rhos else None
            mean_cos = float(np.mean(coss)) if coss else None
            # Passing sanity check means saliency is NOT nearly invariant to random weights/labels.
            passes = bool(mean_rho is not None and mean_rho < sensitivity_threshold)
            rows.append({
                "condition": check_name,
                "method": method,
                "n_cases": len(sub),
                "n_valid_spearman": len(rhos),
                "mean_abs_spearman_vs_trained": mean_rho,
                "mean_abs_cosine_vs_trained": mean_cos,
                "sensitivity_threshold": float(sensitivity_threshold),
                "passes_sanity_sensitivity": passes,
                "status": "pass" if passes else "fail",
            })

    hashes = {
        "train-images": array_hash(train.images),
        "train-labels": array_hash(train.labels),
        "permuted-labels": array_hash(permuted_y),
        "test-images": array_hash(test.images[:n_exp]),
    }
    config = {
        "experiment": "adebayo_sanity_checks",
        "model_contract": "tiny-cnn-v1",
        "trained_model_sha256": stable_hash({
            k: array_hash(getattr(trained, k)) for k in ("kernel", "bias", "head", "intercept")
        }),
        "seed": seed,
        "data_seed": data_seed,
        "explain_n": n_exp,
        "ig_steps": ig_steps,
        "sensitivity_threshold": sensitivity_threshold,
        "data_sha256": digest,
    }
    limitations = [
        "Passing parameter/label randomization sanity checks is necessary but not sufficient for explanation faithfulness.",
        "Single small TinyCNN architecture; deeper models may exhibit different layer-wise randomization behavior.",
        "No clinical validation or human-subject comprehension evidence.",
    ]
    if path is None:
        limitations.append("Synthetic 28x28 shapes only; no real medical image cohort accessed.")
    write_run(output, config, rows, cases, hashes, perf_counter() - t0, limitations, synthetic=(path is None))
    return rows
