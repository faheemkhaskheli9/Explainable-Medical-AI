"""Paired frozen-model reliability and explanation audit across corruptions.

Uses the shared TinyCNN contract (matching Medical-AI-Reliability's parameter digest)
and evaluates case-by-case prediction error, validation-only temperature calibration,
and attribution stability/faithfulness on the exact same frozen model and case IDs.
Distinguishes explanation instability, model error, and calibration without pooling
into a composite trust score. Not clinical software.
"""
from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import spearmanr

from .image_data import load_binary_npz, toy_splits
from .image_explainers import integrated_gradients, perturbation_metrics
from .image_model import TinyCNN
from .reporting import array_hash, stable_hash, write_run


def _fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    z = np.asarray(val_logits, dtype=float)
    y = np.asarray(val_labels, dtype=float)

    def obj(log_t: float) -> float:
        s = z / np.exp(log_t)
        return float(np.mean(np.logaddexp(0.0, s) - y * s))

    res = minimize_scalar(obj, bounds=(-3.0, 3.0), method="bounded")
    return float(np.exp(res.x))


def _corrupt(images: np.ndarray, kind: str, seed: int) -> np.ndarray:
    if kind == "clean":
        return images.copy()
    if kind == "noise_2":
        x = images + np.random.default_rng(seed).normal(0.0, 0.09, images.shape)
    elif kind == "blur_2":
        x = gaussian_filter(images, sigma=(0.0, 1.0, 1.0))
    elif kind == "contrast_2":
        x = 0.5 + 0.55 * (images - 0.5)
    else:
        raise ValueError(f"unknown corruption: {kind}")
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def _abs_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    fa = np.abs(a).ravel()
    fb = np.abs(b).ravel()
    if np.std(fa) <= 1e-12 or np.std(fb) <= 1e-12:
        return None
    val = spearmanr(fa, fb).statistic
    return float(val) if np.isfinite(val) else None


def run_paired_audit(
    output,
    path=None,
    sha256: str | None = None,
    terms_confirmed: bool = False,
    seed: int = 41,
    *,
    data_seed: int | None = None,
    explain_n: int = 16,
    ig_steps: int = 16,
) -> list[dict]:
    """Run paired frozen-model reliability and explanation stability audit."""
    t0 = perf_counter()
    data_seed = seed if data_seed is None else data_seed
    if path is not None:
        splits, digest = load_binary_npz(path, sha256 or "", terms_confirmed=terms_confirmed)
    else:
        splits, digest = toy_splits(data_seed), None

    train, val, test = splits["train"], splits["val"], splits["test"]
    model = TinyCNN.initialize(seed).fit(train.images, train.labels, seed=seed)
    temperature = _fit_temperature(model.logits(val.images), val.labels)
    param_sha = stable_hash({
        k: array_hash(getattr(model, k)) for k in ("kernel", "bias", "head", "intercept")
    })
    baseline_val = float(train.images.mean())
    n_exp = min(int(explain_n), len(test.labels))

    conditions = ("clean", "noise_2", "blur_2", "contrast_2")
    hashes = {
        "train-images": array_hash(train.images),
        "val-images": array_hash(val.images),
        "test-images": array_hash(test.images),
    }

    # Compute clean reference predictions and maps first for case-paired comparison
    clean_imgs = test.images[:n_exp]
    clean_logits = model.logits(clean_imgs)
    clean_cal_p = expit(clean_logits / temperature)
    clean_ig: list[np.ndarray] = []
    clean_gc: list[np.ndarray] = []
    for i in range(n_exp):
        img = clean_imgs[i]
        sign = 1.0 if clean_logits[i] >= 0.0 else -1.0
        base = np.full_like(img, baseline_val)
        ig_map, _ = integrated_gradients(model, img, base, sign, ig_steps)
        clean_ig.append(ig_map)
        clean_gc.append(model.gradcam(img[None], sign)[0])

    cases = []
    rows = []
    for cond in conditions:
        x_full = _corrupt(test.images, cond, data_seed + 8)
        hashes[f"cond-{cond}"] = array_hash(x_full)
        x_sub = x_full[:n_exp]
        logits = model.logits(x_sub)
        raw_p = expit(logits)
        cal_p = expit(logits / temperature)
        y_sub = test.labels[:n_exp]

        cond_cases = []
        for i in range(n_exp):
            img = x_sub[i]
            sign = 1.0 if logits[i] >= 0.0 else -1.0
            base = np.full_like(img, baseline_val)
            ig_map, _ = integrated_gradients(model, img, base, sign, ig_steps)
            gc_map = model.gradcam(img[None], sign)[0]
            ig_pert = perturbation_metrics(model, img, base, ig_map, sign)
            gc_pert = perturbation_metrics(model, img, base, gc_map, sign)
            ig_rho = _abs_spearman(clean_ig[i], ig_map)
            gc_rho = _abs_spearman(clean_gc[i], gc_map)
            err = int((cal_p[i] >= 0.5) != bool(y_sub[i]))
            brier_i = float((cal_p[i] - float(y_sub[i])) ** 2)
            abs_dp = float(abs(cal_p[i] - clean_cal_p[i]))
            rec = {
                "condition": cond,
                "case": test.ids[i],
                "label": int(y_sub[i]),
                "raw_prob": float(raw_p[i]),
                "calibrated_prob": float(cal_p[i]),
                "abs_prob_delta_vs_clean": abs_dp,
                "brier_loss": brier_i,
                "error": err,
                "ig_deletion_drop": float(ig_pert["deletion_target_logit_drop"]),
                "gradcam_deletion_drop": float(gc_pert["deletion_target_logit_drop"]),
                "ig_spearman_vs_clean": ig_rho,
                "gradcam_spearman_vs_clean": gc_rho,
                "ig_instability_vs_clean": (1.0 - ig_rho) if ig_rho is not None else None,
            }
            cond_cases.append(rec)
            cases.append(rec)

        # Correlation between IG explanation instability and model probability delta / Brier loss
        instab = [r["ig_instability_vs_clean"] for r in cond_cases if r["ig_instability_vs_clean"] is not None]
        dp_vec = [r["abs_prob_delta_vs_clean"] for r in cond_cases if r["ig_instability_vs_clean"] is not None]
        br_vec = [r["brier_loss"] for r in cond_cases if r["ig_instability_vs_clean"] is not None]
        corr_dp = None
        if len(instab) >= 3 and np.std(instab) > 1e-12 and np.std(dp_vec) > 1e-12:
            v = spearmanr(instab, dp_vec).statistic
            corr_dp = float(v) if np.isfinite(v) else None
        corr_brier = None
        if len(instab) >= 3 and np.std(instab) > 1e-12 and np.std(br_vec) > 1e-12:
            v = spearmanr(instab, br_vec).statistic
            corr_brier = float(v) if np.isfinite(v) else None

        ig_rhos = [r["ig_spearman_vs_clean"] for r in cond_cases if r["ig_spearman_vs_clean"] is not None]
        gc_rhos = [r["gradcam_spearman_vs_clean"] for r in cond_cases if r["gradcam_spearman_vs_clean"] is not None]
        rows.append({
            "condition": cond,
            "n_cases": n_exp,
            "error_rate": float(np.mean([r["error"] for r in cond_cases])),
            "mean_brier": float(np.mean([r["brier_loss"] for r in cond_cases])),
            "mean_abs_prob_delta_vs_clean": float(np.mean([r["abs_prob_delta_vs_clean"] for r in cond_cases])),
            "mean_ig_deletion_drop": float(np.mean([r["ig_deletion_drop"] for r in cond_cases])),
            "mean_gradcam_deletion_drop": float(np.mean([r["gradcam_deletion_drop"] for r in cond_cases])),
            "mean_ig_spearman_vs_clean": float(np.mean(ig_rhos)) if ig_rhos else None,
            "mean_gradcam_spearman_vs_clean": float(np.mean(gc_rhos)) if gc_rhos else None,
            "spearman_ig_instability_vs_prob_delta": corr_dp,
            "spearman_ig_instability_vs_brier": corr_brier,
        })

    config = {
        "experiment": "paired_reliability_explanation_audit",
        "model_contract": "tiny-cnn-v1",
        "model_parameter_sha256": param_sha,
        "temperature": temperature,
        "seed": seed,
        "data_seed": data_seed,
        "explain_n": n_exp,
        "ig_steps": ig_steps,
        "data_sha256": digest,
        "conditions": list(conditions),
    }
    limitations = [
        "Paired audit on a single frozen TinyCNN; separates prediction error, calibration, and attribution stability.",
        "Explanation instability does not automatically imply model error, nor does map stability guarantee correctness.",
        "No clinical validation or patient-level grouping.",
    ]
    if path is None:
        limitations.append("Synthetic 28x28 shapes only; no real medical image cohort accessed.")
    write_run(output, config, rows, cases, hashes, perf_counter() - t0, limitations, synthetic=(path is None))
    return rows
