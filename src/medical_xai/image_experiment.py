"""Offline image explanation pilot; optional verified local binary NPZ."""
from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score

from .image_data import generate_images, load_binary_npz, toy_splits
from .image_explainers import concentration, edge_map, integrated_gradients, occlusion_map, perturbation_metrics
from .image_model import TinyCNN
from .reporting import array_hash, stable_hash, write_run


def run_image(output, path=None, sha256=None, terms_confirmed=False, seed=41, *, data_seed=None):
    start = perf_counter()
    data_seed = seed if data_seed is None else data_seed
    if path:
        splits, digest = load_binary_npz(path, sha256 or "", terms_confirmed=terms_confirmed)
        environments = {"local_test": splits["test"]}
    else:
        splits = toy_splits(data_seed)
        digest = None
        environments = {"toy_test": splits["test"],
                        "toy_shortcut_shift": generate_images(80, data_seed + 3, "shift", shortcut_sign=-1)}
    train = splits["train"]
    model = TinyCNN.initialize(seed).fit(train.images, train.labels, seed=seed)
    random_model = TinyCNN.initialize(seed + 99)
    reference_mean = float(train.images.mean())
    config = {"experiment": "x03_x04_image_pilot", "seed": seed, "data_seed": data_seed, "epochs": 12,
              "explain_n": 12, "ig_steps": 24, "pixel_fraction": .2,
              "baseline": ["zero", "train_mean"], "data_sha256": digest,
              "model_contract": "tiny-cnn-v1", "grouping": "synthetic" if not path else "unknown"}
    config["model_parameter_sha256"] = stable_hash({
        key: array_hash(getattr(model, key)) for key in ("kernel", "bias", "head", "intercept")
    })
    config["split_sizes"] = {role: len(split.labels) for role, split in splits.items()}
    hashes = {role + "-images": array_hash(s.images) for role, s in splits.items()}
    hashes.update({role + "-labels": array_hash(s.labels) for role, s in splits.items()})
    rows, cases = [], []
    saved_maps = {}
    rng = np.random.default_rng(data_seed + 10)
    for environment, split in environments.items():
        probs = model.predict(split.images)
        hashes[environment + "-images"] = array_hash(split.images)
        hashes[environment + "-labels"] = array_hash(split.labels)
        auc = float(roc_auc_score(split.labels, probs)) if len(np.unique(split.labels)) == 2 else None
        n_exp = min(config["explain_n"], len(probs))
        env_targets = []
        env_cases = []
        env_method_maps = {}
        for i in range(n_exp):
            image = split.images[i]
            target = 1 if probs[i] >= .5 else 0
            env_targets.append(target)
            env_cases.append(str(split.ids[i]))
            sign = 1. if target == 1 else -1.
            random_map = rng.normal(size=image.shape)
            for baseline_name, value in [("zero", 0.), ("train_mean", reference_mean)]:
                baseline = np.full_like(image, value)
                ig, residual = integrated_gradients(model, image, baseline, sign, config["ig_steps"])
                attrs = {
                    "integrated_gradients": ig, "gradcam": model.gradcam(image[None], sign)[0],
                    "occlusion": occlusion_map(model, image, baseline, sign),
                    "edge_control": edge_map(image), "random_control": random_map,
                    "random_parameter_gradcam": random_model.gradcam(image[None], sign)[0],
                }
                for method, attr in attrs.items():
                    env_method_maps.setdefault((baseline_name, method), []).append(
                        np.asarray(attr, dtype=np.float32)
                    )
                    entry = {"environment": environment, "case": split.ids[i],
                             "target_class": target, "label": int(split.labels[i]),
                             "prediction": float(probs[i]), "method": method, "baseline": baseline_name,
                             "ig_completeness_abs_error": residual if method == "integrated_gradients" else None,
                             **perturbation_metrics(model, image, baseline, attr, sign)}
                    if split.signal_masks is not None:
                        entry["synthetic_signal_concentration"] = concentration(attr, split.signal_masks[i])
                        entry["synthetic_shortcut_concentration"] = concentration(attr, split.shortcut_masks[i])
                    cases.append(entry)
        saved_maps[f"targets__{environment}"] = np.asarray(env_targets, dtype=np.int32)
        saved_maps[f"cases__{environment}"] = np.asarray(env_cases)
        for (baseline_name, method), maps_list in env_method_maps.items():
            saved_maps[f"map__{environment}__{baseline_name}__{method}"] = np.stack(maps_list, axis=0)
        for baseline in config["baseline"]:
            for method in sorted({c["method"] for c in cases}):
                c = [r for r in cases if r["environment"] == environment
                     and r["method"] == method and r["baseline"] == baseline]
                rows.append({"environment": environment, "baseline": baseline, "method": method,
                             "n_predictions": len(probs), "n_explained": len(c), "auroc": auc,
                             "mean_deletion_logit_drop": float(np.mean([r["deletion_target_logit_drop"] for r in c])),
                             "mean_insertion_logit_gain": float(np.mean([r["insertion_target_logit_gain"] for r in c])),
                             **{f"mean_{key}": float(np.mean([r[key] for r in c if r.get(key) is not None]))
                                if any(r.get(key) is not None for r in c) else None
                                for key in ("ig_completeness_abs_error", "synthetic_signal_concentration",
                                            "synthetic_shortcut_concentration")}})
    write_run(output, config, rows, cases, hashes, perf_counter() - start, [
        "Single small NumPy CNN and one seed; no clinical utility evidence.",
        "Two declared constant replacement baselines; replacement may be off-manifold.",
        "Grad-CAM is class-specific and uses the model's predicted class fixed before perturbation.",
        "Synthetic signal localization differs from model faithfulness. No patient-level metadata.",
        "No medical dataset accessed." if not path else "Local data experiment; patient grouping unverified.",
    ], synthetic=not bool(path))
    model.save(output / "tiny_cnn.npz")
    np.savez_compressed(output / "attributions.npz", **saved_maps)
    return rows
