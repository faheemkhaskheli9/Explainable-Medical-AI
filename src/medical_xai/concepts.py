"""TCAV-style Concept Activation Vector (CAV) and shortcut-concept sensitivity audit.

Measures linear concept alignment on quadrant-pooled convolutional activations of
``TinyCNN`` for:
  1. ``signal_shape``: central shape concept (circle vs. horizontal bar, neutral corner)
  2. ``shortcut_corner``: top-left corner marker concept (bright vs. absent, neutral center)
  3. ``random_concept``: multi-seed random-label CAV negative control (10 seeds)

Reports held-out CAV accuracy/AUROC separately from directional TCAV sensitivity and
cosine alignment, explicitly flagging weak CAVs (held-out AUROC < 0.70) as invalid.
Research software only; concept alignment is not causal or clinical proof.
"""
from __future__ import annotations

from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .image_data import generate_images, toy_splits
from .image_model import TinyCNN
from .reporting import array_hash, stable_hash, write_run


def quadrant_activations(model: TinyCNN, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return 2x2 quadrant-pooled ReLU activations and per-image logit gradients w.r.t. pre-ReLU quadrants.

    Each 26x26xF feature map is split at (13, 13) into four 13x13xF quadrants and
    averaged, giving a (N, 4*F) representation that preserves coarse spatial locality
    (e.g., top-left corner shortcut vs. central shape).
    """
    _, z, features, _, _ = model._forward(images)
    n, h, w, f = features.shape
    mh, mw = h // 2, w // 2
    # Exact gradient of positive-class logit wrt pre-ReLU z: (z > 0) * head / (H * W)
    dz = (z > 0.0) * model.head[None, None, None, :] / float(h * w)
    act_parts = []
    grad_parts = []
    for r0, r1 in ((0, mh), (mh, h)):
        for c0, c1 in ((0, mw), (mw, w)):
            act_parts.append(features[:, r0:r1, c0:c1, :].mean(axis=(1, 2)))
            grad_parts.append(dz[:, r0:r1, c0:c1, :].sum(axis=(1, 2)))
    return np.concatenate(act_parts, axis=1), np.concatenate(grad_parts, axis=1)


def _generate_concept_bank(n: int, seed: int, concept: str) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic positive/negative concept examples with the non-target factor neutralized."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.12, 0.035, (n, 28, 28))
    y = rng.permutation(np.arange(n) % 2)
    yy, xx = np.indices((28, 28))
    if concept == "signal_shape":
        for i, label in enumerate(y):
            cy, cx = rng.integers(12, 17, size=2)
            if label:
                mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= 25
            else:
                mask = (np.abs(yy - cy) <= 1) & (np.abs(xx - cx) <= 5)
            x[i, mask] += 0.6
            # Neutral constant corner so shortcut does not confound signal concept
            x[i, 1:5, 1:5] += 0.4
    elif concept == "shortcut_corner":
        for i, label in enumerate(y):
            # Neutral random central shape independent of corner label
            cy, cx = rng.integers(12, 17, size=2)
            if rng.random() < 0.5:
                mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= 25
            else:
                mask = (np.abs(yy - cy) <= 1) & (np.abs(xx - cx) <= 5)
            x[i, mask] += 0.6
            if label == 1:
                x[i, 1:5, 1:5] += 0.8
    elif concept == "random_concept":
        for i in range(n):
            cy, cx = rng.integers(12, 17, size=2)
            if rng.random() < 0.5:
                mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= 25
            else:
                mask = (np.abs(yy - cy) <= 1) & (np.abs(xx - cx) <= 5)
            x[i, mask] += 0.6
            if rng.random() < 0.5:
                x[i, 1:5, 1:5] += 0.8
    else:
        raise ValueError(f"unknown concept: {concept}")
    return np.clip(x, 0.0, 1.0).astype(np.float32), y.astype(int)


def fit_cav(
    activations_train: np.ndarray,
    labels_train: np.ndarray,
    activations_val: np.ndarray,
    labels_val: np.ndarray,
    *,
    seed: int = 41,
) -> tuple[np.ndarray, float, float]:
    """Fit a linear CAV and return (unit_vector, held_out_accuracy, held_out_auroc)."""
    clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
    clf.fit(activations_train, labels_train)
    probs = clf.predict_proba(activations_val)[:, 1]
    acc = float(np.mean((probs >= 0.5).astype(int) == labels_val))
    auroc = float(roc_auc_score(labels_val, probs)) if len(np.unique(labels_val)) == 2 else 0.5
    vec = clf.coef_[0].astype(float)
    norm = float(np.linalg.norm(vec))
    unit = vec / norm if norm > 1e-12 else np.zeros_like(vec)
    return unit, acc, auroc


def directional_sensitivity(grads: np.ndarray, cav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-case directional derivatives (g . v) and cosine alignments."""
    dots = grads @ cav
    gnorms = np.linalg.norm(grads, axis=1)
    vnorm = float(np.linalg.norm(cav))
    denom = gnorms * vnorm
    cos = np.where(denom > 1e-12, dots / np.where(denom > 1e-12, denom, 1.0), 0.0)
    return dots, cos


def run_concept_audit(
    output,
    *,
    seed: int = 41,
    data_seed: int | None = None,
    n_concept_train: int = 120,
    n_concept_val: int = 60,
    n_random_cavs: int = 10,
    min_cav_auroc: float = 0.70,
) -> list[dict]:
    """Run TCAV-style concept and shortcut-concept sensitivity audit on TinyCNN."""
    t0 = perf_counter()
    data_seed = seed if data_seed is None else data_seed
    splits = toy_splits(data_seed)
    shifted_test = generate_images(80, data_seed + 10, "shifted", shortcut_sign=-1)

    trained = TinyCNN.initialize(seed).fit(splits["train"].images, splits["train"].labels, seed=seed)
    # Also train a no-shortcut control model to contrast shortcut concept sensitivity
    neutral_train = generate_images(256, data_seed + 20, "neutral_train", shortcut_sign=0)
    neutral_model = TinyCNN.initialize(seed).fit(neutral_train.images, neutral_train.labels, seed=seed)

    models = (
        ("shortcut_trained_cnn", trained),
        ("neutral_trained_cnn", neutral_model),
    )
    eval_envs = (
        ("clean", splits["test"]),
        ("shifted", shifted_test),
    )

    rows: list[dict] = []
    cases: list[dict] = []

    for model_name, model in models:
        # Fit target CAVs + multi-seed random_concept controls
        cav_specs: list[tuple[str, np.ndarray, float, float]] = []
        for concept in ("signal_shape", "shortcut_corner"):
            x_tr, y_tr = _generate_concept_bank(n_concept_train, data_seed + 100 + len(cav_specs), concept)
            x_va, y_va = _generate_concept_bank(n_concept_val, data_seed + 200 + len(cav_specs), concept)
            a_tr, _ = quadrant_activations(model, x_tr)
            a_va, _ = quadrant_activations(model, x_va)
            vec, acc, auroc = fit_cav(a_tr, y_tr, a_va, y_va, seed=seed)
            cav_specs.append((concept, vec, acc, auroc))

        rand_vecs, rand_accs, rand_aurocs = [], [], []
        for r_idx in range(n_random_cavs):
            x_tr, y_tr = _generate_concept_bank(n_concept_train, data_seed + 300 + r_idx, "random_concept")
            x_va, y_va = _generate_concept_bank(n_concept_val, data_seed + 400 + r_idx, "random_concept")
            a_tr, _ = quadrant_activations(model, x_tr)
            a_va, _ = quadrant_activations(model, x_va)
            vec, acc, auroc = fit_cav(a_tr, y_tr, a_va, y_va, seed=seed + r_idx)
            rand_vecs.append(vec)
            rand_accs.append(acc)
            rand_aurocs.append(auroc)

        for env_name, split in eval_envs:
            probs = model.predict(split.images)
            env_auroc = float(roc_auc_score(split.labels, probs)) if len(np.unique(split.labels)) == 2 else 0.5
            _, grads = quadrant_activations(model, split.images)
            pos_mask = split.labels == 1

            # Evaluate target concepts on positive-class cases (standard TCAV convention)
            for concept, vec, acc, auroc in cav_specs:
                dots, cos = directional_sensitivity(grads, vec)
                pos_dots = dots[pos_mask]
                pos_cos = cos[pos_mask]
                tcav_score = float(np.mean(pos_dots > 0.0)) if len(pos_dots) else 0.0
                mean_dot = float(np.mean(pos_dots)) if len(pos_dots) else 0.0
                mean_cos = float(np.mean(pos_cos)) if len(pos_cos) else 0.0

                # Compare against random-CAV null distribution on the same positive cases
                rand_tcavs = [float(np.mean((grads[pos_mask] @ rv) > 0.0)) for rv in rand_vecs]
                rand_mean = float(np.mean(rand_tcavs))
                rand_sd = float(np.std(rand_tcavs, ddof=1)) if len(rand_tcavs) > 1 else 0.0
                cav_valid = bool(auroc >= min_cav_auroc)

                rows.append({
                    "model": model_name,
                    "environment": env_name,
                    "concept": concept,
                    "model_auroc": env_auroc,
                    "cav_val_accuracy": acc,
                    "cav_val_auroc": auroc,
                    "cav_valid": cav_valid,
                    "tcav_score_pos": tcav_score,
                    "mean_directional_deriv": mean_dot,
                    "mean_cosine_alignment": mean_cos,
                    "random_cav_tcav_mean": rand_mean,
                    "random_cav_tcav_sd": rand_sd,
                    "tcav_minus_random": tcav_score - rand_mean,
                })

                for i in range(len(split.labels)):
                    cases.append({
                        "model": model_name,
                        "environment": env_name,
                        "concept": concept,
                        "case": split.ids[i],
                        "label": int(split.labels[i]),
                        "pred_prob": float(probs[i]),
                        "directional_deriv": float(dots[i]),
                        "cosine_alignment": float(cos[i]),
                        "positive_sensitivity": int(dots[i] > 0.0),
                    })

            # Summary row for random_concept negative control
            rand_tcavs = [float(np.mean((grads[pos_mask] @ rv) > 0.0)) for rv in rand_vecs]
            rand_dots = [float(np.mean(grads[pos_mask] @ rv)) for rv in rand_vecs]
            rand_coss = [float(np.mean(directional_sensitivity(grads[pos_mask], rv)[1])) for rv in rand_vecs]
            rows.append({
                "model": model_name,
                "environment": env_name,
                "concept": "random_concept_control",
                "model_auroc": env_auroc,
                "cav_val_accuracy": float(np.mean(rand_accs)),
                "cav_val_auroc": float(np.mean(rand_aurocs)),
                "cav_valid": False,
                "tcav_score_pos": float(np.mean(rand_tcavs)),
                "mean_directional_deriv": float(np.mean(rand_dots)),
                "mean_cosine_alignment": float(np.mean(rand_coss)),
                "random_cav_tcav_mean": float(np.mean(rand_tcavs)),
                "random_cav_tcav_sd": float(np.std(rand_tcavs, ddof=1)) if len(rand_tcavs) > 1 else 0.0,
                "tcav_minus_random": 0.0,
            })

    config = {
        "benchmark": "concept_cav_audit",
        "seed": seed,
        "data_seed": data_seed,
        "n_concept_train": n_concept_train,
        "n_concept_val": n_concept_val,
        "n_random_cavs": n_random_cavs,
        "min_cav_auroc": min_cav_auroc,
    }
    input_hashes = {
        "train_images": array_hash(splits["train"].images),
        "train_labels": array_hash(splits["train"].labels),
        "test_clean_images": array_hash(splits["test"].images),
        "test_shifted_images": array_hash(shifted_test.images),
        "neutral_train_images": array_hash(neutral_train.images),
        "shortcut_model_digest": stable_hash({
            "k": trained.kernel.tolist(),
            "h": trained.head.tolist(),
        }),
    }
    limitations = [
        "Synthetic 28x28 shape/corner concept banks only; not clinical or anatomical concepts.",
        "Linear CAVs measure directional alignment in quadrant-pooled TinyCNN activations, not causal necessity or sufficiency.",
        "CAVs with held-out validation AUROC below min_cav_auroc are flagged invalid (cav_valid=False) and must not be over-interpreted.",
    ]
    write_run(output, config, rows, cases, input_hashes, perf_counter() - t0, limitations, synthetic=True)
    return rows
