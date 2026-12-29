"""Class-specific image attribution and matched-budget perturbation controls."""
import numpy as np
from scipy.ndimage import sobel


def integrated_gradients(model, image, baseline, sign, steps=24):
    if steps < 2 or image.shape != baseline.shape:
        raise ValueError("invalid IG settings")
    alpha = np.linspace(0., 1., steps)
    path = baseline[None] + alpha[:, None, None] * (image - baseline)[None]
    grads = model.input_gradient(path, sign)
    averaged = (grads[0] / 2 + grads[-1] / 2 + grads[1:-1].sum(axis=0)) / (steps - 1)
    attrs = (image - baseline) * averaged
    difference = sign * (model.logits(image[None])[0] - model.logits(baseline[None])[0])
    return attrs, float(abs(attrs.sum() - difference))


def occlusion_map(model, image, baseline, sign, patch=4):
    if patch < 1 or image.shape != baseline.shape:
        raise ValueError("invalid patch or baseline")
    coords, altered = [], []
    for i in range(0, image.shape[0], patch):
        for j in range(0, image.shape[1], patch):
            region = (slice(i, i + patch), slice(j, j + patch))
            candidate = image.copy()
            candidate[region] = baseline[region]
            coords.append(region)
            altered.append(candidate)
    values = sign * (model.logits(image[None])[0] - model.logits(np.stack(altered)))
    out = np.zeros_like(image, dtype=float)
    for region, value in zip(coords, values):
        out[region] = value / image[region].size
    return out


def edge_map(image):
    return np.hypot(sobel(image, axis=0), sobel(image, axis=1))


def perturbation_metrics(model, image, baseline, attrs, sign, fraction=.2):
    if image.shape != attrs.shape or image.shape != baseline.shape or not 0 < fraction <= 1:
        raise ValueError("invalid perturbation input")
    count = max(1, int(np.ceil(fraction * image.size)))
    # Stable tie-break is declared; all methods move exactly the same number of pixels.
    indices = np.argsort(-np.abs(attrs).ravel(), kind="stable")[:count]
    deleted, inserted = image.copy().ravel(), baseline.copy().ravel()
    deleted[indices] = baseline.ravel()[indices]
    inserted[indices] = image.ravel()[indices]
    original, base, deletion, insertion = sign * model.logits(
        np.stack([image, baseline, deleted.reshape(image.shape), inserted.reshape(image.shape)])
    )
    return {"n_pixels": count, "deletion_target_logit_drop": float(original - deletion),
            "insertion_target_logit_gain": float(insertion - base)}


def concentration(attrs, mask):
    total = np.abs(attrs).sum()
    return float(np.abs(attrs)[mask].sum() / total) if total > 0 else None
