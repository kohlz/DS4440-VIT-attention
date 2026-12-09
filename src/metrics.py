"""How much the model's output changes when patches are covered, plus bootstrap intervals."""
import numpy as np

_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def _pick(values, target):
    """values[..., n, target[n]] for arrays shaped (..., N, C)."""
    index = np.broadcast_to(target[:, None], values.shape[:-1] + (1,))
    return np.take_along_axis(values, index, axis=-1)[..., 0]


def target_margin(logits, target):
    """z_target minus the largest other logit."""
    others = logits.copy()
    index = np.broadcast_to(target[:, None], logits.shape[:-1] + (1,))
    np.put_along_axis(others, index, -np.inf, axis=-1)
    return _pick(logits, target) - others.max(axis=-1)


def softmax(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


def output_changes(clean_logits, masked_logits, target, labels):
    """Per-image output changes relative to the clean image.

    clean_logits (N, C); masked_logits (..., N, C); target (N,) is the class the model predicts on the
    clean image; labels (N,) are the true classes. Every returned array has shape (..., N).
    `accuracy` is the masked accuracy itself (not a drop)."""
    clean = clean_logits.astype(np.float64)
    masked = masked_logits.astype(np.float64)
    prediction = masked.argmax(axis=-1)
    return {
        "logit_drop": _pick(clean, target) - _pick(masked, target),
        "margin_drop": target_margin(clean, target) - target_margin(masked, target),
        "prob_drop": _pick(softmax(clean), target) - _pick(softmax(masked), target),
        "flip_rate": (prediction != target).astype(np.float64),
        "accuracy": (prediction == labels).astype(np.float64),
    }


def bootstrap_mean_ci(values, n_boot=2000, seed=0, level=0.95):
    """Mean of a 1-D array (one value per image) with a percentile bootstrap interval."""
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    tail = (1 - level) / 2 * 100
    return values.mean(), np.percentile(means, tail), np.percentile(means, 100 - tail)


def curve_area(curves, fractions):
    """Area under per-image curves shaped (..., F, N) over the fraction grid, divided by the grid's
    length, so it is the curve's average height. Returns (..., N)."""
    fractions = np.asarray(fractions, dtype=np.float64)
    return _trapezoid(curves, fractions, axis=-2) / (fractions[-1] - fractions[0])
