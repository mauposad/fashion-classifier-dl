"""Stage 2 – exploratory analysis: class balance, sample images, class silhouettes.

Writes reports/eda.json and reports/figures/eda/*.png.
"""

from __future__ import annotations

import json
import logging

import numpy as np

from .. import data, plots
from ..config import PipelineConfig

log = logging.getLogger("fashion_dl")


def run(cfg: PipelineConfig) -> dict:
    split = data.load(cfg.paths.raw_npz)
    x, y = split.x_train, split.y_train
    figs = cfg.paths.figures_dir / "eda"

    means = np.stack([x[y == c].mean(axis=0) for c in range(data.N_CLASSES)])
    sim = _cosine_similarity(means.reshape(data.N_CLASSES, -1))
    pairs = [
        {"a": data.CLASS_NAMES[i], "b": data.CLASS_NAMES[j], "cosine": float(sim[i, j])}
        for i in range(data.N_CLASSES)
        for j in range(i + 1, data.N_CLASSES)
    ]
    pairs.sort(key=lambda p: p["cosine"], reverse=True)

    eda = {
        "n_train": int(len(y)),
        "n_test": int(len(split.y_test)),
        "image_shape": list(x.shape[1:]),
        "train_counts": data.class_counts(y),
        "test_counts": data.class_counts(split.y_test),
        "majority_baseline_accuracy": float(np.bincount(y).max() / len(y)),
        "pixel_mean": float(x.mean()),
        "pixel_std": float(x.std()),
        "share_zero_pixels": float((x == 0).mean()),
        "most_similar_class_means": pairs[:6],
        "least_similar_class_means": pairs[-3:],
    }
    cfg.paths.eda_json.parent.mkdir(parents=True, exist_ok=True)
    cfg.paths.eda_json.write_text(json.dumps(eda, indent=2))

    plots.sample_grid(x, y, figs / "samples.png")
    plots.mean_images(means, figs / "mean_images.png")
    plots.class_similarity(sim, figs / "class_similarity.png")
    plots.pixel_histogram(x, figs / "pixel_histogram.png")
    top = pairs[0]
    log.info(
        "   balanced: %s per class · most alike: %s / %s (cos %.3f)",
        sorted(set(eda["train_counts"].values())),
        top["a"],
        top["b"],
        top["cosine"],
    )
    return eda


def _cosine_similarity(m: np.ndarray) -> np.ndarray:
    unit = m / np.linalg.norm(m, axis=1, keepdims=True)
    return unit @ unit.T
