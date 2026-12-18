"""Matplotlib figures for the EDA and results stages (static PNGs, light theme).

Colors follow the entity, never its rank: each model family keeps one hue in every
figure. Text stays in neutral inks; identity is carried by axis or direct labels.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .data import CLASS_NAMES  # noqa: E402

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
NEUTRAL = "#9c9c9c"

#: one hue per model family, used in every figure
MODEL_COLORS = {
    "dense": ORANGE,
    "mlp": AQUA,
    "cnn": BLUE,
    "cnn_tuned": BLUE,
    "cnn_noaug": BLUE,
}
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cfe2f8", BLUE, "#0b3d78"])

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TEXT,
        "font.size": 10,
        "legend.frameon": False,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


# ---- EDA ------------------------------------------------------------------


def sample_grid(x: np.ndarray, y: np.ndarray, path: Path, per_class: int = 8) -> Path:
    """``per_class`` example images for each class, one row per class."""
    fig, axes = plt.subplots(10, per_class, figsize=(per_class * 0.9, 10 * 0.95))
    for c, name in enumerate(CLASS_NAMES):
        idx = np.flatnonzero(y == c)[:per_class]
        for j, ax in enumerate(axes[c]):
            if j < len(idx):
                ax.imshow(x[idx[j]], cmap="gray_r", vmin=0, vmax=255)
            ax.set_axis_off()
        axes[c, 0].text(-4, 14, name, ha="right", va="center", fontsize=9, color=TEXT)
    fig.suptitle("Fashion-MNIST: eight training images per class", x=0.02, y=0.985, ha="left",
                 fontsize=12, fontweight="bold")  # fmt: skip
    fig.subplots_adjust(wspace=0.05, hspace=0.05, left=0.18, top=0.95)
    return _save(fig, path)


def mean_images(means: np.ndarray, path: Path) -> Path:
    """The average image of each class."""
    fig, axes = plt.subplots(2, 5, figsize=(9, 4.2))
    for ax, img, name in zip(axes.flat, means, CLASS_NAMES, strict=True):
        ax.imshow(img, cmap="gray_r", vmin=0, vmax=255)
        ax.set_title(name, fontsize=10, loc="center", fontweight="normal")
        ax.set_axis_off()
    fig.suptitle("Mean image per class: the upper-body garments share one silhouette",
                 x=0.02, ha="left", fontsize=12, fontweight="bold")  # fmt: skip
    return _save(fig, path)


def class_similarity(sim: np.ndarray, path: Path) -> Path:
    """Cosine similarity between class-mean images (sequential, one hue)."""
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    im = ax.imshow(sim, cmap=SEQUENTIAL, vmin=sim.min(), vmax=1)
    ax.set_xticks(range(10), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASS_NAMES)
    ax.grid(False)
    for i in range(10):
        for j in range(10):
            if i != j:
                v = sim[i, j]
                color = SURFACE if v > (sim.min() + 1) / 2 + 0.1 else TEXT
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color=color)
    fig.colorbar(im, ax=ax, shrink=0.8, label="cosine similarity")
    ax.set_title("How alike are the average images of each pair of classes?")
    return _save(fig, path)


def pixel_histogram(x: np.ndarray, path: Path) -> Path:
    """Distribution of raw pixel intensities (log count: most pixels are background)."""
    fig, ax = plt.subplots(figsize=(7, 3.4))
    counts = np.bincount(x.ravel(), minlength=256)
    ax.bar(np.arange(256), counts, width=1.0, color=BLUE, linewidth=0)
    ax.set_yscale("log")
    ax.set_xlim(-2, 257)
    ax.set_xlabel("raw pixel value (0 = background, 255 = full intensity)")
    ax.set_ylabel("pixels (log scale)")
    zero = counts[0] / counts.sum()
    ax.set_title(f"Pixel intensities: {zero:.0%} of all training pixels are exactly 0")
    return _save(fig, path)
