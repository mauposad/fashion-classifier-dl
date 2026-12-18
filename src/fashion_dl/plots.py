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


# ---- results ----------------------------------------------------------------


def _color(key: str) -> str:
    return MODEL_COLORS.get(key, NEUTRAL)


def cv_comparison(cv: dict, path: Path) -> Path:
    """Per-fold CV accuracy (dots) and mean (bar tick) for every CV'd model."""
    keys = sorted(cv, key=lambda k: cv[k]["accuracy"]["mean"])
    fig, ax = plt.subplots(figsize=(7.5, 0.62 * len(keys) + 1.2))
    for row, key in enumerate(keys):
        acc = cv[key]["accuracy"]
        c = _color(key)
        ax.scatter(acc["values"], [row] * len(acc["values"]), s=46, color=c,
                   edgecolor=SURFACE, linewidth=1.5, zorder=3)  # fmt: skip
        ax.plot([acc["mean"]] * 2, [row - 0.28, row + 0.28], color=TEXT, lw=2, zorder=4)
        ax.text(acc["mean"], row + 0.36, f"{acc['mean']:.3f} ± {acc['std']:.3f}",
                ha="center", va="bottom", fontsize=8, color=MUTED)  # fmt: skip
    labels = [cv[k]["label"] + ("  (ext.)" if cv[k].get("extension") else "") for k in keys]
    ax.set_yticks(range(len(keys)), labels)
    ax.set_ylim(-0.6, len(keys) - 0.2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("validation accuracy (dots = folds, black tick = mean)")
    ax.set_title("Cross-validated accuracy, same stratified folds for every model")
    return _save(fig, path)


def l2_search(search: dict, cv_default: dict | None, path: Path) -> Path:
    """Mean CV accuracy ± 1 SD for each L2 candidate (log x), with the default L2's band."""
    cands = sorted(search["candidates"], key=lambda c: c["l2"])
    l2 = np.array([c["l2"] for c in cands])
    mean = np.array([c["accuracy"]["mean"] for c in cands])
    std = np.array([c["accuracy"]["std"] for c in cands])
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    if cv_default is not None:
        m, s = cv_default["accuracy"]["mean"], cv_default["accuracy"]["std"]
        ax.axhspan(m - s, m + s, color=GRID, zorder=0)
        ax.axhline(m, color=NEUTRAL, lw=1, ls="--", zorder=1)
        ax.text(l2.min(), m + s, f" default L2 = {search['default_l2']:.0e}: {m:.3f} ± {s:.3f}",
                va="bottom", fontsize=8, color=MUTED)  # fmt: skip
    ax.errorbar(l2, mean, yerr=std, color=BLUE, lw=2, marker="o", ms=7, capsize=3,
                markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)  # fmt: skip
    best = int(np.argmax(mean))
    ax.annotate(f"best {l2[best]:.2e}\n{mean[best]:.3f}", (l2[best], mean[best]),
                xytext=(10, 10), textcoords="offset points", fontsize=8, color=TEXT)  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlabel("L2 strength (log scale)")
    ax.set_ylabel("mean CV accuracy ± 1 SD")
    ax.set_title("L2 random search: mean CV accuracy ± 1 SD per candidate")
    return _save(fig, path)


def test_summary(test: dict, seeds: dict, notebook: dict, path: Path) -> Path:
    """Test accuracy per model (dot), other seeds (small dots) and the notebook's value (ring)."""
    keys = sorted(test, key=lambda k: test[k]["accuracy"])
    fig, ax = plt.subplots(figsize=(7.5, 0.62 * len(keys) + 1.3))
    for row, key in enumerate(keys):
        acc = test[key]["accuracy"]
        if key in seeds and len(seeds[key]["values"]) > 1:
            v = seeds[key]["values"]
            ax.plot([min(v), max(v)], [row, row], color=GRID, lw=6, solid_capstyle="round")
            ax.scatter(v, [row] * len(v), s=16, color=MUTED, zorder=3)
        if key in notebook:
            ax.scatter([notebook[key]["accuracy"]], [row], s=110, facecolor="none",
                       edgecolor=TEXT, linewidth=1.5, zorder=4)  # fmt: skip
        ax.scatter([acc], [row], s=60, color=_color(key), edgecolor=SURFACE, linewidth=1.5,
                   zorder=5)  # fmt: skip
        ax.text(acc, row + 0.3, f"{acc:.3f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(keys)), [test[k]["label"] for k in keys])
    ax.set_ylim(-0.6, len(keys) - 0.1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("test accuracy on 10,000 held-out images")
    ax.set_title("Test accuracy  ·  ring = original notebook  ·  grey = other seeds")
    return _save(fig, path)


def confusion(cm: list[list[int]], title: str, path: Path) -> Path:
    """Row-normalized confusion matrix (share of each true class), sequential blue."""
    cm = np.asarray(cm, dtype=float)
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, f"{share[i, j]:.0%}" if share[i, j] >= 0.005 else "·",
                        ha="center", va="center", fontsize=7,
                        color=SURFACE if share[i, j] > 0.5 else TEXT)  # fmt: skip
    ax.set_xticks(range(10), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASS_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="share of true class")
    ax.set_title(title)
    return _save(fig, path)


def per_class_f1(test: dict, keys: list[str], path: Path) -> Path:
    """Per-class F1 for up to three models, as a dot plot sorted by the last model."""
    keys = [k for k in keys if k in test][:3]
    order = sorted(CLASS_NAMES, key=lambda n: test[keys[-1]]["per_class"][n]["f1"])
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for k in keys:
        f1 = [test[k]["per_class"][n]["f1"] for n in order]
        ax.scatter(f1, range(10), s=52, color=_color(k), edgecolor=SURFACE, linewidth=1.5,
                   label=test[k]["label"], zorder=3)  # fmt: skip
    ax.set_yticks(range(10), order)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("F1 on the test set")
    ax.legend(loc="lower right", fontsize=8)
    hardest = order[0]
    ax.set_title(f"Per-class F1 on the test set: {hardest} is the hardest class")
    return _save(fig, path)


def _dodge(ys: list[float], gap: float) -> list[float]:
    """Nudge label positions apart so neighbours are at least `gap` apart, keeping their order."""
    order = np.argsort(ys)
    out = np.asarray(ys, dtype=float).copy()
    for prev, cur in zip(order[:-1], order[1:], strict=True):
        out[cur] = max(out[cur], out[prev] + gap)
    return out.tolist()


def learning_curves(long: dict, lab_epochs: int, path: Path) -> Path:
    """Validation accuracy per epoch for the long-training runs; the lab stopped at 5."""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ends = []
    for key, run in long.items():
        va = run["history"]["val_accuracy"]
        epochs = np.arange(1, len(va) + 1)
        ax.plot(epochs, va, color=_color(key), lw=2, ls="--" if key == "cnn_noaug" else "-")
        ends.append((va[-1], epochs[-1], f"{run['label']}  {va[-1]:.3f}"))
    span = np.ptp([v for run in long.values() for v in run["history"]["val_accuracy"]]) or 1.0
    label_ys = _dodge([y for y, _, _ in ends], 0.045 * span)
    for label_y, (_, x, text) in zip(label_ys, ends, strict=True):
        ax.text(x + 0.4, label_y, text, va="center", fontsize=8, color=TEXT)
    ax.axvline(lab_epochs, color=NEUTRAL, ls="--", lw=1)
    ax.text(lab_epochs + 0.3, ax.get_ylim()[0], f"lab stopped at epoch {lab_epochs}",
            fontsize=8, color=MUTED, va="bottom")  # fmt: skip
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation accuracy")
    ax.set_title("Learning curves on a held-out validation split")
    ax.margins(x=0.02)
    fig.subplots_adjust(right=0.72)
    return _save(fig, path)


def misclassified(x: np.ndarray, items: list[dict], path: Path) -> Path:
    """The model's most confident mistakes."""
    n = len(items)
    cols = 8
    rows = max(1, int(np.ceil(n / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.25, rows * 1.6))
    for ax in np.atleast_1d(axes).flat:
        ax.set_axis_off()
    for ax, it in zip(np.atleast_1d(axes).flat, items, strict=False):
        ax.imshow(x[it["index"]], cmap="gray_r", vmin=0, vmax=255)
        ax.set_title(f"{it['true']}\n→ {it['predicted']} {it['confidence']:.0%}",
                     fontsize=7, loc="center", fontweight="normal")  # fmt: skip
    fig.suptitle("Most confident mistakes of the tuned CNN (true → predicted, confidence)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")  # fmt: skip
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, hspace=0.45)
    return _save(fig, path)


def clip_accuracy(clip_results: dict, path: Path) -> Path:
    """Zero-shot accuracy for each CLIP prompt/polarity variant (dot plot, one hue)."""
    vs = clip_results["variants"]
    keys = sorted(vs, key=lambda k: vs[k]["accuracy"])
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(keys) + 1.3))
    for row, k in enumerate(keys):
        acc = vs[k]["accuracy"]
        ax.plot([0, acc], [row, row], color=GRID, lw=2, zorder=1)
        ax.scatter([acc], [row], s=60, color=NEUTRAL if k == "lab" else BLUE,
                   edgecolor=SURFACE, linewidth=1.5, zorder=3)  # fmt: skip
        ax.text(acc + 0.01, row, f"{acc:.1%}", va="center", fontsize=8, color=TEXT)
    ax.axvline(0.1, color=NEUTRAL, ls="--", lw=1)
    ax.set_ylim(-0.7, len(keys) - 0.5)
    ax.text(0.1, -0.65, " chance (10%)", fontsize=8, color=MUTED, va="bottom")
    ax.set_xlim(0, 1)
    ax.set_yticks(range(len(keys)), [vs[k]["label"] for k in keys])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"zero-shot test accuracy ({clip_results['n_test']:,} images, no training)")
    ax.set_title("CLIP zero-shot: prompt wording and image polarity")
    return _save(fig, path)
