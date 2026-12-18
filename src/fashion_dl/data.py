"""Load and preprocess Fashion-MNIST.

The raw arrays come from ``keras.datasets.fashion_mnist`` (60,000 training and
10,000 test images, 28x28 grayscale, ten balanced classes). Preprocessing
matches the original lab: scale pixels to [0, 1], add a channel axis and
one-hot encode the labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLASS_NAMES: tuple[str, ...] = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)
N_CLASSES = len(CLASS_NAMES)
IMAGE_SHAPE = (28, 28, 1)


@dataclass(frozen=True)
class Split:
    """Raw uint8 images and integer labels for the train and test sets."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def download(cache: Path) -> Path:
    """Fetch Fashion-MNIST through Keras once and cache it as a compressed ``.npz``."""
    if cache.exists():
        return cache
    import keras  # deferred: importing TensorFlow is slow

    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
    return cache


def load(cache: Path) -> Split:
    """Read the cached arrays written by :func:`download`."""
    if not cache.exists():
        raise FileNotFoundError(f"{cache} not found – run the 'ingest' stage first.")
    with np.load(cache) as npz:
        split = Split(**{k: npz[k] for k in ("x_train", "y_train", "x_test", "y_test")})
    validate(split)
    return split


def validate(split: Split) -> None:
    """Fail loudly if the arrays do not look like Fashion-MNIST."""
    for name in ("x_train", "x_test"):
        x = getattr(split, name)
        if x.ndim != 3 or x.shape[1:] != IMAGE_SHAPE[:2]:
            raise ValueError(f"{name} has shape {x.shape}, expected (n, 28, 28)")
        if x.dtype != np.uint8:
            raise ValueError(f"{name} has dtype {x.dtype}, expected uint8")
    for x_name, y_name in (("x_train", "y_train"), ("x_test", "y_test")):
        x, y = getattr(split, x_name), getattr(split, y_name)
        if len(x) != len(y):
            raise ValueError(f"{x_name} and {y_name} differ in length: {len(x)} vs {len(y)}")
        if y.min() < 0 or y.max() >= N_CLASSES:
            raise ValueError(f"{y_name} has labels outside 0..{N_CLASSES - 1}")


def scale(x: np.ndarray) -> np.ndarray:
    """uint8 (n, 28, 28) -> float32 (n, 28, 28, 1) in [0, 1]."""
    return np.expand_dims(x.astype("float32") / 255.0, axis=-1)


def one_hot(y: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    """Integer labels -> float32 one-hot matrix."""
    return np.eye(n_classes, dtype="float32")[np.asarray(y, dtype=int)]


def class_counts(y: np.ndarray) -> dict[str, int]:
    """Number of examples per class, keyed by class name."""
    counts = np.bincount(np.asarray(y, dtype=int), minlength=N_CLASSES)
    return {name: int(c) for name, c in zip(CLASS_NAMES, counts, strict=True)}
