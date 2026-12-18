import numpy as np
import pytest

from fashion_dl.data import Split


@pytest.fixture
def tiny_split() -> Split:
    """A synthetic, Fashion-MNIST-shaped dataset: 6 images per class in train, 2 in test."""
    rng = np.random.default_rng(0)

    def make(per_class: int):
        y = np.repeat(np.arange(10), per_class).astype(np.uint8)
        x = rng.integers(0, 256, size=(len(y), 28, 28), dtype=np.uint8)
        return x, y

    x_train, y_train = make(6)
    x_test, y_test = make(2)
    return Split(x_train, y_train, x_test, y_test)
