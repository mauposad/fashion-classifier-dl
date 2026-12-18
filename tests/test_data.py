import numpy as np
import pytest

from fashion_dl import data


def test_class_names():
    assert len(data.CLASS_NAMES) == data.N_CLASSES == 10
    assert data.CLASS_NAMES[6] == "Shirt"


def test_scale_range_shape_dtype():
    x = np.array([[[0, 255], [128, 51]]], dtype=np.uint8).repeat(14, 1).repeat(14, 2)
    out = data.scale(x)
    assert out.shape == (1, 28, 28, 1)
    assert out.dtype == np.float32
    assert out.min() == 0.0 and out.max() == 1.0


def test_one_hot():
    out = data.one_hot(np.array([9, 0, 3]))
    assert out.shape == (3, 10)
    assert out.sum(axis=1).tolist() == [1, 1, 1]
    assert out.argmax(axis=1).tolist() == [9, 0, 3]


def test_class_counts(tiny_split):
    counts = data.class_counts(tiny_split.y_train)
    assert list(counts) == list(data.CLASS_NAMES)
    assert set(counts.values()) == {6}


def test_cache_roundtrip(tmp_path, tiny_split):
    cache = tmp_path / "fm.npz"
    np.savez_compressed(cache, **tiny_split.__dict__)
    assert data.download(cache) == cache  # cached file is reused, no network
    loaded = data.load(cache)
    np.testing.assert_array_equal(loaded.x_train, tiny_split.x_train)
    np.testing.assert_array_equal(loaded.y_test, tiny_split.y_test)


def test_load_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="ingest"):
        data.load(tmp_path / "missing.npz")


def test_validate_rejects_bad_shapes(tiny_split):
    bad = data.Split(
        tiny_split.x_train[:, :20], tiny_split.y_train, tiny_split.x_test, tiny_split.y_test
    )
    with pytest.raises(ValueError, match="shape"):
        data.validate(bad)


def test_validate_rejects_bad_labels(tiny_split):
    y = tiny_split.y_train.copy()
    y[0] = 10
    bad = data.Split(tiny_split.x_train, y, tiny_split.x_test, tiny_split.y_test)
    with pytest.raises(ValueError, match="labels"):
        data.validate(bad)
