import numpy as np
import pytest

from fashion_dl import models
from fashion_dl.data import one_hot, scale


def test_dense_matches_lab_architecture():
    model = models.build_dense()
    assert model.count_params() == 3_999
    assert model.output_shape == (None, 10)


def test_cnn_matches_lab_architecture():
    model = models.build_cnn()
    assert model.count_params() == 220_874
    assert model.output_shape == (None, 10)
    aug = [layer for layer in model.layers if layer.name.startswith("random_")]
    assert len(aug) == 3


def test_cnn_without_augmentation_has_same_weights():
    plain = models.build_cnn(augment=False)
    assert plain.count_params() == 220_874
    assert not any(layer.name.startswith("random_") for layer in plain.layers)


def test_cnn_l2_is_applied():
    model = models.build_cnn(l2=1e-3)
    regs = [layer.kernel_regularizer for layer in model.layers if hasattr(layer, "kernel")]
    l2s = [float(r.l2) for r in regs if r is not None]
    assert len(l2s) == 3 and all(v == pytest.approx(1e-3) for v in l2s)


def test_build_by_name():
    assert models.build("mlp").name == "mlp"
    with pytest.raises(ValueError, match="unknown model"):
        models.build("resnet")


@pytest.mark.parametrize("name", models.BUILDERS)
def test_models_train_one_step(name, tiny_split):
    models.set_seed(0)
    model = models.build(name)
    x, y = scale(tiny_split.x_train), one_hot(tiny_split.y_train)
    history = model.fit(x, y, epochs=1, batch_size=16, verbose=0)
    assert np.isfinite(history.history["loss"][0])
    probs = model.predict(x[:4], verbose=0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5)


def test_set_seed_is_reproducible():
    def first_kernel():
        models.set_seed(123)
        return models.build_dense().layers[1].get_weights()[0]

    np.testing.assert_array_equal(first_kernel(), first_kernel())
