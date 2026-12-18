"""Keras model builders.

``build_dense`` (Model A) and ``build_cnn`` (Model B) reproduce the original lab
architectures layer for layer. ``build_mlp`` is an extension: a conventionally
sized dense network, used to separate "no convolutions" from "tiny bottleneck"
when explaining Model A's accuracy.
"""

from __future__ import annotations

import keras
from keras import layers, regularizers

from .data import IMAGE_SHAPE, N_CLASSES

BUILDERS = ("dense", "cnn", "mlp")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and TensorFlow, and reset Keras' global state."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)


def _compile(model: keras.Model) -> keras.Model:
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model


def build_dense() -> keras.Model:
    """Model A: flatten -> Dense(5, relu) -> Dropout(0.15) -> Dense(4, tanh) -> softmax.

    3,999 parameters. The 5- and 4-unit hidden layers are a deliberate
    bottleneck from the assignment spec.
    """
    return _compile(
        keras.Sequential(
            [
                layers.Input(shape=IMAGE_SHAPE),
                layers.Flatten(),
                layers.Dense(5, activation="relu"),
                layers.Dropout(0.15),
                layers.Dense(4, activation="tanh"),
                layers.Dense(N_CLASSES, activation="softmax"),
            ],
            name="model_a_dense",
        )
    )


def build_cnn(l2: float = 5e-4, augment: bool = True, seed: int = 2027) -> keras.Model:
    """Model B: augmentation -> 2 x [Conv-BN-MaxPool] -> Dense(64)-BN-LeakyReLU-Dropout -> softmax.

    220,874 parameters. ``l2`` is applied to both conv kernels and the dense
    kernel. ``augment=False`` drops the random flip/rotation/translation layers
    (an extension used for the augmentation ablation).
    """
    reg = regularizers.l2(l2)
    aug = (
        [
            layers.RandomFlip("horizontal", seed=seed),
            layers.RandomRotation(0.05, seed=seed),
            layers.RandomTranslation(0.1, 0.1, seed=seed),
        ]
        if augment
        else []
    )
    return _compile(
        keras.Sequential(
            [
                layers.Input(shape=IMAGE_SHAPE),
                *aug,
                layers.Conv2D(32, 3, padding="same", activation="relu", kernel_regularizer=reg),
                layers.BatchNormalization(),
                layers.MaxPooling2D(2),
                layers.Conv2D(64, 3, padding="same", activation="relu", kernel_regularizer=reg),
                layers.BatchNormalization(),
                layers.MaxPooling2D(2),
                layers.Flatten(),
                layers.Dense(64, activation="relu", kernel_regularizer=reg),
                layers.BatchNormalization(),
                layers.LeakyReLU(negative_slope=0.1),
                layers.Dropout(0.3),
                layers.Dense(N_CLASSES, activation="softmax"),
            ],
            name="model_b_cnn",
        )
    )


def build_mlp(hidden: tuple[int, ...] = (256, 128), dropout: float = 0.2) -> keras.Model:
    """Extension: a plain MLP with conventionally sized hidden layers."""
    stack: list[layers.Layer] = [layers.Input(shape=IMAGE_SHAPE), layers.Flatten()]
    for units in hidden:
        stack += [layers.Dense(units, activation="relu"), layers.Dropout(dropout)]
    stack.append(layers.Dense(N_CLASSES, activation="softmax"))
    return _compile(keras.Sequential(stack, name="mlp"))


def build(name: str, **kwargs) -> keras.Model:
    """Build a model by name: ``dense``, ``cnn`` or ``mlp``."""
    builders = {"dense": build_dense, "cnn": build_cnn, "mlp": build_mlp}
    if name not in builders:
        raise ValueError(f"unknown model {name!r}; expected one of {BUILDERS}")
    return builders[name](**kwargs)
