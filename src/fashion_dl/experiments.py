"""Training loops: stratified cross-validation, the L2 random search, final test fits.

Every individual fit is cached on disk (``models/cache``) keyed by everything that
affects its outcome, so an interrupted multi-hour CPU run resumes where it stopped.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import keras
import numpy as np
from sklearn.model_selection import StratifiedKFold

from . import models

log = logging.getLogger("fashion_dl")


@dataclass(frozen=True)
class ModelSpec:
    """A named model configuration."""

    key: str
    label: str
    builder: str
    kwargs: dict = field(default_factory=dict)

    def build(self) -> keras.Model:
        return models.build(self.builder, **self.kwargs)


def model_specs(default_l2: float, tuned_l2: float | None = None) -> dict[str, ModelSpec]:
    """Every model the study can train, keyed by the names used in the config."""
    specs = {
        "dense": ModelSpec("dense", "Model A · dense 5-4", "dense"),
        "cnn": ModelSpec("cnn", "Model B · CNN, default L2", "cnn", {"l2": default_l2}),
        "cnn_noaug": ModelSpec(
            "cnn_noaug", "CNN, no augmentation", "cnn", {"l2": default_l2, "augment": False}
        ),
        "mlp": ModelSpec("mlp", "MLP 256-128", "mlp"),
    }
    if tuned_l2 is not None:
        specs["cnn_tuned"] = ModelSpec(
            "cnn_tuned", "Model B · CNN, tuned L2", "cnn", {"l2": tuned_l2}
        )
    return specs


def l2_candidates(seed: int, n: int, log10_low: float, log10_high: float) -> np.ndarray:
    """Log-uniform random L2 strengths, drawn exactly as in the original lab."""
    rng = np.random.default_rng(seed)
    return 10 ** rng.uniform(log10_low, log10_high, n)


def stratified_folds(y: np.ndarray, n_splits: int, seed: int) -> list[tuple[np.ndarray, ...]]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


class Cache:
    """JSON + .npy cache of finished fits; a no-op when ``root`` is None."""

    def __init__(self, root: Path | None):
        self.root = root

    @staticmethod
    def key(**parts) -> str:
        blob = json.dumps(parts, sort_keys=True, default=str)
        return hashlib.sha1(blob.encode()).hexdigest()[:16]

    def get(self, key: str) -> tuple[dict, np.ndarray | None] | None:
        if self.root is None or not (self.root / f"{key}.json").exists():
            return None
        meta = json.loads((self.root / f"{key}.json").read_text())
        npy = self.root / f"{key}.npy"
        return meta, (np.load(npy) if npy.exists() else None)

    def put(self, key: str, meta: dict, probs: np.ndarray | None) -> None:
        if self.root is None:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        if probs is not None:
            np.save(self.root / f"{key}.npy", probs)
        (self.root / f"{key}.json").write_text(json.dumps(meta))


def fit_and_score(
    spec: ModelSpec,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    seed: int,
    cache: Cache,
    tag: str,
    track_eval: bool = False,
    keep_probs: bool = False,
    test_data: tuple[np.ndarray, np.ndarray] | None = None,
    on_model: Callable[[keras.Model], None] | None = None,
) -> tuple[dict, np.ndarray | None]:
    """Train ``spec`` on (x_train, y_train), score on (x_eval, y_eval).

    Returns ``(metrics, probs)``. ``metrics`` holds Keras' accuracy / AUC / loss on the
    eval set and the training time; with ``track_eval`` it also holds the per-epoch
    history (the eval set doubles as validation data, used for learning curves).
    ``probs`` are the eval-set class probabilities when ``keep_probs`` is set.
    ``test_data``, if given, is scored too (``metrics["test"]``) without being trained on.
    """
    key = Cache.key(
        tag=tag,
        builder=spec.builder,
        kwargs=spec.kwargs,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        n_train=len(x_train),
        n_eval=len(x_eval),
        track_eval=track_eval,
        n_test=None if test_data is None else len(test_data[0]),
    )
    if (hit := cache.get(key)) is not None and (hit[1] is not None or not keep_probs):
        log.info("   %-28s %-16s cached  acc=%.4f", spec.label, tag, hit[0]["accuracy"])
        return hit
    models.set_seed(seed)
    model = spec.build()
    start = time.perf_counter()
    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(x_eval, y_eval) if track_eval else None,
        verbose=0,
    )
    seconds = time.perf_counter() - start
    loss, acc, auc = model.evaluate(x_eval, y_eval, verbose=0)
    metrics = {"accuracy": float(acc), "auc": float(auc), "loss": float(loss), "seconds": seconds}
    if track_eval:
        metrics["history"] = {k: [float(v) for v in vs] for k, vs in history.history.items()}
    if test_data is not None:
        t_loss, t_acc, t_auc = model.evaluate(*test_data, verbose=0)
        metrics["test"] = {"accuracy": float(t_acc), "auc": float(t_auc), "loss": float(t_loss)}
    probs = model.predict(x_eval, verbose=0) if keep_probs else None
    if on_model is not None:
        on_model(model)
    cache.put(key, metrics, probs)
    log.info("   %-28s %-16s %5.0fs   acc=%.4f", spec.label, tag, seconds, acc)
    return metrics, probs


def cross_validate(
    spec: ModelSpec,
    x: np.ndarray,
    y_onehot: np.ndarray,
    folds: list[tuple[np.ndarray, ...]],
    *,
    epochs: int,
    batch_size: int,
    seed: int,
    cache: Cache,
) -> list[dict]:
    """Fit ``spec`` once per fold, scoring on the held-out fold."""
    out = []
    for i, (tr, va) in enumerate(folds):
        metrics, _ = fit_and_score(
            spec,
            x[tr],
            y_onehot[tr],
            x[va],
            y_onehot[va],
            epochs=epochs,
            batch_size=batch_size,
            seed=seed + i,
            cache=cache,
            tag=f"cv-fold{i + 1}",
        )
        out.append(metrics)
    return out
