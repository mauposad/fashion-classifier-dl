"""Stage 3 – the experiments: CV of Model A vs B, L2 search, test evaluation, extensions.

Writes reports/results.json. Each fit is cached under models/cache, so rerunning
after an interruption only trains what is missing.
"""

from __future__ import annotations

import json
import logging
import platform
import time

import keras
import numpy as np
import sklearn
import tensorflow as tf
from sklearn.model_selection import train_test_split

from .. import __version__, data
from ..config import PipelineConfig, StudyConfig
from ..experiments import (
    Cache,
    ModelSpec,
    cross_validate,
    fit_and_score,
    l2_candidates,
    model_specs,
    stratified_folds,
)
from ..metrics import classification_metrics, summarize
from ..reference import NOTEBOOK
from . import figures

log = logging.getLogger("fashion_dl")

SAMPLE_RECORDS = (15, 16, 17)  # test records the lab asked to inspect
GALLERY_SIZE = 16


def run(cfg: PipelineConfig, quick: bool = False) -> dict:
    cfg = cfg.for_run(quick)
    s, seed = cfg.study, cfg.seed
    split = _subsample(data.load(cfg.paths.raw_npz), s, seed)
    x_train, y_train = data.scale(split.x_train), split.y_train
    x_test, y_test = data.scale(split.x_test), split.y_test
    oh_train, oh_test = data.one_hot(y_train), data.one_hot(y_test)
    cache = Cache(cfg.paths.cache_dir / ("quick" if quick else "full"))
    fit = dict(epochs=s.epochs, batch_size=s.batch_size, cache=cache)
    start = time.perf_counter()

    # 1. Stratified k-fold CV: Model A vs Model B (+ extension models on the same folds)
    folds = stratified_folds(y_train, s.n_splits, seed)
    specs = model_specs(s.default_l2)
    log.info("   [1/5] %d-fold CV", s.n_splits)
    cv = {}
    for key in (*s.cv_models, *s.extra_cv_models):
        scores = cross_validate(specs[key], x_train, oh_train, folds, seed=seed, **fit)
        cv[key] = _cv_entry(specs[key], scores, extension=key not in s.cv_models)

    # 2. Random search over L2 strength, scored by mean CV accuracy
    log.info("   [2/5] L2 random search (%d candidates)", s.n_candidates)
    search = []
    for i, l2 in enumerate(l2_candidates(seed, s.n_candidates, s.log10_low, s.log10_high)):
        spec = ModelSpec(f"cnn_l2_{i}", f"CNN, L2={l2:.2e}", "cnn", {"l2": float(l2)})
        scores = cross_validate(spec, x_train, oh_train, folds, seed=seed, **fit)
        search.append({"l2": float(l2), **_cv_entry(spec, scores)})
    best = max(search, key=lambda c: c["accuracy"]["mean"])
    specs = model_specs(s.default_l2, tuned_l2=best["l2"])

    # 3. Train on the full training set, evaluate once on the test set
    log.info("   [3/5] final models → test set")
    test, probs = {}, {}
    for key in ("dense", "cnn", "cnn_tuned", *s.extra_test_models):
        m, probs[key] = fit_and_score(
            specs[key], x_train, oh_train, x_test, oh_test,
            seed=seed, tag="test", keep_probs=True, **fit,
        )  # fmt: skip
        test[key] = {
            "label": specs[key].label,
            "extension": key not in ("dense", "cnn", "cnn_tuned"),
            "train_seconds": m["seconds"],
            "params": specs[key].build().count_params(),
            **classification_metrics(y_test, probs[key]),
        }

    # 4. Seed repeats: is the tuned-vs-default difference bigger than seed noise?
    log.info("   [4/5] seed repeats (%d seeds)", s.seed_repeats)
    seeds = {}
    for key in ("dense", "cnn", "cnn_tuned"):
        accs = []
        for k in range(s.seed_repeats):
            _, p = fit_and_score(
                specs[key], x_train, oh_train, x_test, oh_test,
                seed=seed + k, tag="test", keep_probs=True, **fit,
            )  # fmt: skip
            accs.append(float((p.argmax(1) == y_test).mean()))
        seeds[key] = {"label": specs[key].label, "seeds": s.seed_repeats, **summarize(accs)}

    # 5. Learning curves: train longer with a held-out validation split
    log.info("   [5/5] learning curves (%d epochs)", s.long_epochs)
    long = {}
    if s.long_epochs and s.long_models:
        tr, va = train_test_split(
            np.arange(len(y_train)), test_size=s.long_val_size, stratify=y_train, random_state=seed
        )
        for key in s.long_models:
            m, _ = fit_and_score(
                specs[key], x_train[tr], oh_train[tr], x_train[va], oh_train[va],
                epochs=s.long_epochs, batch_size=s.batch_size, cache=cache, seed=seed,
                tag="long", track_eval=True, test_data=(x_test, oh_test),
            )  # fmt: skip
            h = m["history"]
            best_epoch = int(np.argmax(h["val_accuracy"])) + 1
            long[key] = {
                "label": specs[key].label,
                "history": h,
                "best_epoch": best_epoch,
                "best_val_accuracy": max(h["val_accuracy"]),
                "val_accuracy_at_lab_epochs": h["val_accuracy"][min(s.epochs, len(h["loss"])) - 1],
                "test_accuracy_final": m["test"]["accuracy"],
                "test_auc_final": m["test"]["auc"],
            }

    results = {
        "meta": _meta(cfg, quick, split, time.perf_counter() - start),
        "cv": cv,
        "l2_search": {"candidates": search, "best_l2": best["l2"], "default_l2": s.default_l2},
        "test": test,
        "samples": _samples(y_test, probs["cnn_tuned"]),
        "misclassified": _misclassified(y_test, probs["cnn_tuned"]),
        "seed_repeats": seeds,
        "long_training": long,
        "notebook": NOTEBOOK,
    }
    cfg.paths.results_json.parent.mkdir(parents=True, exist_ok=True)
    cfg.paths.results_json.write_text(json.dumps(results, indent=2))
    figures.render(results, split.x_test, cfg.paths.figures_dir)
    _log_summary(results)
    return results


def _subsample(split: data.Split, s: StudyConfig, seed: int) -> data.Split:
    """Stratified subsample for --quick runs; the full study uses every image."""

    def take(x, y, n):
        if n is None or n >= len(y):
            return x, y
        idx, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
        idx = np.sort(idx)
        return x[idx], y[idx]

    return data.Split(
        *take(split.x_train, split.y_train, s.n_train), *take(split.x_test, split.y_test, s.n_test)
    )


def _cv_entry(spec: ModelSpec, scores: list[dict], extension: bool = False) -> dict:
    return {
        "label": spec.label,
        "extension": extension,
        "accuracy": summarize([m["accuracy"] for m in scores]),
        "auc": summarize([m["auc"] for m in scores]),
        "train_seconds": float(np.mean([m["seconds"] for m in scores])),
    }


def _samples(y_test: np.ndarray, probs: np.ndarray) -> list[dict]:
    return [
        {
            "index": i,
            "true": data.CLASS_NAMES[y_test[i]],
            "predicted": data.CLASS_NAMES[int(probs[i].argmax())],
            "confidence": float(probs[i].max()),
        }
        for i in SAMPLE_RECORDS
        if i < len(y_test)
    ]


def _misclassified(y_test: np.ndarray, probs: np.ndarray) -> dict:
    """Error counts plus the most confident mistakes (for the gallery figure)."""
    pred = probs.argmax(1)
    wrong = np.flatnonzero(pred != y_test)
    conf = probs[wrong, pred[wrong]]
    right = probs[pred == y_test].max(1)
    top = wrong[np.argsort(conf)[::-1][:GALLERY_SIZE]]
    return {
        "count": int(len(wrong)),
        "mean_confidence_wrong": float(conf.mean()) if len(conf) else None,
        "mean_confidence_right": float(right.mean()) if len(right) else None,
        "most_confident": [
            {
                "index": int(i),
                "true": data.CLASS_NAMES[y_test[i]],
                "predicted": data.CLASS_NAMES[pred[i]],
                "confidence": float(probs[i, pred[i]]),
            }
            for i in top
        ],
    }


def _meta(cfg: PipelineConfig, quick: bool, split: data.Split, seconds: float) -> dict:
    s = cfg.study
    return {
        "package_version": __version__,
        "quick": quick,
        "seed": cfg.seed,
        "epochs": s.epochs,
        "batch_size": s.batch_size,
        "n_splits": s.n_splits,
        "long_val_size": s.long_val_size,
        "n_train": int(len(split.y_train)),
        "n_test": int(len(split.y_test)),
        "runtime_seconds": seconds,
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "scikit_learn": sklearn.__version__,
        "python": platform.python_version(),
        "hardware": _hardware(),
    }


def _hardware() -> str:
    """'GPU (<name>)' when TensorFlow sees a GPU, else 'CPU only (<arch>)'."""
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        return f"CPU only ({platform.machine()})"
    name = tf.config.experimental.get_device_details(gpus[0]).get("device_name", "unknown")
    return f"GPU ({name})"


def _log_summary(r: dict) -> None:
    for t in r["test"].values():
        log.info("   %-28s test acc %.4f · AUC %.4f", t["label"], t["accuracy"], t["auc_macro_ovr"])
    log.info("   best L2 %.2e", r["l2_search"]["best_l2"])
