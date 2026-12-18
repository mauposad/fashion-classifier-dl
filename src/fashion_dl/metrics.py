"""Test-set metrics computed from predicted class probabilities."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .data import CLASS_NAMES, N_CLASSES


def classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """Accuracy, macro one-vs-rest AUC, per-class AUC / P / R / F1 and the confusion matrix."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = probs.argmax(axis=1)
    labels = list(range(N_CLASSES))
    onehot = np.eye(N_CLASSES)[y_true]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    per_class = {
        name: {
            "auc": _safe_auc(onehot[:, i], probs[:, i]),
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, name in enumerate(CLASS_NAMES)
    }
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auc_macro_ovr": float(roc_auc_score(onehot, probs, average="macro", multi_class="ovr")),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "top_confusions": top_confusions(cm),
    }


def top_confusions(cm: np.ndarray, k: int = 8) -> list[dict]:
    """The k largest off-diagonal cells: (true class, predicted class, count, share of true)."""
    cm = np.asarray(cm)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(off, axis=None)[::-1][:k]
    out = []
    for flat in order:
        t, p = np.unravel_index(flat, cm.shape)
        if off[t, p] == 0:
            break
        out.append(
            {
                "true": CLASS_NAMES[t],
                "predicted": CLASS_NAMES[p],
                "count": int(off[t, p]),
                "share_of_true": float(off[t, p] / max(cm[t].sum(), 1)),
            }
        )
    return out


def summarize(values: list[float]) -> dict:
    """Mean and sample standard deviation (ddof=1) of fold or seed scores."""
    arr = np.asarray(values, dtype=float)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"values": arr.tolist(), "mean": float(arr.mean()), "std": std}


def _safe_auc(y: np.ndarray, score: np.ndarray) -> float | None:
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else None
