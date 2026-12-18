"""Render every results figure from reports/results.json (no training)."""

from __future__ import annotations

from pathlib import Path

from .. import plots


def render(results: dict, x_test_raw, figures_dir: Path) -> list[Path]:
    r, out = results, figures_dir
    paths = [
        plots.cv_comparison(r["cv"], out / "cv_comparison.png"),
        plots.l2_search(r["l2_search"], r["cv"].get("cnn"), out / "l2_search.png"),
        plots.test_summary(
            r["test"], r["seed_repeats"], r["notebook"]["test"], out / "test_accuracy.png"
        ),
        plots.confusion(
            r["test"]["cnn_tuned"]["confusion_matrix"],
            f"Tuned CNN, test set ({r['test']['cnn_tuned']['accuracy']:.1%} accurate):"
            " where the mistakes go",
            out / "confusion_cnn_tuned.png",
        ),
        plots.confusion(
            r["test"]["dense"]["confusion_matrix"],
            "Model A (dense 5-4) on the test set",
            out / "confusion_dense.png",
        ),
        plots.per_class_f1(r["test"], ["dense", "mlp", "cnn_tuned"], out / "per_class_f1.png"),
        plots.misclassified(
            x_test_raw, r["misclassified"]["most_confident"], out / "misclassified.png"
        ),
    ]
    if r["long_training"]:
        paths.append(
            plots.learning_curves(
                r["long_training"], r["meta"]["epochs"], out / "learning_curves.png"
            )
        )
    return paths
