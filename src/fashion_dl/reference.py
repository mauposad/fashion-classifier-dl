"""Numbers recorded by the original coursework notebook, kept for the replication check.

The notebook did not fix TensorFlow's global seed, so a rerun is expected to land
close to, but not exactly on, these values.
"""

NOTEBOOK = {
    "cv": {
        "dense": {"accuracy": [0.6139, 0.6363, 0.6296], "auc": [0.9510, 0.9493, 0.9535]},
        "cnn": {"accuracy": [0.8594, 0.8708, 0.8455], "auc": [0.9908, 0.9915, 0.9884]},
    },
    "l2_search": [
        {"l2": 1.0765e-5, "mean_accuracy": 0.8649},
        {"l2": 3.50e-4, "mean_accuracy": 0.8597},
        {"l2": 2.1e-5, "mean_accuracy": 0.8574},
        {"l2": 9.81e-4, "mean_accuracy": 0.8527},
        {"l2": 6.24e-4, "mean_accuracy": 0.8482},
    ],
    "test": {
        "dense": {"accuracy": 0.7037, "auc_macro_ovr": 0.9556},
        "cnn": {"accuracy": 0.8579, "auc_macro_ovr": 0.9885},
        "cnn_tuned": {"accuracy": 0.8590, "auc_macro_ovr": 0.9879},
    },
    "clip_zero_shot_accuracy": 0.6147,
}
