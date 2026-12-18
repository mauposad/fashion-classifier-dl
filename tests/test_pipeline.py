import json

import numpy as np
import pytest

from fashion_dl import cli
from fashion_dl.config import load_config

CONFIG = """
seed = 7
[paths]
raw_npz = "data/raw/fm.npz"
cache_dir = "models/cache"
reports_dir = "reports"
site_dir = "docs"
[train]
epochs = 1
batch_size = 16
[cv]
n_splits = 2
models = ["dense", "cnn"]
[l2_search]
n_candidates = 2
log10_low = -5.0
log10_high = -3.0
default_l2 = 5e-4
[extended]
cv_models = ["mlp"]
test_models = ["mlp"]
seed_repeats = 2
long_epochs = 2
long_models = ["dense"]
long_val_size = 20
[quick]
n_train = 40
n_test = 20
"""


@pytest.fixture
def project(tmp_path, tiny_split):
    (tmp_path / "data" / "raw").mkdir(parents=True)
    np.savez_compressed(tmp_path / "data" / "raw" / "fm.npz", **tiny_split.__dict__)
    cfg_path = tmp_path / "pipeline.toml"
    cfg_path.write_text(CONFIG)
    return tmp_path, cfg_path


def test_train_stage_end_to_end(project, monkeypatch):
    root, cfg_path = project
    monkeypatch.setattr("fashion_dl.cli.load_config", lambda p: load_config(p, root=root))
    cli.main(["ingest", "eda", "train", "-c", str(cfg_path), "--quick"])

    eda = json.loads((root / "reports" / "eda.json").read_text())
    assert set(eda["train_counts"].values()) == {6}
    assert eda["majority_baseline_accuracy"] == pytest.approx(0.1)
    assert (root / "reports" / "figures" / "eda" / "samples.png").stat().st_size > 0

    r = json.loads((root / "reports" / "results.json").read_text())
    assert r["meta"]["quick"] is True and r["meta"]["n_train"] == 40
    assert set(r["cv"]) == {"dense", "cnn", "mlp"}
    assert len(r["cv"]["dense"]["accuracy"]["values"]) == 2
    assert len(r["l2_search"]["candidates"]) == 2
    assert r["l2_search"]["best_l2"] in [c["l2"] for c in r["l2_search"]["candidates"]]
    assert set(r["test"]) == {"dense", "cnn", "cnn_tuned", "mlp"}
    assert r["test"]["cnn"]["params"] == 220_874
    assert np.array(r["test"]["dense"]["confusion_matrix"]).sum() == 20
    assert r["seed_repeats"]["cnn"]["seeds"] == 2
    assert len(r["long_training"]["dense"]["history"]["val_accuracy"]) == 2
    assert r["notebook"]["test"]["cnn_tuned"]["accuracy"] == pytest.approx(0.859)

    figs = root / "reports" / "figures"
    for name in ("cv_comparison", "l2_search", "test_accuracy", "confusion_cnn_tuned",
                 "per_class_f1", "misclassified", "learning_curves"):  # fmt: skip
        assert (figs / f"{name}.png").stat().st_size > 0

    cli.main(["report", "-c", str(cfg_path)])
    html = (root / "docs" / "index.html").read_text()
    assert "Key findings" in html and "report-data" in html
    assert (root / "docs" / ".nojekyll").exists()
    assert (root / "docs" / "assets" / "misclassified.png").exists()

    # second run is served from the cache and reproduces the same numbers
    cli.main(["train", "-c", str(cfg_path), "--quick"])
    again = json.loads((root / "reports" / "results.json").read_text())
    assert again["test"] == r["test"]


def test_cli_rejects_unknown_stage():
    with pytest.raises(SystemExit):
        cli.main(["deploy"])
