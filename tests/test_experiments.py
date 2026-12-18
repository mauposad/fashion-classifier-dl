import numpy as np
import pytest

from fashion_dl import experiments, metrics
from fashion_dl.data import N_CLASSES, one_hot, scale


def test_l2_candidates_reproduce_lab_values():
    # the five values printed by the original lab (seed 2027, 10**U(-5, -1))
    got = experiments.l2_candidates(2027, 5, -5, -1)
    expected = [1.0765e-5, 3.50e-4, 2.1e-5, 9.81e-4, 6.24e-4]
    np.testing.assert_allclose(got, expected, rtol=0.02)


def test_stratified_folds_are_balanced_and_disjoint(tiny_split):
    folds = experiments.stratified_folds(tiny_split.y_train, 3, seed=2027)
    assert len(folds) == 3
    all_val = np.concatenate([va for _, va in folds])
    assert sorted(all_val) == list(range(len(tiny_split.y_train)))
    for tr, va in folds:
        assert not set(tr) & set(va)
        assert set(np.bincount(tiny_split.y_train[va])) == {2}


def test_model_specs():
    specs = experiments.model_specs(5e-4)
    assert "cnn_tuned" not in specs
    specs = experiments.model_specs(5e-4, tuned_l2=1e-5)
    assert specs["cnn_tuned"].kwargs == {"l2": 1e-5}
    assert specs["cnn_noaug"].kwargs["augment"] is False


def test_fit_and_score_caches(tmp_path, tiny_split):
    cache = experiments.Cache(tmp_path)
    spec = experiments.model_specs(5e-4)["dense"]
    x, y = scale(tiny_split.x_train), one_hot(tiny_split.y_train)
    kw = dict(epochs=1, batch_size=16, seed=0, cache=cache, tag="t", keep_probs=True)
    first, probs = experiments.fit_and_score(spec, x, y, x[:10], y[:10], **kw)
    assert probs.shape == (10, N_CLASSES)
    assert 0.0 <= first["accuracy"] <= 1.0
    calls = []
    again, probs2 = experiments.fit_and_score(
        spec, x, y, x[:10], y[:10], **kw, on_model=calls.append
    )
    assert calls == []  # served from cache, no training
    assert again == first
    np.testing.assert_array_equal(probs, probs2)


def test_cross_validate_tracks_folds(tiny_split):
    spec = experiments.model_specs(5e-4)["dense"]
    x, y = scale(tiny_split.x_train), one_hot(tiny_split.y_train)
    folds = experiments.stratified_folds(tiny_split.y_train, 3, seed=0)
    out = experiments.cross_validate(
        spec, x, y, folds, epochs=1, batch_size=16, seed=0, cache=experiments.Cache(None)
    )
    assert len(out) == 3 and all("auc" in m for m in out)


def test_classification_metrics_perfect_and_confused():
    y = np.repeat(np.arange(N_CLASSES), 5)
    probs = np.eye(N_CLASSES)[y] * 0.9 + 0.01
    m = metrics.classification_metrics(y, probs)
    assert m["accuracy"] == 1.0 and m["auc_macro_ovr"] == pytest.approx(1.0)
    assert m["top_confusions"] == []
    # make every Shirt (6) predicted as T-shirt/top (0)
    probs[y == 6] = np.eye(N_CLASSES)[0]
    m = metrics.classification_metrics(y, probs)
    assert m["per_class"]["Shirt"]["recall"] == 0.0
    top = m["top_confusions"][0]
    assert (top["true"], top["predicted"], top["count"]) == ("Shirt", "T-shirt/top", 5)
    assert top["share_of_true"] == 1.0


def test_summarize_uses_sample_std():
    s = metrics.summarize([0.8, 0.9])
    assert s["mean"] == pytest.approx(0.85)
    assert s["std"] == pytest.approx(np.std([0.8, 0.9], ddof=1))
    assert metrics.summarize([0.5])["std"] == 0.0
