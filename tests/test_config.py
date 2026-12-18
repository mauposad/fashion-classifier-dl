from fashion_dl.config import DEFAULT_CONFIG, load_config


def test_default_config_matches_lab():
    cfg = load_config(DEFAULT_CONFIG)
    s = cfg.study
    assert cfg.seed == 2027
    assert (s.epochs, s.batch_size, s.n_splits, s.n_candidates) == (5, 128, 3, 5)
    assert s.cv_models == ("dense", "cnn")
    assert s.default_l2 == 5e-4
    assert s.n_train is None


def test_quick_variant_is_small():
    cfg = load_config(DEFAULT_CONFIG).for_run(quick=True)
    assert cfg.study.epochs == 1
    assert cfg.study.n_train and cfg.study.n_train <= 5000
    assert cfg.study.cv_models == ("dense", "cnn")  # same study shape, smaller data


def test_paths_are_absolute(tmp_path):
    cfg = load_config(DEFAULT_CONFIG, root=tmp_path)
    assert cfg.paths.results_json == tmp_path / "reports" / "results.json"


def test_with_cache_dir(tmp_path):
    cfg = load_config(DEFAULT_CONFIG).with_cache_dir(tmp_path / "drive")
    assert cfg.paths.cache_dir == tmp_path / "drive"
    assert cfg.for_run(quick=True).paths.cache_dir == tmp_path / "drive"
