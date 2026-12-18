"""Load the pipeline configuration from TOML."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

from . import SEED

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "pipeline.toml"


@dataclass(frozen=True)
class Paths:
    raw_npz: Path
    cache_dir: Path
    reports_dir: Path
    site_dir: Path

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def results_json(self) -> Path:
        return self.reports_dir / "results.json"

    @property
    def eda_json(self) -> Path:
        return self.reports_dir / "eda.json"


@dataclass(frozen=True)
class StudyConfig:
    epochs: int = 5
    batch_size: int = 128
    n_splits: int = 3
    cv_models: tuple[str, ...] = ("dense", "cnn")
    n_candidates: int = 5
    log10_low: float = -5.0
    log10_high: float = -1.0
    default_l2: float = 5e-4
    extra_cv_models: tuple[str, ...] = ()
    extra_test_models: tuple[str, ...] = ()
    seed_repeats: int = 1
    long_epochs: int = 0
    long_models: tuple[str, ...] = ()
    long_val_size: int = 10_000
    n_train: int | None = None  # subsample sizes (quick mode); None = full dataset
    n_test: int | None = None


@dataclass(frozen=True)
class PipelineConfig:
    seed: int
    paths: Paths
    study: StudyConfig
    quick_study: StudyConfig

    def with_cache_dir(self, cache_dir: Path | str) -> PipelineConfig:
        """Redirect the fit cache, e.g. to persistent storage on a hosted notebook."""
        return replace(self, paths=replace(self.paths, cache_dir=Path(cache_dir)))

    def for_run(self, quick: bool) -> PipelineConfig:
        """The config to execute: the full study, or its --quick smoke-test variant."""
        return replace(self, study=self.quick_study) if quick else self


def load_config(path: Path | str = DEFAULT_CONFIG, root: Path = ROOT) -> PipelineConfig:
    raw = tomllib.loads(Path(path).read_text())
    paths = Paths(**{k: root / v for k, v in raw["paths"].items()})
    ext = raw.get("extended", {})
    study = StudyConfig(
        **raw.get("train", {}),
        n_splits=raw["cv"]["n_splits"],
        cv_models=tuple(raw["cv"]["models"]),
        **raw["l2_search"],
        extra_cv_models=tuple(ext.get("cv_models", ())),
        extra_test_models=tuple(ext.get("test_models", ())),
        seed_repeats=ext.get("seed_repeats", 1),
        long_epochs=ext.get("long_epochs", 0),
        long_models=tuple(ext.get("long_models", ())),
        long_val_size=ext.get("long_val_size", 10_000),
    )
    return PipelineConfig(
        seed=raw.get("seed", SEED),
        paths=paths,
        study=study,
        quick_study=replace(study, **raw.get("quick", {})),
    )
