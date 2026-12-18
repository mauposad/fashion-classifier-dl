import tomllib
from pathlib import Path

import fashion_dl

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_version_matches_pyproject():
    with PYPROJECT.open("rb") as fh:
        meta = tomllib.load(fh)
    assert fashion_dl.__version__ == meta["project"]["version"]


def test_package_has_docstring():
    assert fashion_dl.__doc__
