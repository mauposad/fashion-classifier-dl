"""The study as a sequence of stages, each reading the previous stage's artifacts.

ingest  -> data/raw/fashion_mnist.npz
eda     -> reports/eda.json, reports/figures/eda/*.png
train   -> reports/results.json, reports/figures/*.png (fits cached in models/cache)
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from ..config import PipelineConfig
from . import eda, ingest, train

log = logging.getLogger("fashion_dl")

STAGES: dict[str, Callable[..., object]] = {
    "ingest": ingest.run,
    "eda": eda.run,
    "train": train.run,
}


def run(cfg: PipelineConfig, stages: list[str] | None = None, quick: bool = False) -> None:
    for name in stages or list(STAGES):
        log.info("── stage: %s", name)
        start = time.perf_counter()
        if name == "train":
            STAGES[name](cfg, quick=quick)
        else:
            STAGES[name](cfg)
        log.info("   done in %.1fs", time.perf_counter() - start)
