"""Stage 1 – download Fashion-MNIST once, cache it as .npz and validate it."""

from __future__ import annotations

import logging

from .. import data
from ..config import PipelineConfig

log = logging.getLogger("fashion_dl")


def run(cfg: PipelineConfig) -> data.Split:
    split = data.load(data.download(cfg.paths.raw_npz))
    log.info(
        "   train %s · test %s · %d classes",
        split.x_train.shape,
        split.x_test.shape,
        len(set(split.y_train.tolist())),
    )
    return split
