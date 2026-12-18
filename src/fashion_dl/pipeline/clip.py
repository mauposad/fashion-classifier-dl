"""Optional stage – CLIP zero-shot baseline on the test set (needs the [clip] extra).

Writes reports/clip.json and reports/figures/clip_accuracy.png. Not part of
``fashion-dl all``; run it with ``fashion-dl clip``.
"""

from __future__ import annotations

import json
import logging
import time

import numpy as np

from .. import clip, data, plots
from ..config import PipelineConfig
from ..metrics import classification_metrics
from ..reference import NOTEBOOK

log = logging.getLogger("fashion_dl")


def run(cfg: PipelineConfig, quick: bool = False) -> dict:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as e:
        raise SystemExit("The clip stage needs the optional dependencies: make install-clip") from e
    split = data.load(cfg.paths.raw_npz)
    n = cfg.for_run(quick).study.n_test or len(split.y_test)
    x, y = split.x_test[:n], split.y_test[:n]
    cache = cfg.paths.cache_dir / "clip"
    cache.mkdir(parents=True, exist_ok=True)
    model = processor = None

    out = {"model": clip.MODEL_ID, "n_test": int(n), "variants": {}}
    for v in clip.VARIANTS:
        path = cache / f"{v.key}_{n}.npy"
        if path.exists():
            probs = np.load(path)
        else:
            if model is None:
                model, processor = clip.load_model()
            start = time.perf_counter()
            probs = clip.zero_shot_probs(clip.to_rgb(x, v.invert), clip.prompts(v.template),
                                         model, processor)  # fmt: skip
            np.save(path, probs)
            log.info("   %-34s %5.0fs", v.label, time.perf_counter() - start)
        m = classification_metrics(y, probs)
        out["variants"][v.key] = {
            "label": v.label,
            "template": v.template,
            "invert": v.invert,
            **m,
        }
        log.info("   %-34s acc=%.4f", v.label, m["accuracy"])
    out["notebook_accuracy"] = NOTEBOOK["clip_zero_shot_accuracy"]
    path = cfg.paths.reports_dir / "clip.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    plots.clip_accuracy(out, cfg.paths.figures_dir / "clip_accuracy.png")
    return out
