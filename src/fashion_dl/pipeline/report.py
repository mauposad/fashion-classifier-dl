"""Stage 4 – render the static HTML report (docs/index.html) for GitHub Pages.

A single self-contained page: results are embedded as JSON and drawn client-side
with Plotly (from its CDN). Image figures are copied to docs/assets/.
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import date
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .. import __version__
from ..config import PipelineConfig

log = logging.getLogger("fashion_dl")
TEMPLATES = Path(__file__).parent / "templates"
ASSETS = ("eda/samples.png", "eda/mean_images.png", "misclassified.png")


def derive(r: dict, eda: dict, clip: dict | None) -> dict:
    """Comparisons quoted in the narrative, computed so the text can't drift from the data."""
    cv, test = r["cv"], r["test"]
    cands = r["l2_search"]["candidates"]
    means = [c["accuracy"]["mean"] for c in cands]
    fold_sd = [c["accuracy"]["std"] for c in cands]
    d = {
        "cv_gap_ab": cv["cnn"]["accuracy"]["mean"] - cv["dense"]["accuracy"]["mean"],
        "test_gap_ab": test["cnn_tuned"]["accuracy"] - test["dense"]["accuracy"],
        "l2_range": max(means) - min(means),
        "l2_mean_fold_sd": sum(fold_sd) / len(fold_sd),
        "tuned_minus_default_test": test["cnn_tuned"]["accuracy"] - test["cnn"]["accuracy"],
        "top_confusions": test["cnn_tuned"]["top_confusions"][:5],
        "hardest": min(test["cnn_tuned"]["per_class"].items(), key=lambda kv: kv[1]["f1"]),
        "upper_body_pair": eda["most_similar_class_means"][0],
    }
    if "mlp" in cv:
        d["mlp_minus_cnn_cv"] = cv["mlp"]["accuracy"]["mean"] - cv["cnn"]["accuracy"]["mean"]
        d["mlp_minus_dense_cv"] = cv["mlp"]["accuracy"]["mean"] - cv["dense"]["accuracy"]["mean"]
    if "cnn_noaug" in cv:
        d["noaug_minus_aug_cv"] = (
            cv["cnn_noaug"]["accuracy"]["mean"] - cv["cnn"]["accuracy"]["mean"]
        )
    seeds = r.get("seed_repeats", {})
    if "cnn" in seeds and "cnn_tuned" in seeds:
        d["seed_sd_cnn"] = max(seeds["cnn"]["std"], seeds["cnn_tuned"]["std"])
        d["seed_mean_diff"] = seeds["cnn_tuned"]["mean"] - seeds["cnn"]["mean"]
    if clip:
        vs = clip["variants"]
        best = max(vs.values(), key=lambda v: v["accuracy"])
        d["clip_lab"] = vs["lab"]["accuracy"]
        d["clip_best"] = best
    return d


def build_context(r: dict, eda: dict, clip: dict | None) -> dict:
    payload = {"results": r, "eda": eda, "clip": clip}
    return {
        "r": r,
        "eda": eda,
        "clip": clip,
        "d": derive(r, eda, clip),
        "nb": r["notebook"],
        "data_json": json.dumps(payload, separators=(",", ":")),
        "version": __version__,
        "generated": date.today().isoformat(),
    }


def render(context: dict) -> str:
    env = Environment(
        loader=FileSystemLoader(TEMPLATES),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )

    def num(fmt):
        return lambda v, *a: "—" if v is None else fmt(v, *a)

    env.filters["pct"] = num(lambda v, n=1: f"{100 * v:.{n}f}%")
    env.filters["pp"] = num(lambda v, n=1: f"{100 * v:+.{n}f} pp")
    env.filters["ppu"] = num(lambda v, n=1: f"{100 * v:.{n}f} pp")
    env.filters["f3"] = num(lambda v: f"{v:.3f}")
    env.filters["sci"] = num(lambda v: f"{v:.1e}")
    env.filters["mins"] = num(lambda s: f"{s / 60:.0f} min" if s >= 60 else f"{s:.0f} s")
    return env.get_template("report.html.j2").render(**context)


def run(cfg: PipelineConfig) -> Path:
    for p in (cfg.paths.eda_json, cfg.paths.results_json):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found – run the 'eda' and 'train' stages first.")
    clip_json = cfg.paths.reports_dir / "clip.json"
    context = build_context(
        json.loads(cfg.paths.results_json.read_text()),
        json.loads(cfg.paths.eda_json.read_text()),
        json.loads(clip_json.read_text()) if clip_json.exists() else None,
    )
    site = cfg.paths.site_dir
    (site / "assets").mkdir(parents=True, exist_ok=True)
    for rel in ASSETS:
        src = cfg.paths.figures_dir / rel
        if src.exists():
            shutil.copyfile(src, site / "assets" / Path(rel).name)
    out = site / "index.html"
    out.write_text(render(context))
    (site / ".nojekyll").touch()
    log.info("   wrote %s (%.0f KB)", out, out.stat().st_size / 1024)
    return out
