"""Command-line entry point.

fashion-dl                 # run every stage
fashion-dl ingest train    # run selected stages
fashion-dl all --quick     # 1-epoch smoke run on a small subsample
fashion-dl clip            # optional CLIP zero-shot baseline (needs the [clip] extra)
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from .config import DEFAULT_CONFIG, load_config  # noqa: E402
from .pipeline import EXTRA_STAGES, STAGES, run  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="fashion-dl", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument(
        "stages",
        nargs="*",
        metavar="STAGE",
        help=f"stages to run, in order: all, {', '.join(STAGES)} (default: all); "
        f"optional: {', '.join(EXTRA_STAGES)}",
    )
    p.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument(
        "--quick", action="store_true", help="smoke run: small subsample, 1 epoch per fit"
    )
    args = p.parse_args(argv)
    unknown = set(args.stages) - {"all", *STAGES, *EXTRA_STAGES}
    if unknown:
        p.error(f"unknown stage(s): {', '.join(sorted(unknown))}")

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("fashion_dl").setLevel(logging.INFO)
    if not args.stages or "all" in args.stages:
        extra = [s for s in args.stages if s in EXTRA_STAGES]
        stages = [*STAGES, *extra]
    else:
        stages = args.stages
    run(load_config(args.config), stages, quick=args.quick)


if __name__ == "__main__":
    main()
