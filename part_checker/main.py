"""Unified CLI entry point orchestrating Problem Statement 1 and Problem Statement 2."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

from src.pipeline_ps1 import (
    add_common_cli_args,
    load_config,
    prepare_runtime,
    resolve_path,
    run_ps1_pipeline,
)
from src.pipeline_ps2 import run_ps2_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("part_checker")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CAD-to-Real Assembly Part Presence & Location Checker")
    add_common_cli_args(parser)
    parser.add_argument(
        "--problem-statement",
        type=str,
        default="all",
        choices=["1", "2", "all"],
        help="Run PS1 only ('1'), PS2 only ('2'), or both ('all', default)",
    )
    parser.add_argument(
        "--check-location",
        action="store_true",
        help="Explicitly enable PS2 location & misplaced-component verification",
    )
    parser.add_argument(
        "--px-per-mm",
        type=float,
        default=None,
        help="Optional verified camera scale (pixels per mm); omit when uncalibrated",
    )
    parser.add_argument(
        "--no-location-poc",
        action="store_true",
        help="Disable PS2 location verification",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    project_root = Path(__file__).resolve().parent
    cfg, data_dir, method, samples, deep_scorer = prepare_runtime(args, project_root)
    if not samples:
        logger.error("No samples discovered in %s", data_dir)
        return 1

    base_out = resolve_path(args.out or cfg["output_dir"], project_root)
    base_out.mkdir(parents=True, exist_ok=True)
    ps1_out = base_out / "ps1"
    ps2_out = base_out / "ps2"

    loc_enabled = bool(cfg.get("location_check", {}).get("enabled", True))
    run_ps1 = args.problem_statement in ("1", "all")
    if args.no_location_poc:
        run_ps2 = False
    elif args.problem_statement in ("2", "all") or args.check_location:
        run_ps2 = loc_enabled or args.check_location or args.problem_statement == "2"
    else:
        run_ps2 = False

    logger.info("Pipeline plan: PS1=%s (%s), PS2=%s (%s)", run_ps1, ps1_out, run_ps2, ps2_out)

    evals = {}
    if run_ps1:
        _, evals = run_ps1_pipeline(
            samples=samples,
            cfg=cfg,
            method=method,
            deep_scorer=deep_scorer,
            ps1_out_root=ps1_out,
            synthetic_test=bool(args.synthetic_test),
        )

    if run_ps2:
        run_ps2_pipeline(
            samples=samples,
            cfg=cfg,
            method=method,
            deep_scorer=deep_scorer,
            ps2_out_root=ps2_out,
            px_per_mm=args.px_per_mm,
            synthetic_test=bool(args.synthetic_test),
            precomputed=evals,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
