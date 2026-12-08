"""Standalone CLI entry point for Problem Statement 2 (Location, Orientation, Boundary & Surface Verification)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

from src.pipeline_ps1 import add_common_cli_args, prepare_runtime, resolve_path
from src.pipeline_ps2 import run_ps2_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("part_checker.ps2_main")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Problem Statement 2: CAD-to-Real Location, Relocation, Orientation, Boundary & Anomaly Checker"
    )
    add_common_cli_args(parser)
    parser.add_argument(
        "--px-per-mm",
        type=float,
        default=None,
        help="Optional verified camera scale (pixels per mm); omit when uncalibrated",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    project_root = Path(__file__).resolve().parent
    cfg, data_dir, method, samples, deep_scorer = prepare_runtime(args, project_root)
    if not samples:
        logger.error("No samples discovered in %s", data_dir)
        return 1

    ps2_out = (
        resolve_path(args.out, project_root)
        if args.out
        else resolve_path(cfg.get("ps2_output_dir", f"{cfg['output_dir']}/ps2"), project_root)
    )
    run_ps2_pipeline(
        samples=samples,
        cfg=cfg,
        method=method,
        deep_scorer=deep_scorer,
        ps2_out_root=ps2_out,
        px_per_mm=args.px_per_mm,
        synthetic_test=bool(args.synthetic_test),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
