"""Problem Statement 2 pipeline: CAD-to-Real location, relocation, boundary & surface verification."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

from src.io_utils import SamplePaths, extract_clean_part_masks, load_bgr_image, load_part_map, load_stencil_mask
from src.location_check import verify_assembly_locations
from src.pipeline_ps1 import PS1SampleEvaluation, evaluate_sample_ps1
from src.presence_deep import DeepPresenceScorer
from src.visualize_ps2 import save_location_verification_panel

logger = logging.getLogger("part_checker.ps2")


def run_ps2_sample(
    sample: SamplePaths,
    cfg: Dict[str, Any],
    method: str,
    deep_scorer: Optional[DeepPresenceScorer],
    ps2_out_root: Path,
    px_per_mm: Optional[float] = None,
    precomputed_ps1: Optional[PS1SampleEvaluation] = None,
    real_override: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Run PS2 location, orientation, boundary, and surface anomaly checks for one sample."""
    sample_out = ps2_out_root / sample.sample_id
    sample_out.mkdir(parents=True, exist_ok=True)

    eval_res = precomputed_ps1
    if eval_res is None:
        eval_res = evaluate_sample_ps1(sample, cfg, method, deep_scorer, real_override=real_override)

    if eval_res is None:
        logger.warning(
            "[PS2] Skipping incomplete sample '%s'; missing: %s",
            sample.sample_id,
            ", ".join(sample.missing_files),
        )
        err_payload = {
            "sample_id": sample.sample_id,
            "status": "MISSING_FILES",
            "missing_files": sample.missing_files,
            "components": [],
        }
        with open(sample_out / "location_results.json", "w", encoding="utf-8") as f:
            json.dump(err_payload, f, indent=2)
        return []

    loc_results = verify_assembly_locations(
        align_res=eval_res.align_res,
        real_bgr=eval_res.real_bgr,
        parts_meta=eval_res.parts_meta,
        ps1_records=eval_res.part_records,
        cfg=cfg,
        deep_scorer=deep_scorer,
        px_per_mm=px_per_mm,
    )

    loc_dicts: List[Dict[str, Any]] = []
    location_rows: List[Dict[str, Any]] = []
    for lr in loc_results:
        d = asdict(lr)
        loc_dicts.append(d)
        location_rows.append(
            {
                "sample_id": sample.sample_id,
                "part_name": lr.part_name,
                "stencil_value": lr.stencil_value,
                "status": lr.status,
                "confidence": lr.confidence,
                "ps1_label": lr.ps1_label,
                "ps1_score": lr.ps1_score,
                "expected_cx": lr.expected_centroid_xy[0] if lr.expected_centroid_xy else None,
                "expected_cy": lr.expected_centroid_xy[1] if lr.expected_centroid_xy else None,
                "actual_cx": lr.actual_centroid_xy[0] if lr.actual_centroid_xy else None,
                "actual_cy": lr.actual_centroid_xy[1] if lr.actual_centroid_xy else None,
                "dx_px": lr.dx_px,
                "dy_px": lr.dy_px,
                "euclidean_offset_px": lr.euclidean_offset_px,
                "rel_offset_part_size": lr.relative_offset_part_size,
                "rel_offset_assembly_diag": lr.relative_offset_assembly_diag,
                "direction": lr.direction,
                "iou": lr.iou,
                "tolerance_px": lr.tolerance_px,
                "within_tolerance": lr.within_tolerance,
                "orientation_error_deg": lr.orientation_error_deg,
                "orientation_within_tolerance": lr.orientation_within_tolerance,
                "boundary_shift_px": lr.boundary_shift_px,
                "boundary_within_tolerance": lr.boundary_within_tolerance,
                "surface_anomaly_detected": lr.surface_anomaly_detected,
                "surface_dL_med": lr.surface_dL_med,
                "matched_candidate_id": lr.matched_candidate_id,
                "match_cost": lr.match_cost,
                "reason": lr.reason,
            }
        )

    loc_counts = {
        "total_parts": len(loc_dicts),
        "present_correct_location": sum(1 for r in loc_dicts if r["status"] == "PRESENT_CORRECT_LOCATION"),
        "misplaced": sum(1 for r in loc_dicts if r["status"] == "MISPLACED"),
        "absent": sum(1 for r in loc_dicts if r["status"] == "ABSENT"),
        "occluded": sum(1 for r in loc_dicts if r["status"] == "OCCLUDED"),
        "uncertain": sum(1 for r in loc_dicts if r["status"] == "UNCERTAIN"),
    }
    loc_payload = {
        "sample_id": sample.sample_id,
        "calibration_available": bool(px_per_mm and px_per_mm > 0),
        "px_per_mm": px_per_mm,
        "counts": loc_counts,
        "components": loc_dicts,
    }
    with open(sample_out / "location_results.json", "w", encoding="utf-8") as f:
        json.dump(loc_payload, f, indent=2)

    save_location_verification_panel(
        sample.sample_id,
        eval_res.real_bgr,
        eval_res.align_res.aligned_cad,
        loc_dicts,
        sample_out / "location_verification.png",
    )
    logger.info("[%s] PS2 Location check: %s", sample.sample_id, loc_counts)
    return location_rows


def run_ps2_synthetic_checks(
    samples: List[SamplePaths],
    cfg: Dict[str, Any],
    method: str,
    deep_scorer: Optional[DeepPresenceScorer],
    ps2_out_root: Path,
    px_per_mm: Optional[float] = None,
    precomputed_erasure: Optional[PS1SampleEvaluation] = None,
) -> None:
    """Run PS2 synthetic checks (erasure -> ABSENT, displacement -> MISPLACED) under ``ps2_out_root``."""
    base_sample = next((s for s in samples if s.sample_id == "Sample1_BG_00" and s.is_complete), None)
    if base_sample is None:
        base_sample = next((s for s in samples if s.is_complete), None)
    if base_sample is None:
        logger.warning("No complete sample found for PS2 synthetic checks.")
        return

    real_bgr = load_bgr_image(base_sample.real_path)  # type: ignore[arg-type]
    mask = load_stencil_mask(base_sample.mask_path)  # type: ignore[arg-type]
    parts_meta = load_part_map(base_sample.json_path)  # type: ignore[arg-type]
    specs, clean_masks = extract_clean_part_masks(mask, parts_meta)

    target_spec = next(
        (s for s in specs if s.visible and "020" in s.name),
        next((s for s in specs if s.visible and 5000 <= s.cleaned_area <= 50000), None),
    )
    if target_spec is None:
        return

    # 1. Pure erasure test -> expects ABSENT
    erase_mask = cv2.dilate(clean_masks[target_spec.stencil_value], np.ones((19, 19), np.uint8))
    synthetic_real = cv2.inpaint(real_bgr, erase_mask * 255, inpaintRadius=15, flags=cv2.INPAINT_TELEA)

    syn_sample = SamplePaths(
        sample_id="Synthetic_SanityCheck",
        real_path=base_sample.real_path,
        cad_path=base_sample.cad_path,
        mask_path=base_sample.mask_path,
        json_path=base_sample.json_path,
    )
    erase_rows = run_ps2_sample(
        syn_sample,
        cfg,
        method,
        deep_scorer,
        ps2_out_root,
        px_per_mm=px_per_mm,
        precomputed_ps1=precomputed_erasure,
        real_override=synthetic_real,
    )
    target_row = next((r for r in erase_rows if r["stencil_value"] == target_spec.stencil_value), None)
    if target_row:
        logger.info(
            "PS2 Synthetic erasure check '%s' (sv=%d) -> ps2=%s",
            target_spec.name,
            target_spec.stencil_value,
            target_row["status"],
        )

    # 2. Controlled displacement test -> erase original and paste bolt elsewhere on front plate -> expects MISPLACED
    patch_mask = cv2.dilate(clean_masks[target_spec.stencil_value], np.ones((15, 15), np.uint8)) > 0
    ys, xs = np.where(patch_mask)
    displaced_real = cv2.inpaint(real_bgr, (patch_mask.astype(np.uint8) * 255), 15, cv2.INPAINT_TELEA)
    shift_x, shift_y = 360, -100
    ny = np.clip(ys + shift_y, 0, displaced_real.shape[0] - 1)
    nx = np.clip(xs + shift_x, 0, displaced_real.shape[1] - 1)
    displaced_real[ny, nx] = real_bgr[ys, xs]

    disp_sample = SamplePaths(
        sample_id="Synthetic_DisplacedBolt",
        real_path=base_sample.real_path,
        cad_path=base_sample.cad_path,
        mask_path=base_sample.mask_path,
        json_path=base_sample.json_path,
    )
    disp_rows = run_ps2_sample(
        disp_sample,
        cfg,
        method,
        deep_scorer,
        ps2_out_root,
        px_per_mm=px_per_mm,
        real_override=displaced_real,
    )
    disp_row = next((r for r in disp_rows if r["stencil_value"] == target_spec.stencil_value), None)
    if disp_row:
        logger.info(
            "PS2 Synthetic displacement check '%s' (sv=%d, shift=(%d,%d)) -> ps2=%s (offset=%s px)",
            target_spec.name,
            target_spec.stencil_value,
            shift_x,
            shift_y,
            disp_row["status"],
            disp_row["euclidean_offset_px"],
        )


def run_ps2_pipeline(
    samples: List[SamplePaths],
    cfg: Dict[str, Any],
    method: str,
    deep_scorer: Optional[DeepPresenceScorer],
    ps2_out_root: Path,
    px_per_mm: Optional[float] = None,
    synthetic_test: bool = False,
    precomputed: Optional[Dict[str, PS1SampleEvaluation]] = None,
) -> List[Dict[str, Any]]:
    """Run Problem Statement 2 across all samples and save ``location_summary.csv``."""
    ps2_out_root.mkdir(parents=True, exist_ok=True)
    evals = precomputed or {}
    all_loc_rows: List[Dict[str, Any]] = []

    for sample in samples:
        loc_rows = run_ps2_sample(
            sample,
            cfg,
            method,
            deep_scorer,
            ps2_out_root,
            px_per_mm=px_per_mm,
            precomputed_ps1=evals.get(sample.sample_id),
        )
        all_loc_rows.extend(loc_rows)

    if synthetic_test:
        run_ps2_synthetic_checks(
            samples,
            cfg,
            method,
            deep_scorer,
            ps2_out_root,
            px_per_mm=px_per_mm,
            precomputed_erasure=evals.get("Synthetic_SanityCheck"),
        )

    if all_loc_rows:
        loc_df = pd.DataFrame(all_loc_rows)
        loc_csv = ps2_out_root / "location_summary.csv"
        loc_df.to_csv(loc_csv, index=False)
        logger.info("Saved PS2 location summary CSV to %s (%d rows)", loc_csv, len(loc_df))

    return all_loc_rows
