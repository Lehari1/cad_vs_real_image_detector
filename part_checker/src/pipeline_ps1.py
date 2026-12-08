"""Problem Statement 1 pipeline: CAD-to-Real component presence/absence detection."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import yaml

from src.alignment import AlignmentResult, align_cad_to_real
from src.ensemble import decide_part_presence
from src.io_utils import (
    SamplePaths,
    discover_samples,
    extract_clean_part_masks,
    load_bgr_image,
    load_part_map,
    load_stencil_mask,
)
from src.presence_classical import score_part_classical
from src.presence_deep import DeepPresenceScorer
from src.visualize_ps1 import save_sample_visualizations, save_score_distribution_plot

logger = logging.getLogger("part_checker.ps1")


def load_config(config_path: Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path_str: str, base_dir: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (base_dir / p).resolve()


@dataclass
class PS1SampleEvaluation:
    """In-memory PS1 outputs for one sample (shared cleanly with PS2 when both run)."""

    sample: SamplePaths
    real_bgr: np.ndarray
    align_res: AlignmentResult
    parts_meta: List[Dict[str, Any]]
    clean_masks: Dict[int, np.ndarray]
    part_records: List[Dict[str, Any]]
    summary_rows: List[Dict[str, Any]]


def evaluate_sample_ps1(
    sample: SamplePaths,
    cfg: Dict[str, Any],
    method: str,
    deep_scorer: Optional[DeepPresenceScorer],
    real_override: Optional[np.ndarray] = None,
) -> Optional[PS1SampleEvaluation]:
    """Run alignment and PS1 scoring for one sample without writing to disk."""
    if not sample.is_complete and real_override is None:
        return None

    real_bgr = (
        real_override if real_override is not None else load_bgr_image(sample.real_path)  # type: ignore[arg-type]
    )
    cad_bgr = load_bgr_image(sample.cad_path)  # type: ignore[arg-type]
    stencil_mask = load_stencil_mask(sample.mask_path)  # type: ignore[arg-type]
    parts_meta = load_part_map(sample.json_path)  # type: ignore[arg-type]

    align_res = align_cad_to_real(cad_bgr, stencil_mask, real_bgr, cfg.get("alignment", {}))
    logger.info(
        "[%s] Alignment: %s (edge_recall: %.3f -> %.3f)",
        sample.sample_id,
        align_res.method_used,
        align_res.edge_recall_before,
        align_res.edge_recall_after,
    )

    mask_cfg = cfg.get("mask", {})
    specs, clean_masks = extract_clean_part_masks(
        align_res.aligned_mask,
        parts_meta,
        opening_kernel_size=int(mask_cfg.get("opening_kernel_size", 3)),
        min_visible_pixels=int(mask_cfg.get("min_visible_pixels", 100)),
    )

    part_records: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for spec in specs:
        sv = spec.stencil_value
        c_score_obj = None
        d_score_obj = None

        if spec.visible and spec.bbox_xyxy is not None:
            pmask = clean_masks[sv]
            if method in ("classical", "ensemble"):
                c_score_obj = score_part_classical(
                    align_res.aligned_cad,
                    real_bgr,
                    pmask,
                    spec.bbox_xyxy,
                    cfg.get("classical", {}),
                    assembly_mask=(align_res.aligned_mask > 0),
                )
            if method in ("deep", "ensemble") and deep_scorer is not None:
                d_score_obj = deep_scorer.score_part(
                    align_res.aligned_cad, real_bgr, pmask, spec.bbox_xyxy
                )

        decision = decide_part_presence(
            visible=spec.visible,
            method=method,
            classical_score=c_score_obj.score if c_score_obj else None,
            deep_score=d_score_obj.score if d_score_obj else None,
            cfg=cfg,
        )

        rec = {
            "name": spec.name,
            "stencil_value": sv,
            "raw_area": spec.raw_area,
            "cleaned_area": spec.cleaned_area,
            "visible_in_cad": spec.visible,
            "bbox_xyxy": list(spec.bbox_xyxy) if spec.bbox_xyxy else None,
            "label": decision.label,
            "final_score": decision.final_score,
            "confidence": decision.confidence,
            "classical": asdict(c_score_obj) if c_score_obj else None,
            "deep": asdict(d_score_obj) if d_score_obj else None,
        }
        part_records.append(rec)

        summary_rows.append(
            {
                "sample_id": sample.sample_id,
                "part_name": spec.name,
                "stencil_value": sv,
                "raw_area_px": spec.raw_area,
                "cleaned_area_px": spec.cleaned_area,
                "visible_in_cad": spec.visible,
                "label": decision.label,
                "confidence": decision.confidence,
                "classical_score": decision.classical_score,
                "deep_score": decision.deep_score,
                "ensemble_score": decision.final_score if method == "ensemble" else None,
                "final_score": decision.final_score,
                "edge_recall": c_score_obj.edge_recall if c_score_obj else None,
                "grad_corr": c_score_obj.grad_corr if c_score_obj else None,
                "ssim": c_score_obj.ssim if c_score_obj else None,
                "fg_contrast": c_score_obj.fg_contrast if c_score_obj else None,
                "deep_pooled_cos": d_score_obj.pooled_cosine if d_score_obj else None,
                "deep_spatial_cos": d_score_obj.spatial_cosine if d_score_obj else None,
            }
        )

    return PS1SampleEvaluation(
        sample=sample,
        real_bgr=real_bgr,
        align_res=align_res,
        parts_meta=parts_meta,
        clean_masks=clean_masks,
        part_records=part_records,
        summary_rows=summary_rows,
    )


def save_ps1_sample_outputs(
    sample: SamplePaths,
    eval_res: Optional[PS1SampleEvaluation],
    method: str,
    ps1_out_root: Path,
    real_is_override: bool = False,
) -> List[Dict[str, Any]]:
    """Persist strictly PS1 JSON and PNG outputs under ``ps1_out_root / sample_id``."""
    sample_out = ps1_out_root / sample.sample_id
    sample_out.mkdir(parents=True, exist_ok=True)

    if eval_res is None:
        logger.warning(
            "[PS1] Skipping incomplete sample '%s'; missing: %s",
            sample.sample_id,
            ", ".join(sample.missing_files),
        )
        err_payload = {
            "sample_id": sample.sample_id,
            "status": "MISSING_FILES",
            "missing_files": sample.missing_files,
            "parts": [],
        }
        with open(sample_out / "results.json", "w", encoding="utf-8") as f:
            json.dump(err_payload, f, indent=2)
        return []

    counts = {
        "total_parts": len(eval_res.part_records),
        "visible_parts": sum(1 for r in eval_res.part_records if r["visible_in_cad"]),
        "present": sum(1 for r in eval_res.part_records if r["label"] == "PRESENT"),
        "absent": sum(1 for r in eval_res.part_records if r["label"] == "ABSENT"),
        "occluded": sum(1 for r in eval_res.part_records if r["label"] == "OCCLUDED"),
    }
    results_payload = {
        "sample_id": sample.sample_id,
        "method": method,
        "real_image": "synthetic_override" if real_is_override else str(sample.real_path),
        "cad_image": str(sample.cad_path),
        "mask_image": str(sample.mask_path),
        "alignment": {
            "method_used": eval_res.align_res.method_used,
            "edge_recall_before": round(eval_res.align_res.edge_recall_before, 4),
            "edge_recall_after": round(eval_res.align_res.edge_recall_after, 4),
            "inliers": eval_res.align_res.inliers,
            "notes": eval_res.align_res.notes,
        },
        "counts": counts,
        "parts": eval_res.part_records,
    }
    with open(sample_out / "results.json", "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    save_sample_visualizations(
        sample.sample_id,
        eval_res.real_bgr,
        eval_res.align_res.aligned_cad,
        eval_res.part_records,
        eval_res.clean_masks,
        sample_out,
    )
    logger.info("[%s] PS1 Presence check: %s", sample.sample_id, counts)
    return eval_res.summary_rows


def run_ps1_synthetic_check(
    samples: List[SamplePaths],
    cfg: Dict[str, Any],
    method: str,
    deep_scorer: Optional[DeepPresenceScorer],
    ps1_out_root: Path,
) -> Optional[PS1SampleEvaluation]:
    """Run PS1 part-erasure sanity check (expects ABSENT) and write under ``ps1_out_root``."""
    base_sample = next((s for s in samples if s.sample_id == "Sample1_BG_00" and s.is_complete), None)
    if base_sample is None:
        base_sample = next((s for s in samples if s.is_complete), None)
    if base_sample is None:
        logger.warning("No complete sample found for PS1 synthetic sanity check.")
        return None

    real_bgr = load_bgr_image(base_sample.real_path)  # type: ignore[arg-type]
    mask = load_stencil_mask(base_sample.mask_path)  # type: ignore[arg-type]
    parts_meta = load_part_map(base_sample.json_path)  # type: ignore[arg-type]
    specs, clean_masks = extract_clean_part_masks(mask, parts_meta)

    target_spec = next(
        (s for s in specs if s.visible and "020" in s.name),
        next((s for s in specs if s.visible and 5000 <= s.cleaned_area <= 50000), None),
    )
    if target_spec is None:
        return None

    erase_mask = cv2.dilate(clean_masks[target_spec.stencil_value], np.ones((19, 19), np.uint8))
    synthetic_real = cv2.inpaint(real_bgr, erase_mask * 255, inpaintRadius=15, flags=cv2.INPAINT_TELEA)

    syn_sample = SamplePaths(
        sample_id="Synthetic_SanityCheck",
        real_path=base_sample.real_path,
        cad_path=base_sample.cad_path,
        mask_path=base_sample.mask_path,
        json_path=base_sample.json_path,
    )
    eval_res = evaluate_sample_ps1(syn_sample, cfg, method, deep_scorer, real_override=synthetic_real)
    rows = save_ps1_sample_outputs(syn_sample, eval_res, method, ps1_out_root, real_is_override=True)
    target_row = next((r for r in rows if r["stencil_value"] == target_spec.stencil_value), None)
    if target_row:
        logger.info(
            "PS1 Synthetic erasure check '%s' (sv=%d) -> ps1=%s (%.4f)",
            target_spec.name,
            target_spec.stencil_value,
            target_row["label"],
            target_row["final_score"],
        )
    return eval_res


def run_ps1_pipeline(
    samples: List[SamplePaths],
    cfg: Dict[str, Any],
    method: str,
    deep_scorer: Optional[DeepPresenceScorer],
    ps1_out_root: Path,
    synthetic_test: bool = False,
    precomputed: Optional[Dict[str, PS1SampleEvaluation]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, PS1SampleEvaluation]]:
    """Run Problem Statement 1 across all samples and save ``summary.csv`` & distribution plot."""
    ps1_out_root.mkdir(parents=True, exist_ok=True)
    evals_by_id: Dict[str, PS1SampleEvaluation] = dict(precomputed or {})
    all_rows: List[Dict[str, Any]] = []

    for sample in samples:
        ev = evals_by_id.get(sample.sample_id)
        if ev is None:
            ev = evaluate_sample_ps1(sample, cfg, method, deep_scorer)
            if ev is not None:
                evals_by_id[sample.sample_id] = ev
        rows = save_ps1_sample_outputs(sample, ev, method, ps1_out_root)
        all_rows.extend(rows)

    if synthetic_test:
        syn_ev = run_ps1_synthetic_check(samples, cfg, method, deep_scorer, ps1_out_root)
        if syn_ev is not None:
            evals_by_id[syn_ev.sample.sample_id] = syn_ev

    if all_rows:
        df = pd.DataFrame(all_rows)
        summary_csv = ps1_out_root / "summary.csv"
        df.to_csv(summary_csv, index=False)
        logger.info("Saved PS1 summary CSV to %s (%d rows)", summary_csv, len(df))

        thresholds = {
            "classical": float(cfg.get("classical", {}).get("present_threshold", 0.48)),
            "deep": float(cfg.get("deep", {}).get("present_threshold", 0.40)),
            "ensemble": float(cfg.get("ensemble", {}).get("present_threshold", 0.49)),
        }
        save_score_distribution_plot(all_rows, thresholds, ps1_out_root / "score_distribution.png")

    return all_rows, evals_by_id


def add_common_cli_args(parser: Any, default_out: Optional[str] = None) -> None:
    """Attach shared CLI options for PS1, PS2, and unified entrypoints."""
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config file")
    parser.add_argument("--data", type=str, default=None, help="Override dataset root directory")
    parser.add_argument(
        "--out",
        type=str,
        default=default_out,
        help="Override outputs directory",
    )
    parser.add_argument(
        "--method",
        type=str,
        default=None,
        choices=["classical", "deep", "ensemble"],
        help="Scoring method override",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Override decision threshold")
    parser.add_argument(
        "--align-mode",
        type=str,
        default=None,
        choices=["auto", "homography", "ecc", "none"],
        help="Alignment mode override",
    )
    parser.add_argument(
        "--synthetic-test",
        action="store_true",
        help="Run synthetic sanity test(s) in addition to dataset samples",
    )


def prepare_runtime(args: Any, project_root: Path) -> Tuple[Dict[str, Any], Path, str, List[SamplePaths], Optional[DeepPresenceScorer]]:
    """Load config, resolve data directory, discover samples, and initialize DeepPresenceScorer once."""
    config_path = resolve_path(args.config, project_root)
    cfg = load_config(config_path)

    data_dir = resolve_path(args.data or cfg["data_dir"], project_root)
    method = (args.method or cfg.get("method", "ensemble")).lower()
    if args.align_mode:
        cfg.setdefault("alignment", {})["mode"] = args.align_mode
    if args.threshold is not None:
        cfg.setdefault(method, {})["present_threshold"] = float(args.threshold)

    samples = discover_samples(data_dir)
    if samples:
        logger.info("Discovered %d sample(s) in %s", len(samples), data_dir)
    deep_scorer = DeepPresenceScorer(cfg.get("deep", {})) if method in ("deep", "ensemble") else None
    return cfg, data_dir, method, samples, deep_scorer
