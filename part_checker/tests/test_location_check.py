"""Pytest validation suite for PS2 location verification, global search, and 1-to-1 matching."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main import load_config
from src.alignment import AlignmentResult
from src.ensemble import decide_part_presence
from src.io_utils import extract_clean_part_masks, load_bgr_image, load_part_map, load_stencil_mask
from src.location_check import (
    STATUS_ABSENT,
    STATUS_MISPLACED,
    STATUS_OCCLUDED,
    STATUS_PRESENT_CORRECT,
    STATUS_UNCERTAIN,
    check_part_location,
    compute_boundary_comparison,
    compute_local_rotational_correlation,
    compute_local_surface_anomaly,
    verify_assembly_locations,
)
from src.presence_classical import score_part_classical


def _draw_textured_hex_bolt(
    img: np.ndarray,
    center: Tuple_int,
    radius: int = 34,
    color_bgr: tuple[int, int, int] = (175, 175, 175),
    cad_mode: bool = False,
) -> None:
    """Draw a distinctive hexagonal bolt with inner bevel and stamp lines."""
    cx, cy = center
    pts = []
    for k in range(6):
        ang = np.deg2rad(k * 60 + 15)
        pts.append([int(round(cx + radius * np.cos(ang))), int(round(cy + radius * np.sin(ang)))])
    poly = np.array(pts, dtype=np.int32)
    cv2.circle(img, (cx, cy), int(radius * 1.25), (140, 140, 140) if not cad_mode else (70, 90, 110), -1)
    cv2.circle(img, (cx, cy), int(radius * 1.25), (60, 60, 60) if not cad_mode else (30, 40, 50), 2)
    cv2.fillPoly(img, [poly], color_bgr)
    cv2.polylines(img, [poly], True, (45, 45, 45), 2)
    cv2.circle(img, (cx, cy), int(radius * 0.55), (95, 95, 95) if not cad_mode else (55, 70, 85), 2)
    cv2.line(img, (cx - radius // 3, cy - 4), (cx + radius // 3, cy + 4), (70, 70, 70), 2)


def _make_synthetic_scene(
    bolt_centers_cad: list[tuple[int, int]],
    bolt_centers_real: list[tuple[int, int] | None],
    empty_holes_real: list[tuple[int, int]] | None = None,
    extra_square_real: tuple[int, int] | None = None,
    include_occluded: bool = False,
    noisy_background: bool = True,
):
    """Build synthetic CAD/Real/Mask/Metadata scene for controlled tests."""
    h, w = 700, 900
    cad = np.zeros((h, w, 3), dtype=np.uint8)
    real = np.full((h, w, 3), 210, dtype=np.uint8)
    if noisy_background:
        rng = np.random.default_rng(42)
        noise = rng.integers(140, 235, size=(h, w, 3), dtype=np.uint8)
        real[:] = noise

    mask = np.zeros((h, w), dtype=np.int32)

    # Assembly metal plate: x=[120..780], y=[80..620]
    px1, py1, px2, py2 = 120, 80, 780, 620
    cv2.rectangle(cad, (px1, py1), (px2, py2), (110, 95, 55), -1)
    cv2.rectangle(cad, (px1, py1), (px2, py2), (150, 130, 80), 3)
    cv2.rectangle(real, (px1, py1), (px2, py2), (128, 132, 130), -1)
    cv2.rectangle(real, (px1, py1), (px2, py2), (70, 72, 70), 3)
    mask[py1:py2, px1:px2] = 1

    parts_meta = [{"NodeId": 0, "Name": "plate", "StencilValue": 1}]

    for idx, (c_cad, c_real) in enumerate(zip(bolt_centers_cad, bolt_centers_real)):
        sv = idx + 2
        parts_meta.append({"NodeId": 0, "Name": f"bolt_{idx+1}", "StencilValue": sv})
        _draw_textured_hex_bolt(cad, c_cad, radius=32, color_bgr=(60, 140, 175), cad_mode=True)
        cv2.circle(mask, c_cad, 38, sv, -1)
        if c_real is not None:
            _draw_textured_hex_bolt(real, c_real, radius=32, color_bgr=(185, 185, 185), cad_mode=False)

    if empty_holes_real:
        for hx, hy in empty_holes_real:
            # Sunken dark empty circular hole (smooth interior)
            cv2.circle(real, (hx, hy), 26, (95, 98, 96), -1)
            cv2.circle(real, (hx, hy), 26, (75, 78, 76), 2)

    if extra_square_real is not None:
        sx, sy = extra_square_real
        cv2.rectangle(real, (sx - 65, sy - 65), (sx + 65, sy + 65), (175, 175, 175), -1)
        cv2.rectangle(real, (sx - 65, sy - 65), (sx + 65, sy + 65), (50, 50, 50), 3)

    if include_occluded:
        parts_meta.append({"NodeId": 0, "Name": "hidden_back_nut", "StencilValue": 99})
        # Also add a 1-px AA sliver to verify opening filters it out as OCCLUDED
        mask[py1, px1:px1 + 20] = 98
        parts_meta.append({"NodeId": 0, "Name": "aa_sliver_nut", "StencilValue": 98})

    return cad, real, mask, parts_meta


def _run_ps1_and_ps2(cad, real, mask, parts_meta, cfg):
    align_res = AlignmentResult(
        aligned_cad=cad,
        aligned_mask=mask,
        warp_matrix=np.eye(3, dtype=np.float64),
        method_used="identity (synthetic)",
        edge_recall_before=1.0,
        edge_recall_after=1.0,
    )
    specs, clean_masks = extract_clean_part_masks(mask, parts_meta, opening_kernel_size=3, min_visible_pixels=100)
    ps1_records = []
    for s in specs:
        c_obj = None
        if s.visible and s.bbox_xyxy is not None:
            c_obj = score_part_classical(
                cad, real, clean_masks[s.stencil_value], s.bbox_xyxy, cfg["classical"], assembly_mask=(mask > 0)
            )
        dec = decide_part_presence(
            visible=s.visible,
            method="classical",
            classical_score=c_obj.score if c_obj else None,
            deep_score=None,
            cfg=cfg,
        )
        ps1_records.append(
            {
                "name": s.name,
                "stencil_value": s.stencil_value,
                "label": dec.label,
                "final_score": dec.final_score,
                "confidence": dec.confidence,
                "classical": {"score": c_obj.score} if c_obj else None,
            }
        )
    loc_results = verify_assembly_locations(align_res, real, parts_meta, ps1_records, cfg, deep_scorer=None)
    return {r.part_name: r for r in loc_results}


@pytest.fixture(scope="module")
def cfg():
    return load_config(PROJECT_ROOT / "config.yaml")


def test_correct_location_and_no_fake_mm(cfg):
    cad, real, mask, meta = _make_synthetic_scene(
        bolt_centers_cad=[(250, 200), (650, 500)],
        bolt_centers_real=[(250, 200), (650, 500)],
    )
    res = _run_ps1_and_ps2(cad, real, mask, meta, cfg)
    assert res["plate"].status == STATUS_PRESENT_CORRECT
    assert res["bolt_1"].status == STATUS_PRESENT_CORRECT
    assert res["bolt_2"].status == STATUS_PRESENT_CORRECT
    assert res["bolt_1"].euclidean_offset_px is not None and res["bolt_1"].euclidean_offset_px < 10.0
    assert res["bolt_1"].calibration_available is False
    assert res["bolt_1"].centroid_offset_mm is None


@pytest.mark.parametrize(
    "shift_xy,expected_dir",
    [
        ((180, 0), "right"),
        ((-150, 140), "below-left"),
        ((0, -160), "above"),
    ],
)
def test_synthetic_translated_bolt_detected_as_misplaced(cfg, shift_xy, expected_dir):
    exp_pt = (320, 340)
    disp_pt = (exp_pt[0] + shift_xy[0], exp_pt[1] + shift_xy[1])
    cad, real, mask, meta = _make_synthetic_scene(
        bolt_centers_cad=[exp_pt, (650, 500)],
        bolt_centers_real=[disp_pt, (650, 500)],
    )
    res = _run_ps1_and_ps2(cad, real, mask, meta, cfg)
    r1 = res["bolt_1"]
    assert r1.status == STATUS_MISPLACED, f"Expected MISPLACED, got {r1.status}: {r1.reason}"
    assert r1.direction == expected_dir
    assert r1.euclidean_offset_px is not None
    expected_dist = float(np.hypot(shift_xy[0], shift_xy[1]))
    assert abs(r1.euclidean_offset_px - expected_dist) < 25.0
    assert res["bolt_2"].status == STATUS_PRESENT_CORRECT


def test_genuinely_missing_and_occluded(cfg):
    cad, real, mask, meta = _make_synthetic_scene(
        bolt_centers_cad=[(250, 200), (650, 500)],
        bolt_centers_real=[None, (650, 500)],
        include_occluded=True,
    )
    res = _run_ps1_and_ps2(cad, real, mask, meta, cfg)
    assert res["bolt_1"].status == STATUS_ABSENT
    assert res["bolt_2"].status == STATUS_PRESENT_CORRECT
    assert res["hidden_back_nut"].status == STATUS_OCCLUDED
    assert res["aa_sliver_nut"].status == STATUS_OCCLUDED


def test_empty_holes_and_different_shape_not_matched_as_misplaced(cfg):
    cad, real, mask, meta = _make_synthetic_scene(
        bolt_centers_cad=[(250, 200), (650, 500)],
        bolt_centers_real=[None, (650, 500)],
        empty_holes_real=[(450, 350), (250, 480)],
        extra_square_real=(500, 220),
        noisy_background=True,
    )
    res = _run_ps1_and_ps2(cad, real, mask, meta, cfg)
    assert res["bolt_1"].status in (STATUS_ABSENT, STATUS_UNCERTAIN)
    assert res["bolt_1"].status != STATUS_MISPLACED


def test_multiple_missing_no_duplicate_assignment(cfg):
    # Two missing bolts, only ONE displaced bolt exists at (450, 350)
    cad, real, mask, meta = _make_synthetic_scene(
        bolt_centers_cad=[(230, 180), (660, 180), (660, 500)],
        bolt_centers_real=[None, None, (660, 500)],
    )
    # Place exactly ONE real bolt at (450, 350)
    _draw_textured_hex_bolt(real, (450, 350), radius=32, color_bgr=(185, 185, 185), cad_mode=False)

    res = _run_ps1_and_ps2(cad, real, mask, meta, cfg)
    statuses = [res["bolt_1"].status, res["bolt_2"].status]
    assigned_ids = [r.matched_candidate_id for r in (res["bolt_1"], res["bolt_2"]) if r.matched_candidate_id]
    assert len(assigned_ids) <= 1, f"Duplicate candidate assignment detected: {assigned_ids}"
    assert statuses.count(STATUS_ABSENT) + statuses.count(STATUS_UNCERTAIN) >= 1
    assert res["bolt_3"].status == STATUS_PRESENT_CORRECT


def test_real_image_controlled_displacement_relocates_bolt(cfg):
    """Copy a real bolt from Sample1_BG_00 to an empty front-plate spot and inpaint original."""
    data_dir = PROJECT_ROOT.parent / "AI_sample_CAD-20261204T163326Z-1-001" / "AI_sample_CAD"
    if not data_dir.exists():
        pytest.skip("Dataset directory not found")

    real_orig = load_bgr_image(data_dir / "BG_00.png")
    cad = load_bgr_image(data_dir / "FG_00.png")
    mask = load_stencil_mask(data_dir / "Mask_00_00.bmp")
    parts_meta = load_part_map(data_dir / "0000.json")

    specs, clean_masks = extract_clean_part_masks(mask, parts_meta, opening_kernel_size=3, min_visible_pixels=100)
    # Target center bolt+washer (sv=23 hex nut .020 + sv=9 large_washer_2) or top-right bolt (sv=24)
    bolt_spec = next(s for s in specs if s.stencil_value == 23)
    bx1, by1, bx2, by2 = bolt_spec.bbox_xyxy

    # Cut bolt patch and paste 360 px to the right on the empty front plate face
    shift_x, shift_y = 360, -100
    patch_mask = cv2.dilate(clean_masks[23], np.ones((15, 15), np.uint8)) > 0
    ys, xs = np.where(patch_mask)
    real_mod = real_orig.copy()
    # Erase original bolt via Telea inpainting
    real_mod = cv2.inpaint(real_mod, (patch_mask.astype(np.uint8) * 255), 15, cv2.INPAINT_TELEA)
    # Paste displaced bolt cleanly onto front plate
    ny = np.clip(ys + shift_y, 0, real_mod.shape[0] - 1)
    nx = np.clip(xs + shift_x, 0, real_mod.shape[1] - 1)
    real_mod[ny, nx] = real_orig[ys, xs]

    res = _run_ps1_and_ps2(cad, real_mod, mask, parts_meta, cfg)
    bolt_res = res[bolt_spec.name]
    assert bolt_res.status == STATUS_MISPLACED, f"Expected MISPLACED, got {bolt_res.status}: {bolt_res.reason}"
    assert bolt_res.euclidean_offset_px is not None
    expected_disp = float(np.hypot(shift_x, shift_y))
    assert abs(bolt_res.euclidean_offset_px - expected_disp) < 40.0
    assert "right" in bolt_res.direction


def test_standalone_check_part_location():
    cad = np.zeros((200, 200), dtype=np.uint8)
    cad[60:110, 60:110] = 1
    real = np.zeros((200, 200), dtype=np.uint8)
    real[65:115, 100:150] = 1
    out = check_part_location("demo_part", 1, cad, real, centroid_tol_px=25.0, min_iou=0.50)
    assert out.within_tolerance is False
    assert out.centroid_offset_px > 35.0
    assert out.centroid_offset_mm is None


def test_real_image_exterior_edge_bolt_absent_not_matched_to_rim(cfg):
    """Verify Sample1 sv=27 (CAD top-left outer edge) is ABSENT by default (not mismatched to left-middle bolt)."""
    data_dir = PROJECT_ROOT.parent / "AI_sample_CAD-20261204T163326Z-1-001" / "AI_sample_CAD"
    if not data_dir.exists():
        pytest.skip("Dataset directory not found")

    real = load_bgr_image(data_dir / "BG_00.png")
    cad = load_bgr_image(data_dir / "FG_00.png")
    mask = load_stencil_mask(data_dir / "Mask_00_00.bmp")
    parts_meta = load_part_map(data_dir / "0000.json")

    res = _run_ps1_and_ps2(cad, real, mask, parts_meta, cfg)
    r27 = res["hex nut style 1 gradeab_iso-7_BRep_1.003"]
    assert r27.status == STATUS_ABSENT, f"Expected ABSENT, got {r27.status}: {r27.reason}"
    assert r27.actual_centroid_xy is None


def test_local_rotational_correlation_flags_rotated_bracket(cfg):
    """Verify local rotational correlation detects an asymmetric L-bracket rotated 40 deg."""
    h, w = 400, 400
    cad = np.full((h, w, 3), (80, 65, 45), dtype=np.uint8)
    real_ok = np.full((h, w, 3), (130, 132, 130), dtype=np.uint8)
    real_rot = real_ok.copy()

    # Draw asymmetric L-bracket on separate patch
    bracket_mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.array([[150, 130], [210, 130], [210, 220], [260, 220], [260, 260], [150, 260]], dtype=np.int32)
    cv2.fillPoly(cad, [pts], (50, 120, 160))
    cv2.polylines(cad, [pts], True, (220, 220, 220), 2)
    cv2.fillPoly(bracket_mask, [pts], 1)

    cv2.fillPoly(real_ok, [pts], (185, 185, 185))
    cv2.polylines(real_ok, [pts], True, (50, 50, 50), 2)

    M = cv2.getRotationMatrix2D((200, 195), 40, 1.0)
    pts_rot = cv2.transform(pts.reshape(1, -1, 2), M).reshape(-1, 2).astype(np.int32)
    cv2.fillPoly(real_rot, [pts_rot], (185, 185, 185))
    cv2.polylines(real_rot, [pts_rot], True, (50, 50, 50), 2)

    bbox = (150, 130, 261, 261)
    ok_res = compute_local_rotational_correlation(cad, real_ok, bracket_mask, bbox, cfg["location_check"])
    rot_res = compute_local_rotational_correlation(cad, real_rot, bracket_mask, bbox, cfg["location_check"])
    assert ok_res["is_symmetric"] is False
    assert ok_res["orientation_within_tolerance"] is True
    assert rot_res["orientation_within_tolerance"] is False
    assert abs(abs(rot_res["best_angle_deg"]) - 40.0) <= 15.0


def test_boundary_comparison_flags_shifted_washer(cfg):
    """Verify unanchored boundary comparison detects a 38px shifted circular washer."""
    h, w = 400, 400
    real = np.full((h, w, 3), 130, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (180, 180), 55, 1, -1)
    # Draw shifted real washer at (218, 192) -> ~40px offset
    cv2.circle(real, (218, 192), 55, (185, 185, 185), -1)
    cv2.circle(real, (218, 192), 55, (55, 55, 55), 3)

    res = compute_boundary_comparison(real, mask, (125, 125, 236, 236), tol_px=25.0, loc_cfg=cfg["location_check"])
    assert res["boundary_within_tolerance"] is False
    assert res["boundary_shift_px"] > 25.0


def test_local_surface_anomaly_flags_tampered_halo(cfg):
    """Verify local surface anomaly detection flags a dark painted halo around an intact bolt."""
    h, w = 500, 500
    real_clean = np.full((h, w, 3), 140, dtype=np.uint8)
    real_halo = real_clean.copy()
    mask = np.zeros((h, w), dtype=np.uint8)
    asm = np.ones((h, w), dtype=np.uint8)
    cv2.circle(mask, (250, 250), 40, 1, -1)
    _draw_textured_hex_bolt(real_clean, (250, 250), radius=34, cad_mode=False)
    # Paint dark halo ring around the bolt on real_halo
    cv2.circle(real_halo, (250, 250), 82, (70, 70, 70), -1)
    _draw_textured_hex_bolt(real_halo, (250, 250), radius=34, cad_mode=False)

    clean_res = compute_local_surface_anomaly(real_clean, mask, asm, mask, (210, 210, 291, 291), loc_cfg=cfg["location_check"])
    halo_res = compute_local_surface_anomaly(real_halo, mask, asm, mask, (210, 210, 291, 291), loc_cfg=cfg["location_check"])
    assert clean_res["surface_anomaly_detected"] is False
    assert halo_res["surface_anomaly_detected"] is True
    assert halo_res["surface_dL_med"] >= 22.0


def test_sample1_testimage2_flags_topright_bolt_and_washer(cfg):
    """Verify BG_00_TestImage2 top-right washer (sv=10) & bolt (sv=24) are flagged UNCERTAIN."""
    data_dir = PROJECT_ROOT.parent / "AI_sample_CAD-20261204T163326Z-1-001" / "AI_sample_CAD"
    if not data_dir.exists():
        pytest.skip("Dataset directory not found")

    real = load_bgr_image(data_dir / "BG_00_TestImage2.png")
    cad = load_bgr_image(data_dir / "FG_00.png")
    mask = load_stencil_mask(data_dir / "Mask_00_00.bmp")
    parts_meta = load_part_map(data_dir / "0000.json")

    res = _run_ps1_and_ps2(cad, real, mask, parts_meta, cfg)
    r10 = res["large_washer_1"]
    r24 = res["hex nut style 1 gradeab_iso-7_BRep_1.021"]
    r27 = res["hex nut style 1 gradeab_iso-7_BRep_1.003"]
    assert r10.status == STATUS_UNCERTAIN, f"Expected sv=10 UNCERTAIN, got {r10.status}: {r10.reason}"
    assert r10.boundary_within_tolerance is False
    assert r24.status == STATUS_UNCERTAIN, f"Expected sv=24 UNCERTAIN, got {r24.status}: {r24.reason}"
    assert r24.surface_anomaly_detected is True
    assert r27.status == STATUS_ABSENT, f"Expected sv=27 ABSENT, got {r27.status}: {r27.reason}"
