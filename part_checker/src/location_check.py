"""Problem Statement 2: Component location verification, global search, and 1-to-1 matching."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.alignment import AlignmentResult
from src.io_utils import PartSpec, extract_clean_part_masks
from src.presence_classical import score_part_classical

logger = logging.getLogger(__name__)

# Standard PS2 verification statuses
STATUS_PRESENT_CORRECT = "PRESENT_CORRECT_LOCATION"
STATUS_MISPLACED = "MISPLACED"
STATUS_ABSENT = "ABSENT"
STATUS_OCCLUDED = "OCCLUDED"
STATUS_UNCERTAIN = "UNCERTAIN"


@dataclass
class LocationCheckResult:
    """Geometric alignment metrics between CAD mask and segmented Real part mask (PoC)."""

    part_name: str
    stencil_value: int
    iou: float
    cad_centroid_xy: Tuple[float, float]
    real_centroid_xy: Tuple[float, float]
    centroid_offset_px: float
    centroid_offset_mm: Optional[float]
    cad_area_px: int
    real_area_px: int
    area_ratio: float
    within_tolerance: bool
    status_reason: str


@dataclass
class ExpectedComponent:
    """Expected component geometry transformed into Real-image coordinates."""

    name: str
    stencil_value: int
    node_id: int
    visible_in_cad: bool
    cad_area_px: int
    raw_area_px: int
    cad_bbox_xyxy: Optional[Tuple[int, int, int, int]]
    cad_centroid_xy: Optional[Tuple[float, float]]
    cad_mask: Optional[np.ndarray]
    size_norm_px: float
    assembly_diag_px: float
    is_structural_parent: bool = False


@dataclass
class CandidateDetection:
    """A candidate physical component region found in the Real image."""

    candidate_id: str
    target_stencil_value: int
    bbox_xyxy: Tuple[int, int, int, int]
    centroid_xy: Tuple[float, float]
    area_px: int
    mask: np.ndarray
    source: str  # "expected_roi" | "global_search"
    match_score: float
    classical_score: float
    deep_score: Optional[float]
    shape_similarity: float
    area_ratio: float
    template_ncc: float
    hole_rejected: bool
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ComponentLocationResult:
    """Complete PS2 location verification result for one CAD component."""

    part_name: str
    stencil_value: int
    status: str
    confidence: float
    ps1_label: Optional[str]
    ps1_score: Optional[float]
    expected_centroid_xy: Optional[Tuple[float, float]]
    actual_centroid_xy: Optional[Tuple[float, float]]
    dx_px: Optional[float]
    dy_px: Optional[float]
    euclidean_offset_px: Optional[float]
    relative_offset_part_size: Optional[float]
    relative_offset_assembly_diag: Optional[float]
    direction: str
    expected_bbox_xyxy: Optional[Tuple[int, int, int, int]]
    actual_bbox_xyxy: Optional[Tuple[int, int, int, int]]
    iou: Optional[float]
    tolerance_px: Optional[float]
    within_tolerance: Optional[bool]
    calibration_available: bool
    centroid_offset_mm: Optional[float]
    matched_candidate_id: Optional[str]
    match_cost: Optional[float]
    match_evidence: Dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    orientation_error_deg: Optional[float] = None
    orientation_tol_deg: Optional[float] = None
    orientation_within_tolerance: Optional[bool] = None
    rotational_corr_0: Optional[float] = None
    rotational_corr_best: Optional[float] = None
    boundary_shift_px: Optional[float] = None
    boundary_chamfer_dist_px: Optional[float] = None
    boundary_edge_recall: Optional[float] = None
    boundary_within_tolerance: Optional[bool] = None
    surface_anomaly_detected: Optional[bool] = None
    surface_anomaly_frac: Optional[float] = None
    surface_dL_med: Optional[float] = None


def _mask_centroid(mask: np.ndarray) -> Optional[Tuple[float, float]]:
    """Compute (cx, cy) centroid of a binary mask."""
    m = (mask > 0).astype(np.uint8)
    moments = cv2.moments(m)
    if moments["m00"] <= 1e-6:
        return None
    return (float(moments["m10"] / moments["m00"]), float(moments["m01"] / moments["m00"]))


def _mask_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _bbox_iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    a1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return float(inter / (a1 + a2 - inter))


def _direction_label(dx: float, dy: float, deadzone_px: float = 5.0) -> str:
    """Human-readable 8-way displacement direction in image coordinates (y down)."""
    if abs(dx) <= deadzone_px and abs(dy) <= deadzone_px:
        return "none"
    parts = []
    if dy < -deadzone_px:
        parts.append("above")
    elif dy > deadzone_px:
        parts.append("below")
    if dx < -deadzone_px:
        parts.append("left")
    elif dx > deadzone_px:
        parts.append("right")
    return "-".join(parts) if parts else "none"


def estimate_real_part_mask(
    real_bgr: np.ndarray,
    cad_part_mask: np.ndarray,
    search_pad_px: int = 25,
) -> np.ndarray:
    """Lightweight real-image part segmentation using GrabCut initialized from CAD mask."""
    h, w = real_bgr.shape[:2]
    m = (cad_part_mask > 0).astype(np.uint8)
    ys, xs = np.where(m > 0)
    if len(xs) == 0:
        return np.zeros((h, w), dtype=np.uint8)

    x1 = max(0, int(xs.min()) - search_pad_px)
    y1 = max(0, int(ys.min()) - search_pad_px)
    x2 = min(w, int(xs.max()) + 1 + search_pad_px)
    y2 = min(h, int(ys.max()) + 1 + search_pad_px)

    roi_bgr = real_bgr[y1:y2, x1:x2]
    roi_cad = m[y1:y2, x1:x2]

    rh, rw = roi_bgr.shape[:2]
    scale = min(1.0, 256.0 / float(max(rh, rw)))
    sw, sh = max(16, int(round(rw * scale))), max(16, int(round(rh * scale)))
    small_bgr = cv2.resize(roi_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    small_cad = cv2.resize(roi_cad, (sw, sh), interpolation=cv2.INTER_NEAREST)

    gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    fg_sure = cv2.erode(small_cad, np.ones((5, 5), np.uint8)) > 0
    fg_prob = cv2.dilate(small_cad, np.ones((3, 3), np.uint8)) > 0
    bg_sure = cv2.dilate(small_cad, np.ones((11, 11), np.uint8)) == 0

    gc_mask[fg_prob] = cv2.GC_PR_FGD
    if int(fg_sure.sum()) >= 10:
        gc_mask[fg_sure] = cv2.GC_FGD
    else:
        gc_mask[small_cad > 0] = cv2.GC_FGD
    if int(bg_sure.sum()) >= 10:
        gc_mask[bg_sure] = cv2.GC_BGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small_bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
        pred_small = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(
            np.uint8
        )
    except cv2.error:
        pred_small = small_cad

    pred_roi = cv2.resize(pred_small, (rw, rh), interpolation=cv2.INTER_NEAREST)
    full_pred = np.zeros((h, w), dtype=np.uint8)
    full_pred[y1:y2, x1:x2] = pred_roi
    return full_pred


def check_part_location(
    part_name: str,
    stencil_value: int,
    cad_mask: np.ndarray,
    real_mask: np.ndarray,
    centroid_tol_px: float = 25.0,
    min_iou: float = 0.50,
    px_per_mm: Optional[float] = None,
) -> LocationCheckResult:
    """Compute IoU and centroid offset between a part's CAD mask and real-image mask."""
    cad_b = cad_mask > 0
    real_b = real_mask > 0

    cad_area = int(cad_b.sum())
    real_area = int(real_b.sum())
    inter = int((cad_b & real_b).sum())
    union = int((cad_b | real_b).sum())
    iou = float(inter / union) if union > 0 else 0.0

    cad_c = _mask_centroid(cad_b)
    real_c = _mask_centroid(real_b)
    if cad_c is None or real_c is None:
        return LocationCheckResult(
            part_name=part_name,
            stencil_value=stencil_value,
            iou=round(iou, 4),
            cad_centroid_xy=cad_c or (0.0, 0.0),
            real_centroid_xy=real_c or (0.0, 0.0),
            centroid_offset_px=float("inf"),
            centroid_offset_mm=None,
            cad_area_px=cad_area,
            real_area_px=real_area,
            area_ratio=0.0,
            within_tolerance=False,
            status_reason="EMPTY_MASK",
        )

    offset_px = float(np.hypot(cad_c[0] - real_c[0], cad_c[1] - real_c[1]))
    offset_mm = round(offset_px / px_per_mm, 3) if px_per_mm and px_per_mm > 0 else None
    area_ratio = float(real_area / max(1, cad_area))

    reasons = []
    if iou < min_iou:
        reasons.append(f"IoU {iou:.2f} < {min_iou:.2f}")
    if offset_px > centroid_tol_px:
        reasons.append(f"centroid_offset {offset_px:.1f}px > {centroid_tol_px:.1f}px")

    within = len(reasons) == 0
    return LocationCheckResult(
        part_name=part_name,
        stencil_value=stencil_value,
        iou=round(iou, 4),
        cad_centroid_xy=(round(cad_c[0], 2), round(cad_c[1], 2)),
        real_centroid_xy=(round(real_c[0], 2), round(real_c[1], 2)),
        centroid_offset_px=round(offset_px, 2),
        centroid_offset_mm=offset_mm,
        cad_area_px=cad_area,
        real_area_px=real_area,
        area_ratio=round(area_ratio, 3),
        within_tolerance=within,
        status_reason="OK" if within else "; ".join(reasons),
    )


def compute_local_rotational_correlation(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    part_mask: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    loc_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Measure local orientation offset (deg) via CAD-edge vs Real-gradient rotational correlation."""
    cfg = loc_cfg or {}
    orientation_tol = float(cfg.get("orientation_tol_deg", 20.0))
    sym_thresh = float(cfg.get("symmetry_iou_thresh", 0.85))
    min_rot_corr = float(cfg.get("min_rot_reliable_corr", 0.35))
    min_rot_gain = float(cfg.get("min_rot_gain", 0.08))
    max_ang = int(cfg.get("rot_search_max_deg", 90))
    step_ang = int(cfg.get("rot_search_step_deg", 10))

    h, w = real_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    pad = 45
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)

    rc = real_bgr[cy1:cy2, cx1:cx2]
    cc = cad_bgr[cy1:cy2, cx1:cx2]
    mc = (part_mask[cy1:cy2, cx1:cx2] > 0).astype(np.uint8)
    scale = min(1.0, 192.0 / float(max(1, max(rc.shape[:2]))))
    sw, sh = max(24, int(round(rc.shape[1] * scale))), max(24, int(round(rc.shape[0] * scale)))
    rc_s = cv2.resize(rc, (sw, sh), interpolation=cv2.INTER_AREA)
    cc_s = cv2.resize(cc, (sw, sh), interpolation=cv2.INTER_AREA)
    mc_s = cv2.resize(mc, (sw, sh), interpolation=cv2.INTER_NEAREST)

    ys, xs = np.where(mc_s > 0)
    if len(xs) < 16:
        return {
            "best_angle_deg": 0.0,
            "corr_0": 0.0,
            "best_corr": 0.0,
            "rot_gain": 0.0,
            "self_rot_iou": 1.0,
            "is_symmetric": True,
            "orientation_tol_deg": orientation_tol,
            "orientation_within_tolerance": True,
        }

    tx1, ty1 = max(0, int(xs.min()) - 3), max(0, int(ys.min()) - 3)
    tx2, ty2 = min(sw, int(xs.max()) + 4), min(sh, int(ys.max()) + 4)
    m_patch = mc_s[ty1:ty2, tx1:tx2]
    ch, cw = m_patch.shape
    side = max(ch, cw) + 12
    sq = np.zeros((side, side), dtype=np.uint8)
    sq[(side - ch) // 2:(side - ch) // 2 + ch, (side - cw) // 2:(side - cw) // 2 + cw] = m_patch
    M30 = cv2.getRotationMatrix2D((side / 2.0, side / 2.0), 30, 1.0)
    sq_rot = cv2.warpAffine(sq, M30, (side, side), flags=cv2.INTER_NEAREST)
    self_rot_iou = float(((sq > 0) & (sq_rot > 0)).sum() / max(1, ((sq > 0) | (sq_rot > 0)).sum()))
    is_symmetric = self_rot_iou >= sym_thresh

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    ce = cv2.GaussianBlur(
        (cv2.Canny(clahe.apply(cv2.cvtColor(cc_s, cv2.COLOR_BGR2GRAY)), 40, 120) > 0).astype(np.float32),
        (3, 3),
        0.8,
    )
    rg_bl = cv2.GaussianBlur(clahe.apply(cv2.cvtColor(rc_s, cv2.COLOR_BGR2GRAY)), (3, 3), 0.9).astype(np.float32)
    rmag = cv2.GaussianBlur(
        np.hypot(cv2.Sobel(rg_bl, cv2.CV_32F, 1, 0, 3), cv2.Sobel(rg_bl, cv2.CV_32F, 0, 1, 3)),
        (3, 3),
        0.8,
    )

    tmpl = ce[ty1:ty2, tx1:tx2]
    s_pad = max(6, int(round(20 * scale)))
    rx1, ry1 = max(0, tx1 - s_pad), max(0, ty1 - s_pad)
    rx2, ry2 = min(sw, tx2 + s_pad), min(sh, ty2 + s_pad)
    r_roi = rmag[ry1:ry2, rx1:rx2]

    best_ang, best_c, c0 = 0, -1.0, 0.0
    if r_roi.shape[0] >= tmpl.shape[0] and r_roi.shape[1] >= tmpl.shape[1] and tmpl.shape[0] >= 8 and tmpl.shape[1] >= 8:
        ctr = (tmpl.shape[1] / 2.0, tmpl.shape[0] / 2.0)
        for ang in range(-max_ang, max_ang + 1, step_ang):
            M = cv2.getRotationMatrix2D(ctr, ang, 1.0)
            rot = cv2.warpAffine(tmpl, M, (tmpl.shape[1], tmpl.shape[0]))
            if float(rot.std()) < 1e-5:
                continue
            res = np.nan_to_num(cv2.matchTemplate(r_roi, rot, cv2.TM_CCOEFF_NORMED), nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, mv, _, _ = cv2.minMaxLoc(res)
            if ang == 0:
                c0 = float(mv)
            if mv > best_c:
                best_c = float(mv)
                best_ang = ang

    rot_gain = max(0.0, best_c - c0)
    within_tol = True
    if (
        not is_symmetric
        and best_c >= min_rot_corr
        and rot_gain >= min_rot_gain
        and abs(best_ang) > orientation_tol
    ):
        within_tol = False

    return {
        "best_angle_deg": float(best_ang),
        "corr_0": round(c0, 4),
        "best_corr": round(max(0.0, best_c), 4),
        "rot_gain": round(rot_gain, 4),
        "self_rot_iou": round(self_rot_iou, 4),
        "is_symmetric": is_symmetric,
        "orientation_tol_deg": orientation_tol,
        "orientation_within_tolerance": within_tol,
    }


def compute_boundary_comparison(
    real_bgr: np.ndarray,
    part_mask: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    tol_px: float,
    other_parts_mask: Optional[np.ndarray] = None,
    loc_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compare CAD outer boundary against Real image edges (Chamfer distance + boundary shift)."""
    cfg = loc_cfg or {}
    min_bnd_corr = float(cfg.get("min_boundary_corr", 0.12))
    min_bnd_gain = float(cfg.get("min_boundary_corr_gain", 0.08))

    h, w = real_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    pad = 60
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)

    rc = real_bgr[cy1:cy2, cx1:cx2]
    mc = (part_mask[cy1:cy2, cx1:cx2] > 0).astype(np.uint8)
    oc = (other_parts_mask[cy1:cy2, cx1:cx2] > 0).astype(np.uint8) if other_parts_mask is not None else None

    scale = min(1.0, 224.0 / float(max(1, max(rc.shape[:2]))))
    sw, sh = max(24, int(round(rc.shape[1] * scale))), max(24, int(round(rc.shape[0] * scale)))
    rc_s = cv2.resize(rc, (sw, sh), interpolation=cv2.INTER_AREA)
    mc_s = cv2.resize(mc, (sw, sh), interpolation=cv2.INTER_NEAREST)
    oc_s = cv2.resize(oc, (sw, sh), interpolation=cv2.INTER_NEAREST) if oc is not None else None

    ys, xs = np.where(mc_s > 0)
    if len(xs) < 16:
        return {
            "boundary_shift_dx": 0.0,
            "boundary_shift_dy": 0.0,
            "boundary_shift_px": 0.0,
            "boundary_chamfer_dist_px": 0.0,
            "boundary_edge_recall": 1.0,
            "boundary_corr_0": 0.0,
            "boundary_corr_best": 0.0,
            "boundary_within_tolerance": True,
        }

    # Check if part's convex-hull outer contour is enclosed inside another fastener (e.g. hex nut inside washer).
    # Using convexHull prevents open-ring washers (split where an overlapping bolt sits) from appearing enclosed.
    hull = np.zeros_like(mc_s, dtype=np.uint8)
    pts = np.column_stack(np.where(mc_s > 0))[:, ::-1]
    if len(pts) >= 3:
        cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
    else:
        hull = mc_s.copy()
    outer_ring = (cv2.dilate(hull, np.ones((9, 9), np.uint8)) > 0) & (hull == 0)
    concentric_with_other = False
    if oc_s is not None and int(outer_ring.sum()) > 10:
        concentric_with_other = (int((outer_ring & (oc_s > 0)).sum()) / int(outer_ring.sum())) >= 0.35

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    rg_eq = clahe.apply(cv2.cvtColor(rc_s, cv2.COLOR_BGR2GRAY))
    re = cv2.Canny(rg_eq, 40, 120) > 0
    cad_bnd = (cv2.dilate(mc_s, np.ones((3, 3), np.uint8)) > 0) & (cv2.erode(mc_s, np.ones((3, 3), np.uint8)) == 0)
    n_bnd = max(1, int(cad_bnd.sum()))
    re_tol = cv2.dilate(re.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    bnd_edge_recall = float((cad_bnd & re_tol).sum() / n_bnd)
    dt_real = cv2.distanceTransform((~re).astype(np.uint8), cv2.DIST_L2, 3)
    chamfer_px = float(dt_real[cad_bnd].mean() / scale)

    bl = cv2.GaussianBlur(rg_eq, (3, 3), 0.9).astype(np.float32)
    rmag = cv2.GaussianBlur(
        np.hypot(cv2.Sobel(bl, cv2.CV_32F, 1, 0, 3), cv2.Sobel(bl, cv2.CV_32F, 0, 1, 3)),
        (3, 3),
        0.8,
    )
    tx1, ty1, tx2, ty2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    m_patch = mc_s[ty1:ty2, tx1:tx2]
    cad_ring = (
        (cv2.dilate(m_patch, np.ones((5, 5), np.uint8)) > 0)
        & (cv2.erode(m_patch, np.ones((5, 5), np.uint8)) == 0)
    ).astype(np.float32)
    cad_ring = cv2.GaussianBlur(cad_ring, (5, 5), 1.0)

    s_pad = max(8, int(round(40 * scale)))
    rx1, ry1 = max(0, tx1 - s_pad), max(0, ty1 - s_pad)
    rx2, ry2 = min(sw, tx2 + s_pad), min(sh, ty2 + s_pad)
    r_roi = rmag[ry1:ry2, rx1:rx2]

    bnd_dx, bnd_dy, bnd_c0, bnd_cb = 0.0, 0.0, 0.0, 0.0
    if (
        not concentric_with_other
        and r_roi.shape[0] >= cad_ring.shape[0]
        and r_roi.shape[1] >= cad_ring.shape[1]
        and cad_ring.shape[0] >= 8
        and float(cad_ring.std()) > 1e-5
    ):
        res = np.nan_to_num(cv2.matchTemplate(r_roi, cad_ring, cv2.TM_CCOEFF_NORMED), nan=-1.0)
        _, mv, _, ml = cv2.minMaxLoc(res)
        bnd_cb = float(mv)
        bnd_dx = ((rx1 + ml[0]) - tx1) / scale
        bnd_dy = ((ry1 + ml[1]) - ty1) / scale
        z_y = int(np.clip(ty1 - ry1, 0, res.shape[0] - 1))
        z_x = int(np.clip(tx1 - rx1, 0, res.shape[1] - 1))
        bnd_c0 = float(res[z_y, z_x])

    bnd_shift_px = float(np.hypot(bnd_dx, bnd_dy))
    within_tol = True
    if (
        not concentric_with_other
        and bnd_shift_px > tol_px
        and bnd_cb >= min_bnd_corr
        and (bnd_cb - bnd_c0) >= min_bnd_gain
    ):
        within_tol = False

    return {
        "boundary_shift_dx": round(bnd_dx, 2),
        "boundary_shift_dy": round(bnd_dy, 2),
        "boundary_shift_px": round(bnd_shift_px, 2),
        "boundary_chamfer_dist_px": round(chamfer_px, 2),
        "boundary_edge_recall": round(bnd_edge_recall, 4),
        "boundary_corr_0": round(bnd_c0, 4),
        "boundary_corr_best": round(bnd_cb, 4),
        "boundary_within_tolerance": within_tol,
    }


def compute_local_surface_anomaly(
    real_bgr: np.ndarray,
    part_mask: np.ndarray,
    assembly_mask: np.ndarray,
    all_non_parent_mask: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    is_exterior: bool = False,
    loc_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Detect unnatural painted halos / local surface tampering immediately around a part."""
    cfg = loc_cfg or {}
    max_dL = float(cfg.get("surface_anomaly_max_dL", 22.0))
    max_frac = float(cfg.get("surface_anomaly_max_frac", 0.65))

    if is_exterior:
        return {
            "surface_anomaly_detected": False,
            "surface_anomaly_frac": 0.0,
            "surface_dL_med": 0.0,
        }

    h, w = real_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    pad_f = 140
    fx1, fy1 = max(0, x1 - pad_f), max(0, y1 - pad_f)
    fx2, fy2 = min(w, x2 + pad_f), min(h, y2 + pad_f)

    rf = real_bgr[fy1:fy2, fx1:fx2]
    mf = (part_mask[fy1:fy2, fx1:fx2] > 0).astype(np.uint8)
    af = (assembly_mask[fy1:fy2, fx1:fx2] > 0).astype(np.uint8)
    other_f = (all_non_parent_mask[fy1:fy2, fx1:fx2] > 0) & (mf == 0)

    near_clean = (
        (cv2.dilate(mf, np.ones((65, 65), np.uint8)) > 0)
        & (cv2.dilate(mf, np.ones((11, 11), np.uint8)) == 0)
        & (af > 0)
        & (~other_f)
    )
    far_clean = (
        (cv2.dilate(mf, np.ones((161, 161), np.uint8)) > 0)
        & (cv2.dilate(mf, np.ones((85, 85), np.uint8)) == 0)
        & (af > 0)
        & (~other_f)
    )

    anom_frac, dL_med = 0.0, 0.0
    if int(near_clean.sum()) >= 50 and int(far_clean.sum()) >= 50:
        lab_f = cv2.cvtColor(rf, cv2.COLOR_BGR2LAB).astype(np.float32)
        far_med = np.median(lab_f[far_clean], axis=0)
        near_med = np.median(lab_f[near_clean], axis=0)
        dL_med = float(abs(near_med[0] - far_med[0]))
        near_dist = np.linalg.norm(lab_f[near_clean] - far_med, axis=1)
        anom_frac = float((near_dist > 14.0).mean())

    detected = (dL_med >= max_dL) and (anom_frac >= max_frac)
    return {
        "surface_anomaly_detected": detected,
        "surface_anomaly_frac": round(anom_frac, 4),
        "surface_dL_med": round(dL_med, 2),
    }


def compute_size_aware_tolerance(
    cad_area_px: int,
    loc_cfg: Dict[str, Any],
) -> float:
    """Compute part-size-aware centroid displacement tolerance in pixels."""
    base_uncert = float(loc_cfg.get("alignment_uncertainty_px", 8.0))
    rel_factor = float(loc_cfg.get("relative_size_tol_factor", 0.14))
    min_tol = float(loc_cfg.get("min_centroid_tol_px", 18.0))
    max_tol = float(loc_cfg.get("max_centroid_tol_px", 55.0))
    size_norm = float(np.sqrt(max(1, cad_area_px)))
    tol = base_uncert + rel_factor * size_norm
    return float(np.clip(tol, min_tol, max_tol))


def extract_expected_components(
    align_res: AlignmentResult,
    parts_meta: List[Dict[str, Any]],
    opening_kernel_size: int = 3,
    min_visible_pixels: int = 100,
) -> Tuple[List[ExpectedComponent], Dict[int, np.ndarray], float]:
    """Task 1: Extract expected component geometry in aligned Real-image coordinates."""
    specs, clean_masks = extract_clean_part_masks(
        align_res.aligned_mask,
        parts_meta,
        opening_kernel_size=opening_kernel_size,
        min_visible_pixels=min_visible_pixels,
    )

    fg = align_res.aligned_mask > 0
    fg_area = max(1, int(fg.sum()))
    fg_bbox = _mask_bbox(fg)
    if fg_bbox is not None:
        assembly_diag = float(np.hypot(fg_bbox[2] - fg_bbox[0], fg_bbox[3] - fg_bbox[1]))
    else:
        h, w = align_res.aligned_mask.shape[:2]
        assembly_diag = float(np.hypot(w, h))

    expected: List[ExpectedComponent] = []
    for spec in specs:
        pmask = clean_masks.get(spec.stencil_value)
        centroid = _mask_centroid(pmask) if pmask is not None else None
        size_norm = float(np.sqrt(max(0, spec.cleaned_area)))
        is_structural = spec.cleaned_area > 0.18 * fg_area
        expected.append(
            ExpectedComponent(
                name=spec.name,
                stencil_value=spec.stencil_value,
                node_id=spec.node_id,
                visible_in_cad=spec.visible,
                cad_area_px=spec.cleaned_area,
                raw_area_px=spec.raw_area,
                cad_bbox_xyxy=spec.bbox_xyxy,
                cad_centroid_xy=centroid,
                cad_mask=pmask,
                size_norm_px=size_norm,
                assembly_diag_px=assembly_diag,
                is_structural_parent=is_structural,
            )
        )
    return expected, clean_masks, assembly_diag


def _compute_centered_shape_similarity(
    cad_mask: np.ndarray,
    cand_mask: np.ndarray,
) -> float:
    """Compute centroid-aligned binary mask IoU + Hu-moment similarity in [0, 1]."""
    cb = _mask_bbox(cad_mask)
    rb = _mask_bbox(cand_mask)
    if cb is None or rb is None:
        return 0.0

    c_crop = (cad_mask[cb[1]:cb[3], cb[0]:cb[2]] > 0).astype(np.uint8)
    r_crop = (cand_mask[rb[1]:rb[3], rb[0]:rb[2]] > 0).astype(np.uint8)

    th = max(c_crop.shape[0], r_crop.shape[0])
    tw = max(c_crop.shape[1], r_crop.shape[1])
    if th < 2 or tw < 2:
        return 0.0

    c_pad = np.zeros((th, tw), dtype=np.uint8)
    r_pad = np.zeros((th, tw), dtype=np.uint8)
    cy0 = (th - c_crop.shape[0]) // 2
    cx0 = (tw - c_crop.shape[1]) // 2
    ry0 = (th - r_crop.shape[0]) // 2
    rx0 = (tw - r_crop.shape[1]) // 2
    c_pad[cy0:cy0 + c_crop.shape[0], cx0:cx0 + c_crop.shape[1]] = c_crop
    r_pad[ry0:ry0 + r_crop.shape[0], rx0:rx0 + r_crop.shape[1]] = r_crop

    inter = int(((c_pad > 0) & (r_pad > 0)).sum())
    union = int(((c_pad > 0) | (r_pad > 0)).sum())
    centered_iou = float(inter / union) if union > 0 else 0.0

    # Mild Hu-moment consistency check
    try:
        hu_dist = float(cv2.matchShapes(c_crop, r_crop, cv2.CONTOURS_MATCH_I1, 0.0))
        hu_sim = float(np.exp(-min(5.0, hu_dist)))
    except cv2.error:
        hu_sim = centered_iou
    return float(np.clip(0.75 * centered_iou + 0.25 * hu_sim, 0.0, 1.0))


def _place_cad_template_at_bbox(
    cad_bgr: np.ndarray,
    cad_part_mask: np.ndarray,
    src_bbox: Tuple[int, int, int, int],
    dst_bbox: Tuple[int, int, int, int],
    canvas_shape: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a shifted CAD image and mask aligning ``src_bbox`` onto ``dst_bbox``."""
    h, w = canvas_shape
    sx1, sy1, sx2, sy2 = src_bbox
    dx1, dy1, dx2, dy2 = dst_bbox
    dw, dh = max(1, dx2 - dx1), max(1, dy2 - dy1)

    src_img_patch = cad_bgr[sy1:sy2, sx1:sx2]
    src_mask_patch = (cad_part_mask[sy1:sy2, sx1:sx2] > 0).astype(np.uint8)

    if src_img_patch.shape[1] != dw or src_img_patch.shape[0] != dh:
        src_img_patch = cv2.resize(src_img_patch, (dw, dh), interpolation=cv2.INTER_LINEAR)
        src_mask_patch = cv2.resize(src_mask_patch, (dw, dh), interpolation=cv2.INTER_NEAREST)

    shifted_cad = np.zeros((h, w, 3), dtype=np.uint8)
    shifted_mask = np.zeros((h, w), dtype=np.uint8)

    cx1, cy1 = max(0, dx1), max(0, dy1)
    cx2, cy2 = min(w, dx2), min(h, dy2)
    px1, py1 = cx1 - dx1, cy1 - dy1
    px2, py2 = px1 + (cx2 - cx1), py1 + (cy2 - cy1)
    if cx2 > cx1 and cy2 > cy1:
        shifted_cad[cy1:cy2, cx1:cx2] = src_img_patch[py1:py2, px1:px2]
        shifted_mask[cy1:cy2, cx1:cx2] = src_mask_patch[py1:py2, px1:px2]

    return shifted_cad, shifted_mask


def _grad_mag_map(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6)).apply(gray)
    blur = cv2.GaussianBlur(clahe, (3, 3), 0.8).astype(np.float32)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.GaussianBlur(np.hypot(gx, gy), (3, 3), 0.8)


def _is_exterior_silhouette(
    part_mask: np.ndarray,
    assembly_fg_mask: np.ndarray,
    cad_area_px: int,
) -> bool:
    """Return True if a small/medium part sits on the outer perimeter of the assembly."""
    if cad_area_px >= 50000:
        return False
    m_in = part_mask > 0
    fg = assembly_fg_mask > 0
    ring_outer = cv2.dilate(m_in.astype(np.uint8), np.ones((23, 23), np.uint8)) > 0
    ring_inner = cv2.dilate(m_in.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ring = ring_outer & (~ring_inner)
    if int(ring.sum()) < 20:
        return False
    return int((ring & (~fg)).sum()) >= 0.25 * int(ring.sum())


def _propose_rim_metal_protrusions(
    real_bgr: np.ndarray,
    parent_fg_mask: np.ndarray,
    excluded_mask: np.ndarray,
    exp_mask: np.ndarray,
    target_w: int,
    target_h: int,
    search_scale: float = 0.25,
) -> List[Tuple[int, int, int, int]]:
    """Propose candidate boxes for metallic bolts/nuts protruding outside the CAD housing rim."""
    h, w = real_bgr.shape[:2]
    nw, nh = max(64, int(w * search_scale)), max(64, int(h * search_scale))
    small_bgr = cv2.resize(real_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    fg_s = cv2.resize((parent_fg_mask > 0).astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
    excl_s = cv2.resize((excluded_mask > 0).astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
    exp_s = cv2.resize((exp_mask > 0).astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0

    fg_er = cv2.erode(fg_s.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    fg_dil_in = cv2.dilate(fg_s.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    fg_dil_out = cv2.dilate(fg_s.astype(np.uint8), np.ones((35, 35), np.uint8)) > 0

    ext_ref = fg_dil_out & (~fg_dil_in)
    rim_zone = fg_dil_in & (~fg_s) & (~excl_s) & (~exp_s)
    if int(fg_er.sum()) < 50 or int(ext_ref.sum()) < 50 or int(rim_zone.sum()) < 20:
        return []

    lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    metal_med = np.median(lab[fg_er], axis=0)
    bg_med = np.median(lab[ext_ref], axis=0)

    d_metal = np.linalg.norm(lab - metal_med, axis=2)
    d_bg = np.linalg.norm(lab - bg_med, axis=2)
    # Metallic protrusion: closer to assembly metal than exterior background, and within metal Lab radius
    prot = rim_zone & (d_metal < d_bg) & (d_metal < 38.0)
    prot_u8 = cv2.morphologyEx(prot.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    num_cc, _, stats, _ = cv2.connectedComponentsWithStats(prot_u8)

    proposals: List[Tuple[int, int, int, int]] = []
    min_cc_s = max(6, int(0.05 * target_w * target_h * (search_scale ** 2)))
    for idx in range(1, num_cc):
        if int(stats[idx, cv2.CC_STAT_AREA]) < min_cc_s:
            continue
        x, y, bw_s, bh_s = [int(stats[idx, k]) for k in range(4)]
        cx = int(round((x + bw_s / 2.0) / search_scale))
        cy = int(round((y + bh_s / 2.0) / search_scale))
        bx1 = max(0, cx - target_w // 2)
        by1 = max(0, cy - target_h // 2)
        bx2 = min(w, bx1 + target_w)
        by2 = min(h, by1 + target_h)
        bx1, by1 = max(0, bx2 - target_w), max(0, by2 - target_h)
        proposals.append((bx1, by1, bx2, by2))
    return proposals


def _propose_salient_bboxes(
    real_bgr: np.ndarray,
    allowed_search_mask: np.ndarray,
    target_w: int,
    target_h: int,
    search_scale: float = 0.25,
) -> List[Tuple[int, int, int, int]]:
    """Propose salient physical object bounding boxes via local Lab/gradient anomalies."""
    h, w = real_bgr.shape[:2]
    nw, nh = max(64, int(w * search_scale)), max(64, int(h * search_scale))
    small_bgr = cv2.resize(real_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    small_allowed = cv2.resize(
        (allowed_search_mask > 0).astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST
    ) > 0
    if int(small_allowed.sum()) < 25:
        return []

    lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    med_lab = np.median(lab[small_allowed], axis=0)
    lab_dev = np.linalg.norm(lab - med_lab, axis=2)
    gmag = _grad_mag_map(small_bgr)

    # Highlight compact foreground objects differing from flat assembly surface
    salience = (0.5 * (lab_dev / (np.percentile(lab_dev[small_allowed], 90) + 1e-4))
                + 0.5 * (gmag / (np.percentile(gmag[small_allowed], 90) + 1e-4)))
    salience = np.where(small_allowed, salience, 0.0)
    sal_bin = (salience > 1.05).astype(np.uint8)
    sal_bin = cv2.morphologyEx(sal_bin, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    sal_bin = cv2.morphologyEx(sal_bin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    num_cc, _, stats, _ = cv2.connectedComponentsWithStats(sal_bin)
    min_area_s = max(16, int(0.25 * target_w * target_h * (search_scale ** 2)))
    max_area_s = int(3.0 * target_w * target_h * (search_scale ** 2))

    proposals: List[Tuple[int, int, int, int]] = []
    for idx in range(1, num_cc):
        area_s = int(stats[idx, cv2.CC_STAT_AREA])
        if not (min_area_s <= area_s <= max_area_s):
            continue
        x, y, bw, bh = [int(stats[idx, k]) for k in range(4)]
        cx, cy = int((x + bw / 2.0) / search_scale), int((y + bh / 2.0) / search_scale)
        # Snap proposal box to target size centered on salient blob
        bx1 = max(0, cx - target_w // 2)
        by1 = max(0, cy - target_h // 2)
        bx2 = min(w, bx1 + target_w)
        by2 = min(h, by1 + target_h)
        bx1 = max(0, bx2 - target_w)
        by1 = max(0, by2 - target_h)
        proposals.append((bx1, by1, bx2, by2))
    return proposals


def search_candidates_outside_expected(
    comp: ExpectedComponent,
    aligned_cad: np.ndarray,
    real_bgr: np.ndarray,
    assembly_fg_mask: np.ndarray,
    excluded_parts_mask: np.ndarray,
    cfg: Dict[str, Any],
    deep_scorer: Optional[Any] = None,
    max_candidates: int = 6,
) -> List[CandidateDetection]:
    """Task 2: Search wider Real assembly outside expected ROI for a misplaced component."""
    if comp.cad_bbox_xyxy is None or comp.cad_mask is None:
        return []

    loc_cfg = cfg.get("location_check", {})
    classical_cfg = cfg.get("classical", {})
    search_scale = float(loc_cfg.get("search_scale", 0.25))
    h, w = real_bgr.shape[:2]
    nw, nh = max(64, int(w * search_scale)), max(64, int(h * search_scale))

    x1, y1, x2, y2 = comp.cad_bbox_xyxy
    bw, bh = max(8, x2 - x1), max(8, y2 - y1)

    # Allowed search region:
    # - Interior parts search inside assembly foreground
    # - Exterior-silhouette parts search along the assembly perimeter rim
    fg_base = (assembly_fg_mask > 0).astype(np.uint8)
    excl = (excluded_parts_mask > 0).astype(np.uint8)
    exp_mask = cv2.dilate((comp.cad_mask > 0).astype(np.uint8), np.ones((21, 21), np.uint8))
    is_exterior = _is_exterior_silhouette(comp.cad_mask, fg_base, comp.cad_area_px)

    if is_exterior:
        if not bool(loc_cfg.get("search_exterior_rim", False)):
            return []
        # Fill internal holes/slots so rim search only traces the outer assembly perimeter
        fg_filled = np.zeros_like(fg_base, dtype=np.uint8)
        ext_cnts, _ = cv2.findContours(fg_base, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(fg_filled, ext_cnts, -1, 1, thickness=cv2.FILLED)
        parent_fg = (fg_filled > 0) & (~(comp.cad_mask > 0))
        rim_band = (
            (cv2.dilate(parent_fg.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0)
            & (cv2.erode(parent_fg.astype(np.uint8), np.ones((21, 21), np.uint8)) == 0)
        )
        allowed_full = rim_band & (excl == 0) & (exp_mask == 0)
    else:
        parent_fg = fg_base > 0
        allowed_full = (fg_base > 0) & (excl == 0) & (exp_mask == 0)

    if int(allowed_full.sum()) < max(100, int(0.35 * comp.cad_area_px)):
        return []

    # 1. Multi-scale gradient-magnitude template matching (tightly cropped to CAD part bbox)
    real_s = cv2.resize(real_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    cad_s = cv2.resize(aligned_cad, (nw, nh), interpolation=cv2.INTER_AREA)
    real_grad = _grad_mag_map(real_s)
    cad_grad = _grad_mag_map(cad_s)

    sx1 = max(0, int(np.floor(x1 * search_scale)))
    sy1 = max(0, int(np.floor(y1 * search_scale)))
    sx2 = min(nw, int(np.ceil(x2 * search_scale)))
    sy2 = min(nh, int(np.ceil(y2 * search_scale)))
    tmpl_base = cad_grad[sy1:sy2, sx1:sx2]
    if tmpl_base.shape[0] < 6 or tmpl_base.shape[1] < 6:
        return []

    allowed_s = cv2.resize(allowed_full.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
    raw_boxes: List[Tuple[float, Tuple[int, int, int, int]]] = []

    scales = loc_cfg.get("search_template_scales", [0.88, 1.0, 1.12])
    min_ncc = float(loc_cfg.get("min_template_ncc", 0.15))
    for sc in scales:
        tw = max(6, int(round(tmpl_base.shape[1] * float(sc))))
        th = max(6, int(round(tmpl_base.shape[0] * float(sc))))
        if tw >= nw or th >= nh:
            continue
        tmpl = cv2.resize(tmpl_base, (tw, th), interpolation=cv2.INTER_AREA)
        if float(tmpl.std()) < 1e-4:
            continue
        res_map = cv2.matchTemplate(real_grad, tmpl, cv2.TM_CCOEFF_NORMED)

        mh, mw = res_map.shape
        cy_idx = np.clip(np.arange(mh) + th // 2, 0, nh - 1)
        cx_idx = np.clip(np.arange(mw) + tw // 2, 0, nw - 1)
        valid_centers = allowed_s[np.ix_(cy_idx, cx_idx)]
        masked_map = np.where(valid_centers, res_map, -1.0)

        work_map = masked_map.copy()
        nms_rx = max(4, int(0.55 * tw))
        nms_ry = max(4, int(0.55 * th))
        for _ in range(max_candidates):
            _, max_val, _, max_loc = cv2.minMaxLoc(work_map)
            if max_val < min_ncc:
                break
            px, py = max_loc
            bx1 = int(np.clip(round(px / search_scale), 0, w - 1))
            by1 = int(np.clip(round(py / search_scale), 0, h - 1))
            bx2 = int(np.clip(round((px + tw) / search_scale), bx1 + 4, w))
            by2 = int(np.clip(round((py + th) / search_scale), by1 + 4, h))
            # Snap box to canonical part size around peak center for clean downstream comparison
            cx_f, cy_f = (bx1 + bx2) // 2, (by1 + by2) // 2
            cbx1 = max(0, cx_f - bw // 2)
            cby1 = max(0, cy_f - bh // 2)
            cbx2 = min(w, cbx1 + bw)
            cby2 = min(h, cby1 + bh)
            cbx1, cby1 = max(0, cbx2 - bw), max(0, cby2 - bh)
            raw_boxes.append((float(max_val), (cbx1, cby1, cbx2, cby2)))
            work_map[
                max(0, py - nms_ry):min(mh, py + nms_ry + 1),
                max(0, px - nms_rx):min(mw, px + nms_rx + 1),
            ] = -1.0

    # 2. Add salient Lab/gradient contour proposals (or rim metal protrusions for exterior parts)
    if is_exterior:
        for pbox in _propose_rim_metal_protrusions(
            real_bgr, parent_fg.astype(np.uint8), excl, exp_mask, bw, bh, search_scale=search_scale
        ):
            raw_boxes.append((0.65, pbox))
    else:
        fg_sal = cv2.erode(fg_base, np.ones((11, 11), np.uint8))
        sal_allowed = (fg_sal > 0) & (excl == 0) & (exp_mask == 0)
        for pbox in _propose_salient_bboxes(real_bgr, sal_allowed, bw, bh, search_scale=search_scale):
            raw_boxes.append((0.35, pbox))

    # Deduplicate overlapping boxes via IoU and centroid proximity
    raw_boxes.sort(key=lambda t: t[0], reverse=True)
    dedup_boxes: List[Tuple[float, Tuple[int, int, int, int]]] = []
    min_center_sep = 0.60 * max(bw, bh)
    max_eval_boxes = 32 if is_exterior else 20
    for ncc_val, box in raw_boxes:
        fg_cov = float(parent_fg[box[1]:box[3], box[0]:box[2]].mean())
        if is_exterior:
            # Exterior rim part must straddle the boundary (touching parent assembly + protruding outside)
            if not (0.05 <= fg_cov <= 0.85):
                continue
        else:
            # Interior part must lie >= 85% inside assembly foreground
            if fg_cov < 0.85:
                continue
        # Reject boxes that overlap > 20% with already-matched parts (prevents edge piggybacking)
        excl_cov = float((excluded_parts_mask[box[1]:box[3], box[0]:box[2]] > 0).mean())
        if excl_cov > 0.20:
            continue
        bcx, bcy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
        is_dup = any(
            _bbox_iou(box, prev) > 0.25
            or np.hypot(bcx - 0.5 * (prev[0] + prev[2]), bcy - 0.5 * (prev[1] + prev[3])) < min_center_sep
            for _, prev in dedup_boxes
        )
        if is_dup:
            continue
        dedup_boxes.append((ncc_val, box))
        if len(dedup_boxes) >= max_eval_boxes:
            break

    # 3. Verify each candidate box with domain-robust features + empty-hole rejection
    min_cand_edge = float(loc_cfg.get("candidate_min_edge_recall", 0.50))
    min_cand_classical = float(loc_cfg.get("candidate_min_classical", 0.46))
    min_cand_deep = float(loc_cfg.get("candidate_min_deep", 0.32))
    min_area_ratio = float(loc_cfg.get("candidate_min_area_ratio", 0.35))
    max_area_ratio = float(loc_cfg.get("candidate_max_area_ratio", 2.30))

    candidates: List[CandidateDetection] = []
    for idx, (ncc_val, cand_box) in enumerate(dedup_boxes):
        shifted_cad, shifted_mask = _place_cad_template_at_bbox(
            aligned_cad, comp.cad_mask, comp.cad_bbox_xyxy, cand_box, (h, w)
        )
        if int(shifted_mask.sum()) < 25:
            continue

        # Ensure candidate center doesn't land inside or overlap an already-excluded part
        cand_c = _mask_centroid(shifted_mask)
        if cand_c is None:
            continue
        cx_i, cy_i = int(np.clip(round(cand_c[0]), 0, w - 1)), int(np.clip(round(cand_c[1]), 0, h - 1))
        if excluded_parts_mask[cy_i, cx_i] > 0:
            continue
        mask_excl_overlap = float((excluded_parts_mask[shifted_mask > 0] > 0).mean())
        if mask_excl_overlap > 0.20:
            continue

        # Segment real candidate silhouette & reject empty holes / flat plate
        cand_real_mask = estimate_real_part_mask(real_bgr, shifted_mask)
        cand_area = int((cand_real_mask > 0).sum())
        area_ratio = float(cand_area / max(1, comp.cad_area_px))
        area_ok = min_area_ratio <= area_ratio <= max_area_ratio

        cand_asm_mask = np.maximum(parent_fg.astype(np.uint8), shifted_mask) if is_exterior else fg_base
        c_score_obj = score_part_classical(
            shifted_cad, real_bgr, shifted_mask, cand_box, classical_cfg, assembly_mask=cand_asm_mask
        )
        d_score_val: Optional[float] = None
        if deep_scorer is not None:
            d_obj = deep_scorer.score_part(shifted_cad, real_bgr, shifted_mask, cand_box)
            d_score_val = float(d_obj.score)

        hole_rejected = (
            c_score_obj.edge_recall < min_cand_edge
            or c_score_obj.score < min_cand_classical
            or (d_score_val is not None and d_score_val < min_cand_deep)
            or not area_ok
        )
        if hole_rejected:
            continue

        shape_sim = _compute_centered_shape_similarity(shifted_mask, cand_real_mask)

        # Combine classical, deep (if available), shape, and template NCC
        if d_score_val is not None:
            app_score = 0.60 * c_score_obj.score + 0.40 * d_score_val
        else:
            app_score = c_score_obj.score
        combined = float(np.clip(0.80 * app_score + 0.12 * shape_sim + 0.08 * max(0.0, ncc_val), 0.0, 1.0))

        real_c = _mask_centroid(cand_real_mask) or cand_c
        real_box = _mask_bbox(cand_real_mask) or cand_box
        candidates.append(
            CandidateDetection(
                candidate_id=f"cand_sv{comp.stencil_value}_{idx}",
                target_stencil_value=comp.stencil_value,
                bbox_xyxy=real_box,
                centroid_xy=real_c,
                area_px=cand_area,
                mask=cand_real_mask,
                source="global_search",
                match_score=round(combined, 4),
                classical_score=c_score_obj.score,
                deep_score=round(d_score_val, 4) if d_score_val is not None else None,
                shape_similarity=round(shape_sim, 4),
                area_ratio=round(area_ratio, 3),
                template_ncc=round(ncc_val, 4),
                hole_rejected=False,
                evidence={
                    "edge_recall": c_score_obj.edge_recall,
                    "grad_corr": c_score_obj.grad_corr,
                    "fg_contrast": c_score_obj.fg_contrast,
                    "template_ncc": round(ncc_val, 4),
                    "shape_similarity": round(shape_sim, 4),
                    "area_ratio": round(area_ratio, 3),
                    "deep_score": round(d_score_val, 4) if d_score_val is not None else None,
                },
            )
        )

    candidates.sort(key=lambda c: c.match_score, reverse=True)
    return candidates[:max_candidates]


def _evaluate_candidate_for_component(
    comp: ExpectedComponent,
    cand: CandidateDetection,
    aligned_cad: np.ndarray,
    real_bgr: np.ndarray,
    assembly_fg_mask: np.ndarray,
    cfg: Dict[str, Any],
    deep_scorer: Optional[Any],
) -> Tuple[float, Dict[str, Any]]:
    """Score how well a discovered Real candidate matches a specific CAD component identity."""
    if comp.cad_bbox_xyxy is None or comp.cad_mask is None:
        return 0.0, {"reason": "no_cad_mask"}

    h, w = real_bgr.shape[:2]
    # Re-evaluate candidate box against THIS component's CAD template & size
    shifted_cad, shifted_mask = _place_cad_template_at_bbox(
        aligned_cad, comp.cad_mask, comp.cad_bbox_xyxy, cand.bbox_xyxy, (h, w)
    )
    if int(shifted_mask.sum()) < 20:
        return 0.0, {"reason": "empty_shifted_mask"}

    parent_fg = (assembly_fg_mask > 0) & (~(comp.cad_mask > 0))
    cand_asm = np.maximum(parent_fg.astype(np.uint8), shifted_mask)
    c_obj = score_part_classical(
        shifted_cad, real_bgr, shifted_mask, cand.bbox_xyxy, cfg.get("classical", {}), assembly_mask=cand_asm
    )
    d_val: Optional[float] = None
    if deep_scorer is not None:
        d_val = float(deep_scorer.score_part(shifted_cad, real_bgr, shifted_mask, cand.bbox_xyxy).score)

    shape_sim = _compute_centered_shape_similarity(comp.cad_mask, cand.mask)
    area_ratio = float(cand.area_px / max(1, comp.cad_area_px))
    area_penalty = float(min(1.0, abs(np.log(max(1e-3, area_ratio)))))

    app = (0.60 * c_obj.score + 0.40 * d_val) if d_val is not None else c_obj.score
    # Mild spatial distance penalty so closer displacements are preferred when multiple identical parts exist
    if comp.cad_centroid_xy is not None:
        dist = float(np.hypot(comp.cad_centroid_xy[0] - cand.centroid_xy[0], comp.cad_centroid_xy[1] - cand.centroid_xy[1]))
        dist_pen = 0.08 * min(1.0, dist / max(1.0, comp.assembly_diag_px))
    else:
        dist_pen = 0.0

    # Identity score in [0, 1] dominated by visual appearance so shape alone cannot rescue poor matches
    id_score = float(np.clip(0.82 * app + 0.12 * shape_sim + 0.06 * (1.0 - area_penalty) - dist_pen, 0.0, 1.0))
    info = {
        "classical_score": c_obj.score,
        "edge_recall": c_obj.edge_recall,
        "deep_score": round(d_val, 4) if d_val is not None else None,
        "shape_similarity": round(shape_sim, 4),
        "area_ratio": round(area_ratio, 3),
        "identity_score": round(id_score, 4),
    }
    return id_score, info


def verify_assembly_locations(
    align_res: AlignmentResult,
    real_bgr: np.ndarray,
    parts_meta: List[Dict[str, Any]],
    ps1_records: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    deep_scorer: Optional[Any] = None,
    px_per_mm: Optional[float] = None,
) -> List[ComponentLocationResult]:
    """Full PS2 verification pipeline: expected check, global search, 1-to-1 Hungarian matching."""
    mask_cfg = cfg.get("mask", {})
    loc_cfg = cfg.get("location_check", {})

    expected_list, clean_masks, assembly_diag = extract_expected_components(
        align_res,
        parts_meta,
        opening_kernel_size=int(mask_cfg.get("opening_kernel_size", 3)),
        min_visible_pixels=int(mask_cfg.get("min_visible_pixels", 100)),
    )
    ps1_by_sv = {int(r["stencil_value"]): r for r in ps1_records}

    min_iou = float(loc_cfg.get("min_iou", 0.50))
    misplaced_min_score = float(loc_cfg.get("misplaced_min_score", 0.54))
    uncertain_min_score = float(loc_cfg.get("uncertain_min_score", 0.42))
    uncertain_local_classical = float(loc_cfg.get("uncertain_local_classical_min", 0.38))
    uncertain_local_ensemble = float(loc_cfg.get("uncertain_local_ensemble_min", 0.36))
    ambiguity_margin = float(loc_cfg.get("identity_ambiguity_margin", 0.04))

    h, w = real_bgr.shape[:2]
    assembly_fg_mask = (align_res.aligned_mask > 0).astype(np.uint8)
    all_non_parent_mask = np.zeros((h, w), dtype=np.uint8)
    for exp_c in expected_list:
        if exp_c.visible_in_cad and not exp_c.is_structural_parent and exp_c.cad_mask is not None:
            all_non_parent_mask = np.maximum(all_non_parent_mask, (exp_c.cad_mask > 0).astype(np.uint8))
    locked_parts_mask = np.zeros((h, w), dtype=np.uint8)

    results_by_sv: Dict[int, ComponentLocationResult] = {}
    unmatched_expected: List[ExpectedComponent] = []

    # ------------------------------------------------------------------
    # Pass 1: Expected-location check & lock PRESENT_CORRECT_LOCATION
    # ------------------------------------------------------------------
    for comp in expected_list:
        ps1 = ps1_by_sv.get(comp.stencil_value, {})
        ps1_label = ps1.get("label")
        ps1_score = ps1.get("final_score")
        ps1_classical = (ps1.get("classical") or {}).get("score") if ps1.get("classical") else None

        if not comp.visible_in_cad or comp.cad_mask is None or comp.cad_centroid_xy is None or comp.cad_bbox_xyxy is None:
            results_by_sv[comp.stencil_value] = ComponentLocationResult(
                part_name=comp.name,
                stencil_value=comp.stencil_value,
                status=STATUS_OCCLUDED,
                confidence=1.0,
                ps1_label=ps1_label,
                ps1_score=ps1_score,
                expected_centroid_xy=None,
                actual_centroid_xy=None,
                dx_px=None,
                dy_px=None,
                euclidean_offset_px=None,
                relative_offset_part_size=None,
                relative_offset_assembly_diag=None,
                direction="none",
                expected_bbox_xyxy=None,
                actual_bbox_xyxy=None,
                iou=None,
                tolerance_px=None,
                within_tolerance=None,
                calibration_available=bool(px_per_mm and px_per_mm > 0),
                centroid_offset_mm=None,
                matched_candidate_id=None,
                match_cost=None,
                reason="Occluded or non-visible in CAD reference view.",
            )
            continue

        tol_px = compute_size_aware_tolerance(comp.cad_area_px, loc_cfg)

        if ps1_label == "PRESENT":
            if comp.is_structural_parent:
                # Large housing/box (>18% of assembly): verify directly at aligned CAD pose
                results_by_sv[comp.stencil_value] = ComponentLocationResult(
                    part_name=comp.name,
                    stencil_value=comp.stencil_value,
                    status=STATUS_PRESENT_CORRECT,
                    confidence=float(ps1.get("confidence", 0.85)),
                    ps1_label=ps1_label,
                    ps1_score=ps1_score,
                    expected_centroid_xy=(round(comp.cad_centroid_xy[0], 2), round(comp.cad_centroid_xy[1], 2)),
                    actual_centroid_xy=(round(comp.cad_centroid_xy[0], 2), round(comp.cad_centroid_xy[1], 2)),
                    dx_px=0.0,
                    dy_px=0.0,
                    euclidean_offset_px=0.0,
                    relative_offset_part_size=0.0,
                    relative_offset_assembly_diag=0.0,
                    direction="none",
                    expected_bbox_xyxy=comp.cad_bbox_xyxy,
                    actual_bbox_xyxy=comp.cad_bbox_xyxy,
                    iou=1.0,
                    tolerance_px=round(tol_px, 2),
                    within_tolerance=True,
                    calibration_available=bool(px_per_mm and px_per_mm > 0),
                    centroid_offset_mm=0.0 if px_per_mm else None,
                    matched_candidate_id=f"expected_sv{comp.stencil_value}",
                    match_cost=round(1.0 - float(ps1_score or 0.7), 4),
                    match_evidence={"ps1_score": ps1_score, "structural_parent": True},
                    reason="Structural housing verified at aligned CAD pose.",
                )
                continue

            # Localize small/medium component at expected ROI via GrabCut
            real_mask = estimate_real_part_mask(real_bgr, comp.cad_mask)
            loc_res = check_part_location(
                comp.name,
                comp.stencil_value,
                comp.cad_mask,
                real_mask,
                centroid_tol_px=tol_px,
                min_iou=min_iou,
                px_per_mm=px_per_mm,
            )
            dx = loc_res.real_centroid_xy[0] - loc_res.cad_centroid_xy[0]
            dy = loc_res.real_centroid_xy[1] - loc_res.cad_centroid_xy[1]
            eff_offset = loc_res.centroid_offset_px
            actual_c = loc_res.real_centroid_xy
            actual_box = _mask_bbox(real_mask) or comp.cad_bbox_xyxy

            # Extended PS2 checks: rotational correlation, boundary comparison, surface anomaly
            other_parts = np.where(comp.cad_mask > 0, 0, all_non_parent_mask).astype(np.uint8)
            is_ext = _is_exterior_silhouette(comp.cad_mask, assembly_fg_mask, comp.cad_area_px)
            rot_res = compute_local_rotational_correlation(
                align_res.aligned_cad, real_bgr, comp.cad_mask, comp.cad_bbox_xyxy, loc_cfg
            )
            bnd_res = compute_boundary_comparison(
                real_bgr, comp.cad_mask, comp.cad_bbox_xyxy, tol_px, other_parts_mask=other_parts, loc_cfg=loc_cfg
            )
            anom_res = compute_local_surface_anomaly(
                real_bgr, comp.cad_mask, assembly_fg_mask, all_non_parent_mask, comp.cad_bbox_xyxy, is_exterior=is_ext, loc_cfg=loc_cfg
            )

            # If unanchored boundary shift exceeds GrabCut shift, update reported displacement
            if not bnd_res["boundary_within_tolerance"] and bnd_res["boundary_shift_px"] > eff_offset:
                dx = float(bnd_res["boundary_shift_dx"])
                dy = float(bnd_res["boundary_shift_dy"])
                eff_offset = float(bnd_res["boundary_shift_px"])
                actual_c = (
                    round(loc_res.cad_centroid_xy[0] + dx, 2),
                    round(loc_res.cad_centroid_xy[1] + dy, 2),
                )
                actual_box = (
                    int(round(comp.cad_bbox_xyxy[0] + dx)),
                    int(round(comp.cad_bbox_xyxy[1] + dy)),
                    int(round(comp.cad_bbox_xyxy[2] + dx)),
                    int(round(comp.cad_bbox_xyxy[3] + dy)),
                )

            # Lock this part's pixels so it cannot be reused to explain another missing part
            locked_parts_mask = np.maximum(locked_parts_mask, (comp.cad_mask > 0).astype(np.uint8))
            locked_parts_mask = np.maximum(locked_parts_mask, (real_mask > 0).astype(np.uint8))

            issue_reasons: List[str] = []
            if not loc_res.within_tolerance:
                issue_reasons.append(loc_res.status_reason)
            if not rot_res["orientation_within_tolerance"]:
                issue_reasons.append(
                    f"orientation error {rot_res['best_angle_deg']:.0f}deg > {rot_res['orientation_tol_deg']:.0f}deg"
                )
            if not bnd_res["boundary_within_tolerance"]:
                issue_reasons.append(
                    f"boundary shifted {bnd_res['boundary_shift_px']:.1f}px > {tol_px:.1f}px"
                )
            if anom_res["surface_anomaly_detected"]:
                issue_reasons.append(
                    f"local surface anomaly (dL={anom_res['surface_dL_med']:.1f}, frac={anom_res['surface_anomaly_frac']:.2f})"
                )

            all_ok = len(issue_reasons) == 0
            status = STATUS_PRESENT_CORRECT if all_ok else STATUS_UNCERTAIN
            reason = "Verified at expected CAD location." if all_ok else f"Anomaly/misalignment in ROI: {'; '.join(issue_reasons)}."
            offset_mm = round(eff_offset / px_per_mm, 3) if px_per_mm and px_per_mm > 0 else None

            results_by_sv[comp.stencil_value] = ComponentLocationResult(
                part_name=comp.name,
                stencil_value=comp.stencil_value,
                status=status,
                confidence=float(ps1.get("confidence", 0.75)),
                ps1_label=ps1_label,
                ps1_score=ps1_score,
                expected_centroid_xy=loc_res.cad_centroid_xy,
                actual_centroid_xy=actual_c,
                dx_px=round(dx, 2),
                dy_px=round(dy, 2),
                euclidean_offset_px=round(eff_offset, 2),
                relative_offset_part_size=round(eff_offset / max(1.0, comp.size_norm_px), 4),
                relative_offset_assembly_diag=round(eff_offset / max(1.0, comp.assembly_diag_px), 4),
                direction=_direction_label(dx, dy),
                expected_bbox_xyxy=comp.cad_bbox_xyxy,
                actual_bbox_xyxy=actual_box,
                iou=loc_res.iou,
                tolerance_px=round(tol_px, 2),
                within_tolerance=all_ok,
                calibration_available=bool(px_per_mm and px_per_mm > 0),
                centroid_offset_mm=offset_mm,
                matched_candidate_id=f"expected_sv{comp.stencil_value}",
                match_cost=round(1.0 - float(ps1_score or 0.6), 4),
                match_evidence={
                    "ps1_score": ps1_score,
                    "iou": loc_res.iou,
                    "area_ratio": loc_res.area_ratio,
                    "rotational": rot_res,
                    "boundary": bnd_res,
                    "surface_anomaly": anom_res,
                },
                reason=reason,
                orientation_error_deg=rot_res["best_angle_deg"],
                orientation_tol_deg=rot_res["orientation_tol_deg"],
                orientation_within_tolerance=rot_res["orientation_within_tolerance"],
                rotational_corr_0=rot_res["corr_0"],
                rotational_corr_best=rot_res["best_corr"],
                boundary_shift_px=bnd_res["boundary_shift_px"],
                boundary_chamfer_dist_px=bnd_res["boundary_chamfer_dist_px"],
                boundary_edge_recall=bnd_res["boundary_edge_recall"],
                boundary_within_tolerance=bnd_res["boundary_within_tolerance"],
                surface_anomaly_detected=anom_res["surface_anomaly_detected"],
                surface_anomaly_frac=anom_res["surface_anomaly_frac"],
                surface_dL_med=anom_res["surface_dL_med"],
            )
        else:
            # Expected location is NOT confidently PRESENT -> queue for wider search
            unmatched_expected.append(comp)

    # ------------------------------------------------------------------
    # Pass 2: Wider search + 1-to-1 Hungarian global assignment
    # ------------------------------------------------------------------
    if unmatched_expected:
        all_candidates: List[CandidateDetection] = []
        for comp in unmatched_expected:
            cands = search_candidates_outside_expected(
                comp,
                align_res.aligned_cad,
                real_bgr,
                assembly_fg_mask,
                locked_parts_mask,
                cfg,
                deep_scorer=deep_scorer,
            )
            for c in cands:
                # Spatial NMS across candidates proposed by multiple missing parts (prevents duplicates)
                min_sep = 0.65 * max(
                    16,
                    c.bbox_xyxy[2] - c.bbox_xyxy[0],
                    c.bbox_xyxy[3] - c.bbox_xyxy[1],
                )
                is_dup = any(
                    _bbox_iou(c.bbox_xyxy, prev.bbox_xyxy) > 0.20
                    or np.hypot(c.centroid_xy[0] - prev.centroid_xy[0], c.centroid_xy[1] - prev.centroid_xy[1]) < min_sep
                    for prev in all_candidates
                )
                if not is_dup:
                    all_candidates.append(c)

        matched_map: Dict[int, Tuple[CandidateDetection, float, Dict[str, Any]]] = {}
        ambiguous_svs: set[int] = set()

        if all_candidates:
            n_m = len(unmatched_expected)
            n_c = len(all_candidates)
            no_match_cost = 1.0 - uncertain_min_score
            # Augment columns with n_m dummy "NO_MATCH" columns so Hungarian only assigns strong matches
            total_cols = n_c + n_m
            cost_mat = np.full((n_m, total_cols), 1e3, dtype=np.float64)
            score_mat = np.zeros((n_m, n_c), dtype=np.float64)
            info_mat: List[List[Dict[str, Any]]] = [[{} for _ in range(n_c)] for _ in range(n_m)]

            for i, comp in enumerate(unmatched_expected):
                for j, cand in enumerate(all_candidates):
                    id_score, info = _evaluate_candidate_for_component(
                        comp, cand, align_res.aligned_cad, real_bgr, assembly_fg_mask, cfg, deep_scorer
                    )
                    score_mat[i, j] = id_score
                    info_mat[i][j] = info
                    cost_mat[i, j] = 1.0 - id_score if id_score >= uncertain_min_score else 1e3
                cost_mat[i, n_c + i] = no_match_cost

            row_ind, col_ind = linear_sum_assignment(cost_mat)
            for r_i, c_j in zip(row_ind, col_ind):
                if c_j >= n_c:
                    continue
                comp = unmatched_expected[r_i]
                cand = all_candidates[c_j]
                best_score = float(score_mat[r_i, c_j])
                if best_score < uncertain_min_score:
                    continue

                # Check ambiguity: if another missing part gets almost the exact same score for this candidate
                if n_m > 1:
                    other_scores = [score_mat[k, c_j] for k in range(n_m) if k != r_i]
                    if other_scores and (best_score - max(other_scores)) < ambiguity_margin and best_score < 0.72:
                        ambiguous_svs.add(comp.stencil_value)

                matched_map[comp.stencil_value] = (cand, best_score, info_mat[r_i][c_j])

        # Classify each unmatched expected component
        for comp in unmatched_expected:
            ps1 = ps1_by_sv.get(comp.stencil_value, {})
            ps1_label = ps1.get("label")
            ps1_score = ps1.get("final_score")
            ps1_classical = (ps1.get("classical") or {}).get("score") if ps1.get("classical") else None
            tol_px = compute_size_aware_tolerance(comp.cad_area_px, loc_cfg)
            exp_c = (round(comp.cad_centroid_xy[0], 2), round(comp.cad_centroid_xy[1], 2))  # type: ignore[index]

            if comp.stencil_value in matched_map:
                cand, id_score, info = matched_map[comp.stencil_value]
                dx = cand.centroid_xy[0] - comp.cad_centroid_xy[0]  # type: ignore[index]
                dy = cand.centroid_xy[1] - comp.cad_centroid_xy[1]  # type: ignore[index]
                euclid = float(np.hypot(dx, dy))
                # Expected-vs-actual mask IoU at original CAD vs displaced Real location
                inter = int(((comp.cad_mask > 0) & (cand.mask > 0)).sum())  # type: ignore[operator]
                union = int(((comp.cad_mask > 0) | (cand.mask > 0)).sum())  # type: ignore[operator]
                mask_iou = float(inter / union) if union > 0 else 0.0

                is_ambiguous = comp.stencil_value in ambiguous_svs
                if id_score >= misplaced_min_score and not is_ambiguous and euclid > tol_px:
                    status = STATUS_MISPLACED
                    reason = (
                        f"Expected region empty/missing (PS1={ps1_score}), but matching component "
                        f"found {euclid:.1f}px { _direction_label(dx, dy) } (match_score={id_score:.2f})."
                    )
                elif id_score >= misplaced_min_score and euclid <= tol_px:
                    status = STATUS_UNCERTAIN
                    reason = (
                        f"Candidate found within tolerance ({euclid:.1f}px), conflicting with PS1 {ps1_label} ({ps1_score})."
                    )
                else:
                    status = STATUS_UNCERTAIN
                    reason = (
                        f"Weak or ambiguous candidate match (match_score={id_score:.2f}, ambiguous={is_ambiguous}); "
                        f"insufficient evidence to confirm relocation."
                    )

                results_by_sv[comp.stencil_value] = ComponentLocationResult(
                    part_name=comp.name,
                    stencil_value=comp.stencil_value,
                    status=status,
                    confidence=round(float(np.clip(id_score, 0.5, 0.99)), 4),
                    ps1_label=ps1_label,
                    ps1_score=ps1_score,
                    expected_centroid_xy=exp_c,
                    actual_centroid_xy=(round(cand.centroid_xy[0], 2), round(cand.centroid_xy[1], 2)),
                    dx_px=round(dx, 2),
                    dy_px=round(dy, 2),
                    euclidean_offset_px=round(euclid, 2),
                    relative_offset_part_size=round(euclid / max(1.0, comp.size_norm_px), 4),
                    relative_offset_assembly_diag=round(euclid / max(1.0, comp.assembly_diag_px), 4),
                    direction=_direction_label(dx, dy),
                    expected_bbox_xyxy=comp.cad_bbox_xyxy,
                    actual_bbox_xyxy=cand.bbox_xyxy,
                    iou=round(mask_iou, 4),
                    tolerance_px=round(tol_px, 2),
                    within_tolerance=euclid <= tol_px,
                    calibration_available=bool(px_per_mm and px_per_mm > 0),
                    centroid_offset_mm=round(euclid / px_per_mm, 3) if px_per_mm else None,
                    matched_candidate_id=cand.candidate_id,
                    match_cost=round(1.0 - id_score, 4),
                    match_evidence={**cand.evidence, **info},
                    reason=reason,
                )
            else:
                # No displaced match found anywhere else in assembly.
                # Distinguish clean ABSENT (empty hole / cleanly erased) from UNCERTAIN (corrupted/obscured partial evidence in place).
                local_conflicting = (
                    (ps1_classical is not None and ps1_classical >= uncertain_local_classical)
                    and (ps1_score is not None and ps1_score >= uncertain_local_ensemble)
                )
                if local_conflicting:
                    status = STATUS_UNCERTAIN
                    conf = 0.55
                    reason = (
                        f"No displaced matching component found elsewhere on assembly; expected ROI shows "
                        f"conflicting/obscured partial evidence (PS1={ps1_score}, classical={ps1_classical})."
                    )
                else:
                    status = STATUS_ABSENT
                    conf = float(ps1.get("confidence", 0.75))
                    reason = (
                        f"Expected region empty/missing (PS1={ps1_score}) and no matching component found elsewhere."
                    )

                results_by_sv[comp.stencil_value] = ComponentLocationResult(
                    part_name=comp.name,
                    stencil_value=comp.stencil_value,
                    status=status,
                    confidence=round(conf, 4),
                    ps1_label=ps1_label,
                    ps1_score=ps1_score,
                    expected_centroid_xy=exp_c,
                    actual_centroid_xy=None,
                    dx_px=None,
                    dy_px=None,
                    euclidean_offset_px=None,
                    relative_offset_part_size=None,
                    relative_offset_assembly_diag=None,
                    direction="none",
                    expected_bbox_xyxy=comp.cad_bbox_xyxy,
                    actual_bbox_xyxy=None,
                    iou=0.0,
                    tolerance_px=round(tol_px, 2),
                    within_tolerance=False,
                    calibration_available=bool(px_per_mm and px_per_mm > 0),
                    centroid_offset_mm=None,
                    matched_candidate_id=None,
                    match_cost=None,
                    match_evidence={"ps1_score": ps1_score, "ps1_classical": ps1_classical, "candidates_tested": len(all_candidates)},
                    reason=reason,
                )

    return [results_by_sv[c.stencil_value] for c in expected_list]
