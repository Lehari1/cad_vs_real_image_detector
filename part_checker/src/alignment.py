"""Swappable CAD-to-Real alignment module (SIFT/ORB Homography + Gradient-ECC fallback)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class AlignmentResult:
    """Outputs and diagnostics from CAD-to-Real alignment."""

    aligned_cad: np.ndarray
    aligned_mask: np.ndarray
    warp_matrix: np.ndarray  # 3x3 homography mapping CAD -> Real coordinates
    method_used: str
    edge_recall_before: float
    edge_recall_after: float
    inliers: int = 0
    notes: str = ""


def _compute_edge_recall(
    cad_bgr: np.ndarray,
    cad_fg_mask: np.ndarray,
    real_bgr: np.ndarray,
    work_scale: float = 0.25,
    dilate_px: int = 5,
) -> float:
    """Fraction of CAD foreground edges that land near a Real image edge."""
    h, w = real_bgr.shape[:2]
    nw, nh = max(64, int(w * work_scale)), max(64, int(h * work_scale))
    cad_s = cv2.resize(cad_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    real_s = cv2.resize(real_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    fg_s = (
        cv2.resize(
            (cad_fg_mask > 0).astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST
        )
        > 0
    )

    cad_edges = (cv2.Canny(cv2.cvtColor(cad_s, cv2.COLOR_BGR2GRAY), 40, 120) > 0) & fg_s
    real_edges = cv2.Canny(cv2.cvtColor(real_s, cv2.COLOR_BGR2GRAY), 40, 120) > 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
    real_dil = cv2.dilate(real_edges.astype(np.uint8), k) > 0

    denom = int(cad_edges.sum())
    if denom == 0:
        return 0.0
    return float((cad_edges & real_dil).sum() / denom)


def _is_valid_homography(
    H: np.ndarray,
    width: int,
    height: int,
    max_scale_dev: float = 0.15,
    max_shift_frac: float = 0.12,
) -> bool:
    """Reject degenerate or wildly distorted homographies."""
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False
    if abs(H[2, 2]) < 1e-6:
        return False
    H = H / H[2, 2]

    # Check linear 2x2 part singular values (scale bounds)
    A = H[:2, :2]
    det = np.linalg.det(A)
    if det <= 0.1 or det >= 10.0:
        return False
    _, svals, _ = np.linalg.svd(A)
    if svals.min() < (1.0 - max_scale_dev) or svals.max() > (1.0 + max_scale_dev):
        return False

    # Check corner displacements relative to image diagonal
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, H)
    diag = float(np.hypot(width, height))
    shifts = np.linalg.norm(warped - corners, axis=2).ravel()
    if shifts.max() > max_shift_frac * diag:
        return False

    # Ensure convex quadrilateral without flipping
    pts = warped.reshape(4, 2)
    area = 0.5 * abs(
        sum(pts[i, 0] * pts[(i + 1) % 4, 1] - pts[(i + 1) % 4, 0] * pts[i, 1] for i in range(4))
    )
    if area < 0.25 * width * height:
        return False
    return True


def _try_feature_homography(
    cad_bgr: np.ndarray,
    cad_fg_mask: np.ndarray,
    real_bgr: np.ndarray,
    feature_type: str = "sift",
    work_scale: float = 0.25,
    min_inliers: int = 12,
    ransac_thresh: float = 5.0,
    max_scale_dev: float = 0.15,
    max_shift_frac: float = 0.12,
) -> tuple[Optional[np.ndarray], int]:
    """Estimate CAD -> Real homography using SIFT or ORB with Lowe ratio test."""
    h, w = real_bgr.shape[:2]
    nw, nh = max(64, int(w * work_scale)), max(64, int(h * work_scale))
    cad_gray = cv2.cvtColor(cv2.resize(cad_bgr, (nw, nh)), cv2.COLOR_BGR2GRAY)
    real_gray = cv2.cvtColor(cv2.resize(real_bgr, (nw, nh)), cv2.COLOR_BGR2GRAY)
    fg_s = (
        cv2.resize((cad_fg_mask > 0).astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
        * 255
    )

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cad_eq = clahe.apply(cad_gray)
    real_eq = clahe.apply(real_gray)

    if feature_type.lower() == "sift":
        detector = cv2.SIFT_create(nfeatures=2500)
        norm_type = cv2.NORM_L2
    else:
        detector = cv2.ORB_create(nfeatures=3000)
        norm_type = cv2.NORM_HAMMING

    kp1, des1 = detector.detectAndCompute(cad_eq, fg_s)
    kp2, des2 = detector.detectAndCompute(real_eq, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return None, 0

    matcher = cv2.BFMatcher(norm_type)
    knn = matcher.knnMatch(des1, des2, k=2)
    good = [m for pair in knn if len(pair) == 2 and (m := pair[0]).distance < 0.75 * pair[1].distance]
    if len(good) < min_inliers:
        return None, 0

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H_s, inliers = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_thresh)
    if H_s is None or inliers is None:
        return None, 0

    n_inl = int(inliers.sum())
    if n_inl < min_inliers:
        return None, n_inl

    # Scale homography back to full resolution
    S_up = np.diag([1.0 / work_scale, 1.0 / work_scale, 1.0])
    S_dn = np.diag([work_scale, work_scale, 1.0])
    H_full = S_up @ H_s @ S_dn
    H_full = H_full / H_full[2, 2]

    if not _is_valid_homography(
        H_full, w, h, max_scale_dev=max_scale_dev, max_shift_frac=max_shift_frac
    ):
        return None, n_inl
    return H_full, n_inl


def _grad_magnitude(gray: np.ndarray) -> np.ndarray:
    """Smoothed normalized Sobel gradient magnitude for domain-invariant ECC."""
    blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    mag = cv2.GaussianBlur(mag, (7, 7), 2.0)
    p99 = float(np.percentile(mag, 99.0)) + 1e-6
    return np.clip(mag / p99, 0.0, 1.0).astype(np.float32)


def _try_gradient_ecc(
    cad_bgr: np.ndarray,
    cad_fg_mask: np.ndarray,
    real_bgr: np.ndarray,
    work_scale: float = 0.25,
    iterations: int = 80,
    eps: float = 1e-5,
    max_scale_dev: float = 0.10,
    max_shift_frac: float = 0.08,
) -> Optional[np.ndarray]:
    """Refine CAD -> Real alignment using Euclidean ECC on gradient magnitudes."""
    h, w = real_bgr.shape[:2]
    nw, nh = max(64, int(w * work_scale)), max(64, int(h * work_scale))
    cad_gray = cv2.cvtColor(cv2.resize(cad_bgr, (nw, nh)), cv2.COLOR_BGR2GRAY)
    real_gray = cv2.cvtColor(cv2.resize(real_bgr, (nw, nh)), cv2.COLOR_BGR2GRAY)

    cad_grad = _grad_magnitude(cad_gray)
    real_grad = _grad_magnitude(real_gray)

    # Mask ECC template to dilated CAD foreground so background clutter is ignored
    fg_s = cv2.resize(
        (cad_fg_mask > 0).astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST
    )
    fg_dil = cv2.dilate(fg_s, np.ones((15, 15), np.uint8)) * 255

    warp_2x3 = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, eps)
    try:
        # findTransformECC warps inputImage (2nd arg) into templateImage (1st arg)
        _, warp_2x3 = cv2.findTransformECC(
            real_grad,
            cad_grad,
            warp_2x3,
            cv2.MOTION_EUCLIDEAN,
            criteria,
            inputMask=fg_dil,
            gaussFiltSize=5,
        )
    except cv2.error as exc:
        logger.debug("Gradient ECC did not converge: %s", exc)
        return None

    # Inverse warp returned by findTransformECC with WARP_INVERSE_MAP maps dst->src unless inverted;
    # OpenCV findTransformECC returns M such that dst(x') = src(M * x') with WARP_INVERSE_MAP,
    # OR warpAffine(src, M, dsize, flags=WARP_INVERSE_MAP) aligns src to dst.
    M_inv = np.vstack([warp_2x3, [0.0, 0.0, 1.0]])
    try:
        H_s = np.linalg.inv(M_inv)
    except np.linalg.LinAlgError:
        return None

    S_up = np.diag([1.0 / work_scale, 1.0 / work_scale, 1.0])
    S_dn = np.diag([work_scale, work_scale, 1.0])
    H_full = S_up @ H_s @ S_dn
    H_full = H_full / H_full[2, 2]

    if not _is_valid_homography(
        H_full, w, h, max_scale_dev=max_scale_dev, max_shift_frac=max_shift_frac
    ):
        return None
    return H_full


def align_cad_to_real(
    cad_bgr: np.ndarray,
    stencil_mask: np.ndarray,
    real_bgr: np.ndarray,
    cfg: Dict[str, Any],
) -> AlignmentResult:
    """Align CAD image and stencil mask to the Real image coordinate frame.

    Supports modes: ``"none"``, ``"homography"``, ``"ecc"``, ``"auto"``.
    Any candidate transform is applied only if it passes geometric sanity bounds
    and improves CAD-to-Real edge overlap by at least ``min_edge_gain``.
    """
    rh, rw = real_bgr.shape[:2]
    ch, cw = cad_bgr.shape[:2]
    if (ch, cw) != (rh, rw):
        cad_bgr = cv2.resize(cad_bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
    if stencil_mask.shape[:2] != (rh, rw):
        stencil_mask = cv2.resize(
            stencil_mask.astype(np.int32), (rw, rh), interpolation=cv2.INTER_NEAREST
        )

    work_scale = float(cfg.get("work_scale", 0.25))
    mode = str(cfg.get("mode", "auto")).lower()
    min_edge_gain = float(cfg.get("min_edge_gain", 0.01))
    fg_mask = stencil_mask > 0

    edge_before = _compute_edge_recall(cad_bgr, fg_mask, real_bgr, work_scale=work_scale)
    eye = np.eye(3, dtype=np.float64)

    if mode == "none":
        return AlignmentResult(
            aligned_cad=cad_bgr,
            aligned_mask=stencil_mask,
            warp_matrix=eye,
            method_used="identity (none)",
            edge_recall_before=edge_before,
            edge_recall_after=edge_before,
            notes="Alignment skipped by configuration.",
        )

    best_H = eye
    best_method = "identity (already aligned)"
    best_edge = edge_before
    best_inliers = 0
    notes = []

    if mode in ("auto", "homography"):
        H_feat, n_inl = _try_feature_homography(
            cad_bgr,
            fg_mask,
            real_bgr,
            feature_type=str(cfg.get("feature_type", "sift")),
            work_scale=work_scale,
            min_inliers=int(cfg.get("min_inliers", 12)),
            ransac_thresh=float(cfg.get("ransac_reproj_thresh", 5.0)),
            max_scale_dev=float(cfg.get("max_scale_dev", 0.15)),
            max_shift_frac=float(cfg.get("max_shift_frac", 0.12)),
        )
        if H_feat is not None:
            warped_cad = cv2.warpPerspective(cad_bgr, H_feat, (rw, rh), flags=cv2.INTER_LINEAR)
            warped_fg = cv2.warpPerspective(
                fg_mask.astype(np.uint8), H_feat, (rw, rh), flags=cv2.INTER_NEAREST
            )
            e_feat = _compute_edge_recall(warped_cad, warped_fg > 0, real_bgr, work_scale=work_scale)
            if e_feat >= best_edge + min_edge_gain:
                best_H = H_feat
                best_method = f"homography_{cfg.get('feature_type', 'sift')}"
                best_edge = e_feat
                best_inliers = n_inl
            else:
                notes.append(f"homography edge_recall={e_feat:.3f} did not beat {best_edge:.3f}")
        else:
            notes.append(f"feature homography rejected (inliers={n_inl})")

    if mode == "ecc" or (mode == "auto" and best_method.startswith("identity")):
        H_ecc = _try_gradient_ecc(
            cad_bgr,
            fg_mask,
            real_bgr,
            work_scale=work_scale,
            iterations=int(cfg.get("ecc_iterations", 80)),
            eps=float(cfg.get("ecc_eps", 1e-5)),
            max_scale_dev=float(cfg.get("max_scale_dev", 0.10)),
            max_shift_frac=float(cfg.get("max_shift_frac", 0.08)),
        )
        if H_ecc is not None:
            warped_cad = cv2.warpPerspective(cad_bgr, H_ecc, (rw, rh), flags=cv2.INTER_LINEAR)
            warped_fg = cv2.warpPerspective(
                fg_mask.astype(np.uint8), H_ecc, (rw, rh), flags=cv2.INTER_NEAREST
            )
            e_ecc = _compute_edge_recall(warped_cad, warped_fg > 0, real_bgr, work_scale=work_scale)
            if e_ecc >= best_edge + min_edge_gain:
                best_H = H_ecc
                best_method = "gradient_ecc"
                best_edge = e_ecc
            else:
                notes.append(f"gradient_ecc edge_recall={e_ecc:.3f} did not beat {best_edge:.3f}")
        else:
            notes.append("gradient_ecc did not converge cleanly")

    if np.allclose(best_H, eye):
        return AlignmentResult(
            aligned_cad=cad_bgr,
            aligned_mask=stencil_mask,
            warp_matrix=eye,
            method_used=best_method,
            edge_recall_before=edge_before,
            edge_recall_after=edge_before,
            inliers=best_inliers,
            notes="; ".join(notes) if notes else "CAD and Real already well-aligned.",
        )

    aligned_cad = cv2.warpPerspective(cad_bgr, best_H, (rw, rh), flags=cv2.INTER_LINEAR)
    aligned_mask = cv2.warpPerspective(
        stencil_mask.astype(np.int32), best_H, (rw, rh), flags=cv2.INTER_NEAREST
    )
    return AlignmentResult(
        aligned_cad=aligned_cad,
        aligned_mask=aligned_mask,
        warp_matrix=best_H,
        method_used=best_method,
        edge_recall_before=edge_before,
        edge_recall_after=best_edge,
        inliers=best_inliers,
        notes="; ".join(notes),
    )
