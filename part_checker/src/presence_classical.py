"""Method A: Classical computer-vision presence scorer (domain-robust CAD vs Real)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np


@dataclass
class ClassicalPartScore:
    """Detailed classical feature scores for a single part."""

    edge_recall: float
    grad_corr: float
    ssim: float
    fg_contrast: float
    hist_sim: float
    score: float


def _crop_with_context(
    img: np.ndarray,
    mask: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    pad_ratio: float = 0.35,
    min_pad: int = 24,
    max_pad: int = 120,
    max_side: int = 384,
) -> Tuple[np.ndarray, np.ndarray]:
    """Crop image and binary mask around bbox with context padding and downscale if huge."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    pad_x = int(np.clip(bw * pad_ratio, min_pad, max_pad))
    pad_y = int(np.clip(bh * pad_ratio, min_pad, max_pad))

    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w, x2 + pad_x)
    cy2 = min(h, y2 + pad_y)

    crop_img = img[cy1:cy2, cx1:cx2]
    crop_mask = mask[cy1:cy2, cx1:cx2]

    ch, cw = crop_img.shape[:2]
    longest = max(ch, cw)
    if longest > max_side:
        scale = max_side / float(longest)
        nw, nh = max(16, int(round(cw * scale))), max(16, int(round(ch * scale)))
        crop_img = cv2.resize(crop_img, (nw, nh), interpolation=cv2.INTER_AREA)
        crop_mask = cv2.resize(crop_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

    return crop_img, (crop_mask > 0).astype(np.uint8)


def _compute_masked_ssim(
    cad_gray: np.ndarray,
    real_gray: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Luminance-normalized (z-scored) structural similarity inside ``mask`` clipped to [0, 1]."""
    m = mask > 0
    if int(m.sum()) < 16:
        return 0.0

    c = cad_gray.astype(np.float32)
    r = real_gray.astype(np.float32)
    c_vals, r_vals = c[m], r[m]
    c_norm = (c - float(c_vals.mean())) / (float(c_vals.std()) + 1e-5)
    r_norm = (r - float(r_vals.mean())) / (float(r_vals.std()) + 1e-5)

    mu1 = cv2.GaussianBlur(c_norm, (7, 7), 1.5)
    mu2 = cv2.GaussianBlur(r_norm, (7, 7), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = np.maximum(0.0, cv2.GaussianBlur(c_norm * c_norm, (7, 7), 1.5) - mu1_sq)
    sigma2_sq = np.maximum(0.0, cv2.GaussianBlur(r_norm * r_norm, (7, 7), 1.5) - mu2_sq)
    sigma12 = cv2.GaussianBlur(c_norm * r_norm, (7, 7), 1.5) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    num = (2.0 * mu1_mu2 + C1) * (2.0 * sigma12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2) + 1e-8
    ssim_map = num / den
    return float(np.clip(float(ssim_map[m].mean()), 0.0, 1.0))


def _compute_shift_tolerant_grad_corr(
    cad_gray: np.ndarray,
    real_gray: np.ndarray,
    mask: np.ndarray,
    max_shift: int = 8,
) -> float:
    """Best local normalized correlation of gradient magnitudes within +/-max_shift px in [0, 1]."""
    c_blur = cv2.GaussianBlur(cad_gray.astype(np.float32), (3, 3), 0.8)
    r_blur = cv2.GaussianBlur(real_gray.astype(np.float32), (3, 3), 0.8)

    cgx = cv2.Sobel(c_blur, cv2.CV_32F, 1, 0, ksize=3)
    cgy = cv2.Sobel(c_blur, cv2.CV_32F, 0, 1, ksize=3)
    cmag = cv2.GaussianBlur(np.hypot(cgx, cgy), (5, 5), 1.2)

    rgx = cv2.Sobel(r_blur, cv2.CV_32F, 1, 0, ksize=3)
    rgy = cv2.Sobel(r_blur, cv2.CV_32F, 0, 1, ksize=3)
    rmag = cv2.GaussianBlur(np.hypot(rgx, rgy), (5, 5), 1.2)

    m_dil = cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0
    if int(m_dil.sum()) < 16:
        return 0.0

    h, w = cmag.shape
    c_vec = cmag[m_dil]
    c_std = float(c_vec.std())
    if c_std < 1e-5:
        return 0.0
    c_zero = (c_vec - float(c_vec.mean())) / (c_std + 1e-6)

    ys, xs = np.where(m_dil)
    best_corr = 0.0
    step = 2 if max_shift >= 6 else 1
    for dy in range(-max_shift, max_shift + 1, step):
        for dx in range(-max_shift, max_shift + 1, step):
            ny = np.clip(ys + dy, 0, h - 1)
            nx = np.clip(xs + dx, 0, w - 1)
            r_vec = rmag[ny, nx]
            r_std = float(r_vec.std())
            if r_std < 1e-5:
                continue
            r_zero = (r_vec - float(r_vec.mean())) / (r_std + 1e-6)
            corr = float(np.mean(c_zero * r_zero))
            if corr > best_corr:
                best_corr = corr

    return float(np.clip(best_corr, 0.0, 1.0))


def _compute_edge_and_contrast(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    crop_mask: np.ndarray,
    full_part_area: int,
    crop_asm: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    """Compute (edge_recall, fg_contrast_and_texture, hist_similarity)."""
    cad_gray = cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2GRAY)
    real_gray = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    cad_eq = clahe.apply(cad_gray)
    real_eq = clahe.apply(real_gray)

    cad_edges = cv2.Canny(cad_eq, 35, 110) > 0
    real_edges = cv2.Canny(real_eq, 35, 110) > 0

    m_dil = cv2.dilate(crop_mask, np.ones((5, 5), np.uint8)) > 0
    cad_part_edges = cad_edges & m_dil

    real_edges_tol = cv2.dilate(real_edges.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    n_cad_edges = int(cad_part_edges.sum())
    if n_cad_edges > 0:
        edge_recall = float((cad_part_edges & real_edges_tol).sum() / n_cad_edges)
    else:
        edge_recall = 0.5

    # Foreground non-background ratio & interior texture energy
    m_in = crop_mask > 0
    ring_outer = cv2.dilate(crop_mask, np.ones((23, 23), np.uint8)) > 0
    ring_inner = cv2.dilate(crop_mask, np.ones((5, 5), np.uint8)) > 0
    ring = ring_outer & (~ring_inner)

    real_lab = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Check if this part sits on the exterior silhouette boundary of the CAD assembly
    is_exterior = False
    if crop_asm is not None and full_part_area < 50000:
        cad_fg = crop_asm > 0
        ext_bg = (~cad_fg) & (cv2.dilate(crop_mask, np.ones((9, 9), np.uint8)) == 0)
        box_only = cad_fg & (~m_in)
        if (
            int((ring & (~cad_fg)).sum()) >= 0.25 * max(1, int(ring.sum()))
            and int(ext_bg.sum()) >= 30
            and int(box_only.sum()) >= 30
        ):
            is_exterior = True

    if is_exterior:
        # Compare protruding part pixels against exterior background vs assembly metal
        near_box = cv2.dilate(box_only.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        pure_part = m_in & (~near_box)
        if int(pure_part.sum()) < 15:
            pure_part = m_in
        bg_med = np.median(real_lab[ext_bg], axis=0)
        box_med = np.median(real_lab[box_only], axis=0)
        pvals = real_lab[pure_part]
        d_bg = np.linalg.norm(pvals - bg_med, axis=1)
        d_box = np.linalg.norm(pvals - box_med, axis=1)
        closer_metal = float((d_box < d_bg).mean())
        fg_contrast = float(np.clip(closer_metal * 1.6, 0.0, 1.0))
        # Damp spurious box-wall edge recall when exterior region is actually background
        if closer_metal < 0.25:
            edge_recall *= closer_metal / 0.25
    else:
        if int(ring.sum()) >= 20 and int(m_in.sum()) >= 16:
            ring_med = np.median(real_lab[ring], axis=0)
            dist = np.linalg.norm(real_lab[m_in] - ring_med, axis=1)
            fg_ratio = float((dist > 12.0).mean())
        else:
            fg_ratio = 0.5

        # Large structural faces (>150k px, e.g. housing box) are naturally flat painted metal
        if full_part_area < 150000 and int(m_in.sum()) >= 16:
            tex_energy = float(min(1.0, float(real_gray[m_in].std()) / 22.0))
            fg_contrast = float(np.clip(0.55 * tex_energy + 0.45 * fg_ratio, 0.0, 1.0))
        else:
            fg_contrast = float(np.clip(0.65 * edge_recall + 0.35 * fg_ratio, 0.0, 1.0))

    # Histogram similarity on CLAHE-normalized intensities
    c_vals = cad_eq[m_in]
    r_vals = real_eq[m_in]
    if len(c_vals) >= 16 and len(r_vals) >= 16:
        c_hist = cv2.calcHist([c_vals], [0], None, [16], [0, 256])
        r_hist = cv2.calcHist([r_vals], [0], None, [16], [0, 256])
        cv2.normalize(c_hist, c_hist)
        cv2.normalize(r_hist, r_hist)
        bhat = float(cv2.compareHist(c_hist, r_hist, cv2.HISTCMP_BHATTACHARYYA))
        hist_sim = float(np.clip(1.0 - bhat, 0.0, 1.0))
    else:
        hist_sim = 0.5

    return float(edge_recall), float(fg_contrast), float(hist_sim)


def score_part_classical(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    part_mask: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    cfg: Dict[str, Any],
    assembly_mask: Optional[np.ndarray] = None,
) -> ClassicalPartScore:
    """Score presence of a single visible CAD part in the Real image using classical CV."""
    full_part_area = int((part_mask > 0).sum())
    crop_cad, crop_mask = _crop_with_context(cad_bgr, part_mask, bbox_xyxy)
    crop_real, _ = _crop_with_context(real_bgr, part_mask, bbox_xyxy)
    crop_asm: Optional[np.ndarray] = None
    if assembly_mask is not None:
        _, crop_asm = _crop_with_context(cad_bgr, (assembly_mask > 0).astype(np.uint8), bbox_xyxy)

    cad_gray = cv2.cvtColor(crop_cad, cv2.COLOR_BGR2GRAY)
    real_gray = cv2.cvtColor(crop_real, cv2.COLOR_BGR2GRAY)

    edge_recall, fg_contrast, hist_sim = _compute_edge_and_contrast(
        crop_cad, crop_real, crop_mask, full_part_area, crop_asm=crop_asm
    )
    grad_corr = _compute_shift_tolerant_grad_corr(cad_gray, real_gray, crop_mask)
    ssim = _compute_masked_ssim(cad_gray, real_gray, crop_mask)

    weights = cfg.get("weights", {})
    w_edge = float(weights.get("edge_recall", 0.45))
    w_grad = float(weights.get("grad_corr", 0.20))
    w_ssim = float(weights.get("ssim", 0.10))
    w_fg = float(weights.get("fg_contrast", 0.25))
    w_sum = max(1e-6, w_edge + w_grad + w_ssim + w_fg)

    total = (
        w_edge * edge_recall
        + w_grad * grad_corr
        + w_ssim * ssim
        + w_fg * fg_contrast
    ) / w_sum

    return ClassicalPartScore(
        edge_recall=round(edge_recall, 4),
        grad_corr=round(grad_corr, 4),
        ssim=round(ssim, 4),
        fg_contrast=round(fg_contrast, 4),
        hist_sim=round(hist_sim, 4),
        score=round(float(np.clip(total, 0.0, 1.0)), 4),
    )
