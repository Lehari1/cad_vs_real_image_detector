"""Problem Statement 1 visualization utilities: presence/absence overlays and score distributions."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# BGR colors
COLOR_PRESENT = (60, 210, 60)  # Green
COLOR_ABSENT = (50, 50, 235)   # Red


def shorten_part_name(name: str, max_len: int = 24) -> str:
    """Shorten long CAD part identifiers cleanly while keeping suffix numbers."""
    if len(name) <= max_len:
        return name
    if "hex nut" in name.lower():
        tail = name.split("_")[-1]
        return f"hex_nut_{tail}"
    return name[: max_len - 3] + "..."


def _draw_overlay(
    base_bgr: np.ndarray,
    part_records: List[Dict[str, Any]],
    clean_masks: Dict[int, np.ndarray],
    title: str,
    alpha_fill: float = 0.28,
    max_display_width: int = 1600,
) -> np.ndarray:
    """Render semi-transparent green/red masks, contours, non-overlapping labels, and legend."""
    h, w = base_bgr.shape[:2]
    scale = min(1.0, max_display_width / float(w))
    dw, dh = int(round(w * scale)), int(round(h * scale))
    canvas = cv2.resize(base_bgr, (dw, dh), interpolation=cv2.INTER_AREA).copy()
    overlay = canvas.copy()

    # Draw largest parts first (e.g. box), then small bolts/washers on top
    visible_recs = [
        r for r in part_records if r["label"] in ("PRESENT", "ABSENT") and r["stencil_value"] in clean_masks
    ]
    visible_recs.sort(key=lambda r: r.get("cleaned_area", 0), reverse=True)

    n_present = sum(1 for r in visible_recs if r["label"] == "PRESENT")
    n_absent = sum(1 for r in visible_recs if r["label"] == "ABSENT")
    n_occluded = sum(1 for r in part_records if r["label"] == "OCCLUDED")

    # 1. Fill interiors (light fill for huge parts so they don't wash out small parts)
    for rec in visible_recs:
        sv = rec["stencil_value"]
        color = COLOR_PRESENT if rec["label"] == "PRESENT" else COLOR_ABSENT
        m_small = cv2.resize(clean_masks[sv], (dw, dh), interpolation=cv2.INTER_NEAREST) > 0
        area_frac = float(m_small.sum()) / float(dw * dh)
        part_alpha = 0.14 if area_frac > 0.15 else alpha_fill
        overlay[m_small] = (
            (1.0 - part_alpha) * overlay[m_small] + part_alpha * np.array(color, dtype=np.float32)
        ).astype(np.uint8)

    canvas = overlay

    # 2. Draw crisp contours
    for rec in visible_recs:
        sv = rec["stencil_value"]
        color = COLOR_PRESENT if rec["label"] == "PRESENT" else COLOR_ABSENT
        m_small = cv2.resize(clean_masks[sv], (dw, dh), interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(m_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        thickness = 2 if rec.get("cleaned_area", 0) < 100000 else 3
        cv2.drawContours(canvas, contours, -1, color, thickness, lineType=cv2.LINE_AA)

    # 3. Place labels with collision avoidance
    placed_boxes: List[Tuple[int, int, int, int]] = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48
    font_thick = 1

    # Label smaller parts first so bolts/nuts get priority near their centroids
    for rec in sorted(visible_recs, key=lambda r: r.get("cleaned_area", 0)):
        sv = rec["stencil_value"]
        color = COLOR_PRESENT if rec["label"] == "PRESENT" else COLOR_ABSENT
        m_small = cv2.resize(clean_masks[sv], (dw, dh), interpolation=cv2.INTER_NEAREST) > 0
        ys, xs = np.where(m_small)
        if len(xs) == 0:
            continue
        cx, cy = int(np.median(xs)), int(np.median(ys))
        if rec.get("cleaned_area", 0) > 150000:
            cx = int(xs.min()) + 16
            cy = int(ys.min()) + 28

        short = shorten_part_name(rec["name"])
        score_val = rec.get("final_score")
        text = f"{short} ({score_val:.2f})" if score_val is not None else short
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, font_thick)

        chosen_x = int(np.clip(cx - tw // 2, 6, dw - tw - 10))
        chosen_y = int(np.clip(cy, th + 10, dh - 10))
        for offset in [0, -24, 24, -48, 48, -72, 72, -96, 96]:
            ty = int(np.clip(cy + offset, th + 10, dh - 10))
            cand = (chosen_x - 3, ty - th - 4, chosen_x + tw + 5, ty + 4)
            overlaps = any(
                not (cand[2] < b[0] or cand[0] > b[2] or cand[3] < b[1] or cand[1] > b[3])
                for b in placed_boxes
            )
            if not overlaps:
                chosen_y = ty
                placed_boxes.append(cand)
                break
        else:
            placed_boxes.append((chosen_x - 3, chosen_y - th - 4, chosen_x + tw + 5, chosen_y + 4))

        if abs(chosen_y - cy) > 14:
            cv2.line(canvas, (cx, cy), (chosen_x + tw // 2, chosen_y - th // 2), color, 1, cv2.LINE_AA)

        cv2.rectangle(canvas, (chosen_x - 3, chosen_y - th - 4), (chosen_x + tw + 5, chosen_y + 4), (20, 20, 20), -1)
        cv2.rectangle(canvas, (chosen_x - 3, chosen_y - th - 4), (chosen_x + tw + 5, chosen_y + 4), color, 1)
        cv2.putText(canvas, text, (chosen_x, chosen_y), font, font_scale, (245, 245, 245), font_thick, cv2.LINE_AA)

    # 4. Legend & title bar
    legend_h = 54
    cv2.rectangle(canvas, (10, 10), (470, 10 + legend_h), (18, 18, 18), -1)
    cv2.rectangle(canvas, (10, 10), (470, 10 + legend_h), (180, 180, 180), 1)
    cv2.putText(canvas, title, (20, 32), font, 0.56, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (20, 42), (34, 54), COLOR_PRESENT, -1)
    cv2.putText(canvas, f"PRESENT ({n_present})", (40, 53), font, 0.46, (230, 255, 230), 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (165, 42), (179, 54), COLOR_ABSENT, -1)
    cv2.putText(canvas, f"ABSENT ({n_absent})", (185, 53), font, 0.46, (230, 230, 255), 1, cv2.LINE_AA)

    cv2.putText(canvas, f"OCCLUDED ({n_occluded})", (310, 53), font, 0.46, (190, 190, 190), 1, cv2.LINE_AA)
    return canvas


def _highlight_subset(
    base_bgr: np.ndarray,
    part_records: List[Dict[str, Any]],
    clean_masks: Dict[int, np.ndarray],
    target_label: str,
    color: Tuple[int, int, int],
    max_width: int = 900,
) -> np.ndarray:
    """Highlight only parts with ``target_label`` on a dimmed copy of ``base_bgr``."""
    h, w = base_bgr.shape[:2]
    scale = min(1.0, max_width / float(w))
    dw, dh = int(round(w * scale)), int(round(h * scale))
    small = cv2.resize(base_bgr, (dw, dh), interpolation=cv2.INTER_AREA)
    dimmed = (small.astype(np.float32) * 0.45).astype(np.uint8)

    subset = [
        r for r in part_records if r["label"] == target_label and r["stencil_value"] in clean_masks
    ]
    for rec in sorted(subset, key=lambda r: r.get("cleaned_area", 0), reverse=True):
        sv = rec["stencil_value"]
        m_small = cv2.resize(clean_masks[sv], (dw, dh), interpolation=cv2.INTER_NEAREST)
        mask_b = m_small > 0
        area_frac = float(mask_b.sum()) / float(dw * dh)
        alpha = 0.25 if area_frac > 0.15 else 0.45
        dimmed[mask_b] = (
            (1.0 - alpha) * small[mask_b] + alpha * np.array(color, dtype=np.float32)
        ).astype(np.uint8)
        contours, _ = cv2.findContours(m_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(dimmed, contours, -1, color, 2, lineType=cv2.LINE_AA)
    return dimmed


def save_sample_visualizations(
    sample_id: str,
    real_bgr: np.ndarray,
    cad_bgr: np.ndarray,
    part_records: List[Dict[str, Any]],
    clean_masks: Dict[int, np.ndarray],
    out_dir: Path,
) -> Dict[str, Path]:
    """Generate and save overlay_real.png, overlay_cad.png, and comparison_panel.png."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    real_ov = _draw_overlay(
        real_bgr, part_records, clean_masks, title=f"{sample_id} - Real Image Overlay"
    )
    cad_ov = _draw_overlay(
        cad_bgr, part_records, clean_masks, title=f"{sample_id} - CAD Image Overlay"
    )

    real_ov_path = out_dir / "overlay_real.png"
    cad_ov_path = out_dir / "overlay_cad.png"
    cv2.imwrite(str(real_ov_path), real_ov)
    cv2.imwrite(str(cad_ov_path), cad_ov)

    p1 = cv2.resize(real_bgr, (900, int(900 * real_bgr.shape[0] / real_bgr.shape[1])))
    p2 = cv2.resize(cad_bgr, (p1.shape[1], p1.shape[0]))
    p3 = _highlight_subset(real_bgr, part_records, clean_masks, "PRESENT", COLOR_PRESENT, max_width=900)
    p4 = _highlight_subset(real_bgr, part_records, clean_masks, "ABSENT", COLOR_ABSENT, max_width=900)

    n_pres = sum(1 for r in part_records if r["label"] == "PRESENT")
    n_abs = sum(1 for r in part_records if r["label"] == "ABSENT")

    panels = [
        (p1, "Real Photo"),
        (p2, "Aligned CAD Render"),
        (p3, f"Present Parts ({n_pres})"),
        (p4, f"Absent Parts ({n_abs})"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(22, 5.5), dpi=140)
    for ax, (img, label) in zip(axes, panels):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(label, fontsize=12, fontweight="bold", pad=8)
        ax.axis("off")
    fig.suptitle(f"PS1 Assembly Inspection: {sample_id}", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    panel_path = out_dir / "comparison_panel.png"
    fig.savefig(panel_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "overlay_real": real_ov_path,
        "overlay_cad": cad_ov_path,
        "comparison_panel": panel_path,
    }


def save_score_distribution_plot(
    all_rows: List[Dict[str, Any]],
    thresholds: Dict[str, float],
    out_path: Path,
) -> Optional[Path]:
    """Plot Classical, Deep, and Ensemble score distributions across all visible parts."""
    vis = [r for r in all_rows if r.get("label") in ("PRESENT", "ABSENT")]
    if not vis:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=140)
    configs = [
        ("classical_score", "Method A: Classical", thresholds.get("classical", 0.50)),
        ("deep_score", "Method B: Deep (DINOv2)", thresholds.get("deep", 0.62)),
        ("ensemble_score", "Ensemble Score", thresholds.get("ensemble", 0.56)),
    ]

    for ax, (col, title, thresh) in zip(axes, configs):
        pres_vals = [r[col] for r in vis if r.get("label") == "PRESENT" and r.get(col) is not None]
        abs_vals = [r[col] for r in vis if r.get("label") == "ABSENT" and r.get(col) is not None]
        if not pres_vals and not abs_vals:
            ax.set_visible(False)
            continue
        bins = np.linspace(0.0, 1.0, 21)
        if pres_vals:
            ax.hist(pres_vals, bins=bins, alpha=0.72, color="#2ca02c", label=f"PRESENT (n={len(pres_vals)})")
        if abs_vals:
            ax.hist(abs_vals, bins=bins, alpha=0.78, color="#d62728", label=f"ABSENT (n={len(abs_vals)})")
        ax.axvline(thresh, color="#111111", linestyle="--", linewidth=1.8, label=f"Threshold={thresh:.2f}")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Presence Score")
        ax.set_ylabel("Part Count")
        ax.set_xlim(0.0, 1.0)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    fig.suptitle("PS1 Score Distribution Across All Visible Parts (All Samples)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
