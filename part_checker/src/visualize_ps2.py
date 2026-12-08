"""Problem Statement 2 visualization utilities: location, relocation, boundary, and anomaly overlays."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.visualize_ps1 import COLOR_ABSENT, COLOR_PRESENT, shorten_part_name

# Additional BGR colors specific to PS2
COLOR_EXPECTED = (235, 130, 40)  # Blue (CAD expected)
COLOR_MISPLACED = (0, 165, 255)  # Orange (displaced candidate)
COLOR_UNCERTAIN = (0, 220, 220)  # Yellow (uncertain / anomaly / boundary shift)


def save_location_verification_panel(
    sample_id: str,
    real_bgr: np.ndarray,
    cad_bgr: np.ndarray,
    location_results: List[Dict[str, Any]],
    out_path: Path,
    max_display_width: int = 1600,
) -> Path:
    """Create PS2 location-verification assembly panel with centroids, arrows, IDs, and legend."""
    h, w = real_bgr.shape[:2]
    scale = min(1.0, max_display_width / float(w))
    dw, dh = int(round(w * scale)), int(round(h * scale))

    cad_canvas = cv2.resize(cad_bgr, (dw, dh), interpolation=cv2.INTER_AREA).copy()
    real_canvas = cv2.resize(real_bgr, (dw, dh), interpolation=cv2.INTER_AREA).copy()

    font = cv2.FONT_HERSHEY_SIMPLEX
    visible_locs = [r for r in location_results if r.get("status") != "OCCLUDED"]

    # Draw larger boxes first, smaller bolts/nuts on top
    visible_locs.sort(
        key=lambda r: (
            ((r["expected_bbox_xyxy"][2] - r["expected_bbox_xyxy"][0]) * (r["expected_bbox_xyxy"][3] - r["expected_bbox_xyxy"][1]))
            if r.get("expected_bbox_xyxy")
            else 0
        ),
        reverse=True,
    )

    def _sbox(box: List[int]) -> Tuple[int, int, int, int]:
        return (
            int(round(box[0] * scale)),
            int(round(box[1] * scale)),
            int(round(box[2] * scale)),
            int(round(box[3] * scale)),
        )

    def _spt(pt: List[float]) -> Tuple[int, int]:
        return (int(round(pt[0] * scale)), int(round(pt[1] * scale)))

    # 1. Draw CAD expected locations (Blue) on CAD panel & Blue reference on Real panel for flagged items
    for r in visible_locs:
        eb = r.get("expected_bbox_xyxy")
        ec = r.get("expected_centroid_xy")
        if eb:
            x1, y1, x2, y2 = _sbox(eb)
            cv2.rectangle(cad_canvas, (x1, y1), (x2, y2), COLOR_EXPECTED, 2, cv2.LINE_AA)
            if r.get("status") in ("MISPLACED", "ABSENT", "UNCERTAIN"):
                cv2.rectangle(real_canvas, (x1, y1), (x2, y2), COLOR_EXPECTED, 2, cv2.LINE_AA)
        if ec:
            ex, ey = _spt(ec)
            cv2.circle(cad_canvas, (ex, ey), 5, COLOR_EXPECTED, -1, cv2.LINE_AA)
            if r.get("status") in ("MISPLACED", "ABSENT", "UNCERTAIN"):
                cv2.circle(real_canvas, (ex, ey), 6, COLOR_EXPECTED, 2, cv2.LINE_AA)

    # 2. Draw Real detections, displacement arrows, and status boxes
    placed_labels: List[Tuple[int, int, int, int]] = []
    for r in sorted(
        visible_locs,
        key=lambda x: (
            ((x["expected_bbox_xyxy"][2] - x["expected_bbox_xyxy"][0]) * (x["expected_bbox_xyxy"][3] - x["expected_bbox_xyxy"][1]))
            if x.get("expected_bbox_xyxy")
            else 0
        ),
    ):
        status = r["status"]
        sv = r["stencil_value"]
        short = shorten_part_name(r["part_name"], max_len=20)
        conf = r.get("confidence", 0.0)
        eb = r.get("expected_bbox_xyxy")
        ab = r.get("actual_bbox_xyxy")
        ec = r.get("expected_centroid_xy")
        ac = r.get("actual_centroid_xy")
        off_px = r.get("euclidean_offset_px")

        if status == "PRESENT_CORRECT_LOCATION":
            color = COLOR_PRESENT
            box = ab or eb
            if box:
                x1, y1, x2, y2 = _sbox(box)
                cv2.rectangle(real_canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            if ac:
                ax_, ay_ = _spt(ac)
                cv2.drawMarker(real_canvas, (ax_, ay_), color, cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)
            tag = f"#{sv} {short} | OK ({off_px:.0f}px, {conf:.2f})" if off_px is not None else f"#{sv} {short} | OK"
            anchor = _spt(ac) if ac else (x1, y1)
        elif status == "MISPLACED":
            color = COLOR_MISPLACED
            if eb:
                ex1, ey1, ex2, ey2 = _sbox(eb)
                cv2.rectangle(real_canvas, (ex1, ey1), (ex2, ey2), COLOR_EXPECTED, 2, cv2.LINE_AA)
            if ab:
                ax1, ay1, ax2, ay2 = _sbox(ab)
                cv2.rectangle(real_canvas, (ax1, ay1), (ax2, ay2), color, 3, cv2.LINE_AA)
            if ec and ac:
                ex, ey = _spt(ec)
                ax_, ay_ = _spt(ac)
                cv2.circle(real_canvas, (ex, ey), 6, COLOR_EXPECTED, -1, cv2.LINE_AA)
                cv2.drawMarker(real_canvas, (ax_, ay_), color, cv2.MARKER_DIAMOND, 14, 2, cv2.LINE_AA)
                cv2.arrowedLine(real_canvas, (ex, ey), (ax_, ay_), color, 3, tipLength=0.06, line_type=cv2.LINE_AA)
            tag = f"#{sv} {short} | MISPLACED {off_px:.0f}px {r.get('direction','')} ({conf:.2f})"
            anchor = _spt(ac) if ac else (0, 0)
        elif status == "ABSENT":
            color = COLOR_ABSENT
            if eb:
                x1, y1, x2, y2 = _sbox(eb)
                cv2.rectangle(real_canvas, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
            if ec:
                ex, ey = _spt(ec)
                cv2.drawMarker(real_canvas, (ex, ey), color, cv2.MARKER_TILTED_CROSS, 14, 2, cv2.LINE_AA)
            tag = f"#{sv} {short} | ABSENT ({conf:.2f})"
            anchor = _spt(ec) if ec else (0, 0)
        else:  # UNCERTAIN
            color = COLOR_UNCERTAIN
            box = ab or eb
            if box:
                x1, y1, x2, y2 = _sbox(box)
                cv2.rectangle(real_canvas, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
            if ec and ac:
                cv2.arrowedLine(real_canvas, _spt(ec), _spt(ac), color, 2, tipLength=0.12, line_type=cv2.LINE_AA)
            elif ec:
                cv2.circle(real_canvas, _spt(ec), 7, color, 2, cv2.LINE_AA)
            if off_px is not None and off_px > (r.get("tolerance_px") or 999):
                tag = f"#{sv} {short} | UNCERTAIN {off_px:.0f}px ({conf:.2f})"
            elif r.get("surface_anomaly_detected"):
                tag = f"#{sv} {short} | ANOMALY dL={r.get('surface_dL_med', 0):.0f} ({conf:.2f})"
            else:
                tag = f"#{sv} {short} | UNCERTAIN ({conf:.2f})"
            anchor = _spt(ec) if ec else (0, 0)

        cx, cy = anchor
        if eb and ((eb[2] - eb[0]) * (eb[3] - eb[1]) > 150000):
            sb = _sbox(eb)
            cx, cy = sb[0] + 18, sb[1] + 24

        (tw, th), _ = cv2.getTextSize(tag, font, 0.44, 1)
        lx = int(np.clip(cx - tw // 2, 6, dw - tw - 10))
        ly = int(np.clip(cy, th + 10, dh - 10))
        for off in [0, -22, 22, -44, 44, -66, 66, -88, 88]:
            ty = int(np.clip(cy + off, th + 10, dh - 10))
            cand_box = (lx - 3, ty - th - 4, lx + tw + 5, ty + 4)
            if not any(
                not (cand_box[2] < b[0] or cand_box[0] > b[2] or cand_box[3] < b[1] or cand_box[1] > b[3])
                for b in placed_labels
            ):
                ly = ty
                placed_labels.append(cand_box)
                break
        else:
            placed_labels.append((lx - 3, ly - th - 4, lx + tw + 5, ly + 4))

        if abs(ly - cy) > 14:
            cv2.line(real_canvas, (cx, cy), (lx + tw // 2, ly - th // 2), color, 1, cv2.LINE_AA)
        cv2.rectangle(real_canvas, (lx - 3, ly - th - 4), (lx + tw + 5, ly + 4), (18, 18, 18), -1)
        cv2.rectangle(real_canvas, (lx - 3, ly - th - 4), (lx + tw + 5, ly + 4), color, 1)
        cv2.putText(real_canvas, tag, (lx, ly), font, 0.44, (245, 245, 245), 1, cv2.LINE_AA)

    # 3. Legend bar on Real Location Verification panel
    n_ok = sum(1 for r in location_results if r["status"] == "PRESENT_CORRECT_LOCATION")
    n_mis = sum(1 for r in location_results if r["status"] == "MISPLACED")
    n_abs = sum(1 for r in location_results if r["status"] == "ABSENT")
    n_unc = sum(1 for r in location_results if r["status"] == "UNCERTAIN")
    n_occ = sum(1 for r in location_results if r["status"] == "OCCLUDED")

    cv2.rectangle(real_canvas, (10, 10), (740, 68), (18, 18, 18), -1)
    cv2.rectangle(real_canvas, (10, 10), (740, 68), (180, 180, 180), 1)
    cv2.putText(real_canvas, f"{sample_id} - Location Verification (PS2)", (20, 32), font, 0.56, (255, 255, 255), 1, cv2.LINE_AA)

    legend_items = [
        (COLOR_EXPECTED, "CAD Expected"),
        (COLOR_PRESENT, f"OK ({n_ok})"),
        (COLOR_MISPLACED, f"MISPLACED ({n_mis})"),
        (COLOR_ABSENT, f"ABSENT ({n_abs})"),
        (COLOR_UNCERTAIN, f"UNCERTAIN ({n_unc})"),
    ]
    lx_cur = 20
    for col, txt in legend_items:
        cv2.rectangle(real_canvas, (lx_cur, 44), (lx_cur + 13, 57), col, -1)
        cv2.putText(real_canvas, txt, (lx_cur + 18, 55), font, 0.43, (235, 235, 235), 1, cv2.LINE_AA)
        lx_cur += 125
    cv2.putText(real_canvas, f"OCC ({n_occ})", (lx_cur, 55), font, 0.43, (180, 180, 180), 1, cv2.LINE_AA)

    fig, axes = plt.subplots(1, 2, figsize=(20, 7.5), dpi=140)
    axes[0].imshow(cv2.cvtColor(cad_canvas, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Expected CAD Component Locations (Blue)", fontsize=12, fontweight="bold")
    axes[0].axis("off")
    axes[1].imshow(cv2.cvtColor(real_canvas, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Real Image Location Verification & Displacement Arrows", fontsize=12, fontweight="bold")
    axes[1].axis("off")
    fig.suptitle(f"PS2 Location & Relocation Inspection: {sample_id}", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
