"""I/O utilities for sample discovery, image/mask loading, and JSON parsing."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


@dataclass
class PartSpec:
    """Metadata and extracted mask information for a single CAD part."""

    name: str
    stencil_value: int
    node_id: int = 0
    raw_area: int = 0
    cleaned_area: int = 0
    visible: bool = False
    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None  # (x1, y1, x2, y2) inclusive-exclusive


@dataclass
class SamplePaths:
    """Resolved file paths for a single inspection sample."""

    sample_id: str
    real_path: Optional[Path]
    cad_path: Optional[Path]
    mask_path: Optional[Path]
    json_path: Optional[Path]
    missing_files: List[str] = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        return (
            self.real_path is not None
            and self.cad_path is not None
            and self.mask_path is not None
            and self.json_path is not None
            and not self.missing_files
        )


def _find_first_existing(directory: Path, candidates: List[str]) -> Optional[Path]:
    for name in candidates:
        p = directory / name
        if p.is_file():
            return p
    return None


def discover_samples(data_dir: Path) -> List[SamplePaths]:
    """Auto-discover samples in ``data_dir``.

    Supports both:
    1. Folder-based layout observed in ``AI_sample_CAD``:
       ``BG_00.png`` (+ optional ``BG_00_TestImage*.png``), ``FG_00.png``,
       ``Mask_00_00.bmp``, ``0000.json`` inside root or subdirectories.
    2. Prefix-based layout:
       ``<ID>_Real.(jpeg|jpg|png)``, ``<ID>_CAD.png``,
       ``<ID>_Mask.(png|bmp)``, ``<ID>_PartNamesToPixelMap.json``.
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    samples: List[SamplePaths] = []
    seen_ids: set[str] = set()

    # 1. Check for prefix-based samples (<ID>_PartNamesToPixelMap.json or <ID>_Real.*)
    prefix_jsons = sorted(data_dir.rglob("*_PartNamesToPixelMap.json"))
    for jpath in prefix_jsons:
        sid = jpath.name[: -len("_PartNamesToPixelMap.json")]
        parent = jpath.parent
        real_p = _find_first_existing(
            parent, [f"{sid}_Real{ext}" for ext in (".jpeg", ".jpg", ".png", ".bmp")]
        )
        cad_p = _find_first_existing(
            parent, [f"{sid}_CAD{ext}" for ext in (".png", ".jpeg", ".jpg", ".bmp")]
        )
        mask_p = _find_first_existing(
            parent, [f"{sid}_Mask{ext}" for ext in (".png", ".bmp", ".tif")]
        )
        missing = []
        if real_p is None:
            missing.append(f"{sid}_Real.*")
        if cad_p is None:
            missing.append(f"{sid}_CAD.*")
        if mask_p is None:
            missing.append(f"{sid}_Mask.*")
        samples.append(
            SamplePaths(
                sample_id=sid,
                real_path=real_p,
                cad_path=cad_p,
                mask_path=mask_p,
                json_path=jpath,
                missing_files=missing,
            )
        )
        seen_ids.add(sid)

    # Also detect incomplete prefix samples that have <ID>_Real.* without a JSON
    for rpath in sorted(data_dir.rglob("*_Real.*")):
        if rpath.suffix.lower() not in IMAGE_EXTS:
            continue
        sid = rpath.stem[: -len("_Real")]
        if sid in seen_ids:
            continue
        parent = rpath.parent
        cad_p = _find_first_existing(
            parent, [f"{sid}_CAD{ext}" for ext in (".png", ".jpeg", ".jpg", ".bmp")]
        )
        mask_p = _find_first_existing(
            parent, [f"{sid}_Mask{ext}" for ext in (".png", ".bmp", ".tif")]
        )
        json_p = _find_first_existing(parent, [f"{sid}_PartNamesToPixelMap.json"])
        missing = []
        if cad_p is None:
            missing.append(f"{sid}_CAD.*")
        if mask_p is None:
            missing.append(f"{sid}_Mask.*")
        if json_p is None:
            missing.append(f"{sid}_PartNamesToPixelMap.json")
        samples.append(
            SamplePaths(
                sample_id=sid,
                real_path=rpath,
                cad_path=cad_p,
                mask_path=mask_p,
                json_path=json_p,
                missing_files=missing,
            )
        )
        seen_ids.add(sid)

    # 2. Check for AI_sample_CAD-style directories (containing BG_00.* / FG_00.* / 0000.json)
    candidate_dirs = [data_dir] + sorted([p for p in data_dir.rglob("*") if p.is_dir()])
    for folder in candidate_dirs:
        has_bg = any((folder / f"BG_00{ext}").is_file() for ext in IMAGE_EXTS)
        has_fg = any((folder / f"FG_00{ext}").is_file() for ext in IMAGE_EXTS)
        has_json = (folder / "0000.json").is_file()
        has_mask = any((folder / f"Mask_00_00{ext}").is_file() for ext in IMAGE_EXTS)
        if not (has_bg or has_fg or has_json or has_mask):
            continue

        cad_p = _find_first_existing(folder, [f"FG_00{ext}" for ext in IMAGE_EXTS])
        mask_p = _find_first_existing(folder, [f"Mask_00_00{ext}" for ext in IMAGE_EXTS])
        json_p = folder / "0000.json" if (folder / "0000.json").is_file() else None

        rel = folder.relative_to(data_dir)
        base_prefix = "Sample1" if str(rel) == "." else re.sub(r"[^A-Za-z0-9_-]+", "_", str(rel))

        # Find BG_00.* and any BG_00_TestImage*.* variants
        bg_files = sorted(
            [
                p
                for p in folder.iterdir()
                if p.is_file()
                and p.suffix.lower() in IMAGE_EXTS
                and p.stem.startswith("BG_00")
            ]
        )
        if not bg_files:
            missing = ["BG_00.*"]
            if cad_p is None:
                missing.append("FG_00.*")
            if mask_p is None:
                missing.append("Mask_00_00.*")
            if json_p is None:
                missing.append("0000.json")
            samples.append(
                SamplePaths(
                    sample_id=base_prefix,
                    real_path=None,
                    cad_path=cad_p,
                    mask_path=mask_p,
                    json_path=json_p,
                    missing_files=missing,
                )
            )
            continue

        for bg_p in bg_files:
            if bg_p.stem == "BG_00":
                sid = base_prefix if base_prefix != "Sample1" else "Sample1_BG_00"
            else:
                suffix = bg_p.stem.replace("BG_00_", "")
                sid = f"{base_prefix}_{suffix}"
            missing = []
            if cad_p is None:
                missing.append("FG_00.*")
            if mask_p is None:
                missing.append("Mask_00_00.*")
            if json_p is None:
                missing.append("0000.json")
            if sid not in seen_ids:
                samples.append(
                    SamplePaths(
                        sample_id=sid,
                        real_path=bg_p,
                        cad_path=cad_p,
                        mask_path=mask_p,
                        json_path=json_p,
                        missing_files=missing,
                    )
                )
                seen_ids.add(sid)

    return samples


def load_bgr_image(path: Path) -> np.ndarray:
    """Load an image as 3-channel uint8 BGR."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Failed to read image: {path}")
    return img


def load_stencil_mask(path: Path) -> np.ndarray:
    """Load segmentation mask as a 2D integer array of StencilValues.

    Handles:
    - 2D grayscale masks (uint8/uint16)
    - 3-channel BGR BMP/PNG masks where StencilValue is stored in one active
      channel (e.g. R channel: BGR = (0, 0, StencilValue)) or duplicated across channels.
    """
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise IOError(f"Failed to read mask: {path}")
    if mask.ndim == 2:
        return mask.astype(np.int32)
    if mask.ndim == 3:
        b, g, r = mask[:, :, 0], mask[:, :, 1], mask[:, :, 2]
        if np.array_equal(b, g) and np.array_equal(b, r):
            return b.astype(np.int32)
        if int(b.max()) == 0 and int(g.max()) == 0:
            return r.astype(np.int32)
        if int(g.max()) == 0 and int(r.max()) == 0:
            return b.astype(np.int32)
        if int(b.max()) == 0 and int(r.max()) == 0:
            return g.astype(np.int32)
        # Fallback: choose channel with highest max or pack RGB
        logger.warning("Mask %s has multi-channel non-trivial RGB; using R channel.", path)
        return r.astype(np.int32)
    raise ValueError(f"Unsupported mask shape {mask.shape} in {path}")


def load_part_map(json_path: Path) -> List[Dict[str, Any]]:
    """Parse part-to-pixel mapping JSON into normalized list of dicts.

    Supports both:
    - ``{"Mask_00_00.bmp": [{"NodeId": 0, "Name": ..., "StencilValue": 1}, ...]}``
    - ``{"part_name": pixel_value, ...}``
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        # Format 1: {"<mask_key>": [{"Name": ..., "StencilValue": ...}, ...]}
        for val in data.values():
            if isinstance(val, list):
                normalized = []
                for item in val:
                    normalized.append(
                        {
                            "Name": str(item["Name"]),
                            "StencilValue": int(item["StencilValue"]),
                            "NodeId": int(item.get("NodeId", 0)),
                        }
                    )
                return normalized
        # Format 2: {"part_name": int_value, ...}
        if all(isinstance(v, (int, float)) for v in data.values()):
            return [
                {"Name": str(k), "StencilValue": int(v), "NodeId": 0}
                for k, v in data.items()
            ]
    elif isinstance(data, list):
        return [
            {
                "Name": str(item["Name"]),
                "StencilValue": int(item["StencilValue"]),
                "NodeId": int(item.get("NodeId", 0)),
            }
            for item in data
        ]

    raise ValueError(f"Unrecognized JSON part-map format in {json_path}")


def extract_clean_part_masks(
    stencil_mask: np.ndarray,
    parts_meta: List[Dict[str, Any]],
    opening_kernel_size: int = 3,
    min_visible_pixels: int = 100,
) -> Tuple[List[PartSpec], Dict[int, np.ndarray]]:
    """Extract binary masks per part and filter anti-aliasing boundary slivers.

    Returns:
        specs: List of ``PartSpec`` in JSON order.
        clean_masks: Dict mapping ``stencil_value`` -> uint8 binary mask (0/1) for visible parts.
    """
    kernel = (
        np.ones((opening_kernel_size, opening_kernel_size), np.uint8)
        if opening_kernel_size > 1
        else None
    )
    specs: List[PartSpec] = []
    clean_masks: Dict[int, np.ndarray] = {}

    for item in parts_meta:
        sv = int(item["StencilValue"])
        raw_bin = (stencil_mask == sv).astype(np.uint8)
        raw_area = int(raw_bin.sum())

        if raw_area == 0:
            specs.append(
                PartSpec(
                    name=item["Name"],
                    stencil_value=sv,
                    node_id=item.get("NodeId", 0),
                    raw_area=0,
                    cleaned_area=0,
                    visible=False,
                    bbox_xyxy=None,
                )
            )
            continue

        if kernel is not None:
            opened = cv2.morphologyEx(raw_bin, cv2.MORPH_OPEN, kernel)
        else:
            opened = raw_bin

        cleaned_area = int(opened.sum())
        visible = cleaned_area >= min_visible_pixels

        bbox_xyxy: Optional[Tuple[int, int, int, int]] = None
        if visible:
            ys, xs = np.where(opened > 0)
            bbox_xyxy = (
                int(xs.min()),
                int(ys.min()),
                int(xs.max()) + 1,
                int(ys.max()) + 1,
            )
            clean_masks[sv] = opened

        specs.append(
            PartSpec(
                name=item["Name"],
                stencil_value=sv,
                node_id=item.get("NodeId", 0),
                raw_area=raw_area,
                cleaned_area=cleaned_area,
                visible=visible,
                bbox_xyxy=bbox_xyxy,
            )
        )

    return specs, clean_masks
