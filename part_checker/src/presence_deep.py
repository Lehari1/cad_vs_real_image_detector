"""Method B: Deep pretrained backbone (DINOv2 / CLIP) presence scorer."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class DeepPartScore:
    """Deep feature similarity metrics for a single part."""

    pooled_cosine: float
    spatial_cosine: float
    part_vs_bg_cosine: float
    score: float
    backbone: str


def _crop_square_context(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    part_mask: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    pad_ratio: float = 0.45,
    min_crop_size: int = 96,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract aligned square context crops around the part for patch-token pooling."""
    h, w = real_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    side = max(int(round(max(bw, bh) * (1.0 + 2.0 * pad_ratio))), min_crop_size)
    side = min(side, max(h, w))

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    half = side // 2

    sx1 = max(0, cx - half)
    sy1 = max(0, cy - half)
    sx2 = min(w, sx1 + side)
    sy2 = min(h, sy1 + side)
    sx1 = max(0, sx2 - side)
    sy1 = max(0, sy2 - side)

    cad_crop = cad_bgr[sy1:sy2, sx1:sx2]
    real_crop = real_bgr[sy1:sy2, sx1:sx2]
    mask_crop = (part_mask[sy1:sy2, sx1:sx2] > 0).astype(np.float32)
    return cad_crop, real_crop, mask_crop


class DeepPresenceScorer:
    """Pools spatial patch embeddings inside each part mask (DINOv2) or crop (CLIP)."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = str(cfg.get("model_name", "facebook/dinov2-small"))
        self.fallback_model_name = str(
            cfg.get("fallback_model_name", "openai/clip-vit-base-patch32")
        )
        self.pad_ratio = float(cfg.get("crop_padding_ratio", 0.45))
        self.min_crop_size = int(cfg.get("min_crop_size", 96))

        self.processor = None
        self.model = None
        self.is_clip = False
        self.active_model_name = ""
        self._load_backbone()

    def _load_backbone(self) -> None:
        from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

        for candidate in [self.model_name, self.fallback_model_name]:
            try:
                if "clip" in candidate.lower():
                    self.processor = CLIPProcessor.from_pretrained(candidate)
                    self.model = CLIPModel.from_pretrained(candidate).to(self.device).eval()
                    self.is_clip = True
                else:
                    self.processor = AutoImageProcessor.from_pretrained(candidate)
                    self.model = AutoModel.from_pretrained(candidate).to(self.device).eval()
                    self.is_clip = False
                self.active_model_name = candidate
                logger.info("Loaded deep backbone '%s' on %s", candidate, self.device)
                return
            except Exception as exc:  # pragma: no cover - network/environment dependent
                logger.warning("Failed to load '%s': %s", candidate, exc)

        raise RuntimeError("Could not load any deep backbone (DINOv2 or CLIP).")

    @torch.inference_mode()
    def _extract_patch_grid(self, bgr_crop: np.ndarray) -> torch.Tensor:
        """Return L2-normalized spatial patch embeddings shaped (H_p, W_p, D)."""
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        inputs = self.processor(images=pil_img, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)

        if self.is_clip:
            vision_out = self.model.vision_model(pixel_values=pixel_values)
            tokens = vision_out.last_hidden_state[0, 1:, :]  # drop CLS
        else:
            out = self.model(pixel_values=pixel_values)
            seq = out.last_hidden_state[0]
            # DINOv2 has 1 CLS token (+ optional 4 register tokens) before H_p*W_p patches
            n_patches = seq.shape[0] - 1
            side = int(round(n_patches ** 0.5))
            if side * side != n_patches and seq.shape[0] > 5:
                seq_patches = seq[5:]
                n_patches = seq_patches.shape[0]
                side = int(round(n_patches ** 0.5))
            else:
                seq_patches = seq[1:]
            tokens = seq_patches

        side = int(round(tokens.shape[0] ** 0.5))
        grid = tokens.view(side, side, -1)
        return F.normalize(grid, dim=-1)

    def score_part(
        self,
        cad_bgr: np.ndarray,
        real_bgr: np.ndarray,
        part_mask: np.ndarray,
        bbox_xyxy: Tuple[int, int, int, int],
    ) -> DeepPartScore:
        """Compute masked patch-token cosine similarity between CAD and Real crops."""
        cad_crop, real_crop, mask_crop = _crop_square_context(
            cad_bgr,
            real_bgr,
            part_mask,
            bbox_xyxy,
            pad_ratio=self.pad_ratio,
            min_crop_size=self.min_crop_size,
        )

        cad_grid = self._extract_patch_grid(cad_crop)   # (Hp, Wp, D)
        real_grid = self._extract_patch_grid(real_crop) # (Hp, Wp, D)
        hp, wp, _ = cad_grid.shape

        # Downsample binary part mask to patch-grid resolution
        mask_small = cv2.resize(mask_crop, (wp, hp), interpolation=cv2.INTER_AREA)
        weights = torch.from_numpy(mask_small).to(self.device, dtype=cad_grid.dtype)

        # Ensure at least the peak mask patch is weighted if part is small in crop
        if float(weights.max()) < 0.05:
            cy, cx = hp // 2, wp // 2
            weights[cy, cx] = 1.0
        else:
            # Sharpen focus on core part patches
            weights = torch.clamp(weights, min=0.0)

        w_flat = weights.view(-1, 1)
        w_sum = w_flat.sum().clamp(min=1e-6)

        cad_vecs = cad_grid.view(-1, cad_grid.shape[-1])
        real_vecs = real_grid.view(-1, real_grid.shape[-1])

        # 1. Pooled masked embedding cosine similarity
        cad_pool = F.normalize((cad_vecs * w_flat).sum(dim=0), dim=0)
        real_pool = F.normalize((real_vecs * w_flat).sum(dim=0), dim=0)
        pooled_cos = float(torch.dot(cad_pool, real_pool).item())

        # 2. Spatial patch-wise cosine similarity (weighted average over mask patches)
        patch_cos = (cad_vecs * real_vecs).sum(dim=-1)
        spatial_cos = float(((patch_cos * w_flat.squeeze(-1)).sum() / w_sum).item())

        # 3. Foreground-vs-surround distinctiveness in Real image
        bg_weights = (1.0 - weights).clamp(min=0.0).view(-1, 1)
        if float(bg_weights.sum()) > 1.0:
            real_bg_pool = F.normalize((real_vecs * bg_weights).sum(dim=0), dim=0)
            part_vs_bg = float(torch.dot(real_pool, real_bg_pool).item())
        else:
            part_vs_bg = 0.5

        # Map cosine similarity directly to [0, 1] (no (x+1)/2 floor compression)
        # and apply mild distinctiveness damping only if Real part matches flat surround (>0.85)
        raw_sim = 0.55 * pooled_cos + 0.45 * spatial_cos
        sim_01 = float(np.clip(raw_sim, 0.0, 1.0))
        distinct_bonus = float(np.clip(1.0 - max(0.0, part_vs_bg - 0.85) * 1.5, 0.70, 1.0))
        score = float(np.clip(sim_01 * distinct_bonus, 0.0, 1.0))

        return DeepPartScore(
            pooled_cosine=round(pooled_cos, 4),
            spatial_cosine=round(spatial_cos, 4),
            part_vs_bg_cosine=round(part_vs_bg, 4),
            score=round(score, 4),
            backbone=self.active_model_name,
        )
