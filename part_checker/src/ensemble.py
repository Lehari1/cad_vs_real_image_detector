"""Ensemble combination and decision calibration for part presence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class PartDecision:
    """Final presence decision and confidence for a single part."""

    label: str           # "PRESENT" | "ABSENT" | "OCCLUDED"
    final_score: Optional[float]
    confidence: float
    classical_score: Optional[float] = None
    deep_score: Optional[float] = None


def decide_part_presence(
    visible: bool,
    method: str,
    classical_score: Optional[float],
    deep_score: Optional[float],
    cfg: Dict[str, Any],
) -> PartDecision:
    """Combine Method A and/or Method B scores into PRESENT/ABSENT/OCCLUDED + confidence."""
    if not visible:
        return PartDecision(
            label="OCCLUDED",
            final_score=None,
            confidence=1.0,
            classical_score=None,
            deep_score=None,
        )

    method = method.lower()
    if method == "classical":
        assert classical_score is not None
        score = float(classical_score)
        thresh = float(cfg.get("classical", {}).get("present_threshold", 0.48))
    elif method == "deep":
        assert deep_score is not None
        score = float(deep_score)
        thresh = float(cfg.get("deep", {}).get("present_threshold", 0.40))
    elif method == "ensemble":
        assert classical_score is not None and deep_score is not None
        ens_cfg = cfg.get("ensemble", {})
        wc = float(ens_cfg.get("classical_weight", 0.60))
        wd = float(ens_cfg.get("deep_weight", 0.40))
        score = (wc * float(classical_score) + wd * float(deep_score)) / max(1e-6, wc + wd)
        thresh = float(ens_cfg.get("present_threshold", 0.49))
    else:
        raise ValueError(f"Unknown scoring method: {method}")

    label = "PRESENT" if score >= thresh else "ABSENT"

    # Confidence: normalized margin from threshold mapped to [0.5, 1.0]
    if label == "PRESENT":
        margin = (score - thresh) / max(1e-6, 1.0 - thresh)
    else:
        margin = (thresh - score) / max(1e-6, thresh)
    confidence = float(min(1.0, max(0.50, 0.50 + 0.50 * margin)))

    return PartDecision(
        label=label,
        final_score=round(score, 4),
        confidence=round(confidence, 4),
        classical_score=round(classical_score, 4) if classical_score is not None else None,
        deep_score=round(deep_score, 4) if deep_score is not None else None,
    )
