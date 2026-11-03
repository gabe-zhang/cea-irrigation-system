"""Plant canopy analysis using RGB hue, saturation, and value."""

from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np

_HUE_THRESHOLDS = dict(
    h_healthy_lo=34, h_healthy_hi=59,
    h_yellow_lo=29,  h_yellow_hi=34,
    s_min=70, v_min=35, s_max=245, v_max=205,
)

def _build_foliage_masks(
    hsv: np.ndarray,
    thresholds: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (healthy, yellow, foliage) boolean masks from an HSV image.

    Args:
        hsv: H x W x 3 HSV image (OpenCV convention, H in [0, 180]).
        thresholds: Dict with keys:
            h_healthy_lo, h_healthy_hi  -- inclusive hue range for healthy green
            h_yellow_lo,  h_yellow_hi   -- inclusive hue range for yellow
            s_min, v_min                -- minimum saturation and value
            and optionally s_max, v_max for upper bounds
    """
    h_chan = hsv[..., 0]
    s_chan = hsv[..., 1]
    v_chan = hsv[..., 2]

    s_min = thresholds.get("s_min", 35)
    v_min = thresholds.get("v_min", 35)
    s_max = thresholds.get("s_max", 255)
    v_max = thresholds.get("v_max", 255)

    sv_ok = (s_chan >= s_min) & (s_chan <= s_max) & (v_chan >= v_min) & (v_chan <= v_max)
    healthy_mask = sv_ok & (h_chan >= thresholds["h_healthy_lo"]) & (h_chan <= thresholds["h_healthy_hi"])
    yellow_mask  = sv_ok & (h_chan >= thresholds["h_yellow_lo"])  & (h_chan <  thresholds["h_yellow_hi"])
    foliage_mask = healthy_mask | yellow_mask
    return healthy_mask, yellow_mask, foliage_mask


@dataclass
class PlantAnalysisResult:
    """Detection and canopy health analysis result for a plant region."""
    bbox: tuple[int, int, int, int]  # (x, y, w, h) in pixel coordinates
    label: str                       # e.g., "Potted Plant"
    confidence: float                # 0.0 to 1.0
    status: str                      # "HEALTHY", "YELLOWING WARNING"
    healthy_pct: float               # Percentage of green foliage
    yellowing_pct: float             # Percentage of yellowing foliage
    mean_hue: float                  # Mean Hue value (0-180 in OpenCV)
    color_bgr: tuple[int, int, int]  # Visual status color (BGR)
    canopy_coverage: float           # Percentage of bbox area that is plant foliage
    hue_index: float = 0.0                  # RGB hue vegetation index (0.0 to 1.0)


def hue_vegetation_index(hue: float) -> float:
    """Map OpenCV Hue (0-180) to a linear RGB hue vegetation index from 0.0 to 1.0.
    
    Linear calibration from 0 to 60:
      - 0.00: Red/Brown / Necrosis (H = 0 or H >= 165)
      - 0.50: Yellow / Chlorosis (H = 30)
      - 1.00: Vibrant Green / Healthy (H >= 60)
    """
    h = 0.0 if hue >= 165.0 else float(hue)
    return float(np.clip(h / 60.0, 0.0, 1.0))


def analyze_plant_crop(crop: np.ndarray) -> tuple[str, float, float, float, tuple[int, int, int], float]:
    """Analyze plant canopy health using pure Hue (HSV) color space for green and yellowing.
    
    Brown pixels are ignored -- they do not count toward coverage or health status.

    Returns:
        tuple of (status_text, healthy_pct, yellowing_pct, mean_hue, color_bgr, canopy_coverage)
    """
    if crop is None or crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 5:
        return "NO VEGETATION", 0.0, 0.0, 0.0, (128, 128, 128), 0.0

    total_bbox_pixels = crop.shape[0] * crop.shape[1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    healthy_mask, yellow_mask, foliage_mask = _build_foliage_masks(hsv, _HUE_THRESHOLDS)

    n_plant = int(np.count_nonzero(foliage_mask))
    if n_plant < 30:
        return "NO VEGETATION", 0.0, 0.0, 0.0, (128, 128, 128), 0.0

    n_healthy = int(np.count_nonzero(healthy_mask))
    n_yellow  = int(np.count_nonzero(yellow_mask))
    healthy_pct   = (n_healthy / n_plant) * 100.0
    yellowing_pct = (n_yellow  / n_plant) * 100.0

    mean_hue = float(np.mean(hsv[..., 0][foliage_mask]))
    canopy_coverage = (n_plant / total_bbox_pixels) * 100.0

    if yellowing_pct >= 25.0:
        status = "YELLOWING WARNING"
        color: tuple[int, int, int] = (0, 180, 255)  # Amber
    else:
        status = "HEALTHY"
        color = (30, 210, 30)  # Green

    return status, healthy_pct, yellowing_pct, mean_hue, color, canopy_coverage


