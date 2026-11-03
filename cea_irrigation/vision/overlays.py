"""Frame annotations and RGB hue heatmaps, independent of detector ownership."""

from __future__ import annotations
import cv2
import numpy as np
from cea_irrigation.vision.analysis import PlantAnalysisResult, hue_vegetation_index, _build_foliage_masks, _HUE_THRESHOLDS

def _create_rdylgn_lut() -> np.ndarray:
    """Create 256-entry BGR lookup table for RdYlGn (Red-Yellow-Green) colormap."""
    lut = np.zeros((256, 3), dtype=np.uint8)
    control_points = [
        (0, (0, 0, 200)),      # Red
        (64, (0, 128, 255)),   # Orange
        (128, (0, 230, 230)),  # Yellow
        (192, (0, 200, 100)),  # Yellow-Green
        (255, (0, 180, 0)),    # Green
    ]
    for i in range(len(control_points) - 1):
        idx0, c0 = control_points[i]
        idx1, c1 = control_points[i + 1]
        steps = idx1 - idx0
        for step in range(steps):
            t = step / steps
            lut[idx0 + step] = [
                int(c0[c] * (1.0 - t) + c1[c] * t) for c in range(3)
            ]
    lut[255] = control_points[-1][1]
    return lut


RDYLGN_LUT = _create_rdylgn_lut()

def _compute_scale(w: int) -> float:
    """Compute font/UI scale factor from frame width."""
    return max(0.35, min(0.58, w / 700.0))


def _draw_semitransparent_bg(
    out: np.ndarray,
    rect: tuple[int, int, int, int],
    alpha: float = 0.75,
) -> None:
    """Draw a semi-transparent dark panel at rect = (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = rect
    overlay = out.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0, out)
    cv2.rectangle(out, (x1, y1), (x2, y2), (80, 80, 80), 1)


def _status_color(hue_index: float) -> tuple[int, int, int]:
    """Map a RGB hue vegetation index to a BGR status color.

    Thresholds:
        hue_index < 0.3  -> red    (stressed)
        hue_index <= 0.45 -> amber  (warning)
        hue_index > 0.45 -> green  (healthy)
    """
    if hue_index < 0.3:
        return (0, 0, 230)    # Red
    if hue_index <= 0.45:
        return (0, 180, 255)  # Amber
    return (30, 210, 30)      # Green


def draw_overlay(
    frame: np.ndarray,
    results: list[PlantAnalysisResult],
    latency_ms: float = 0.0,
    show_bbox: bool = True,
    *, tpu_available: bool,
) -> np.ndarray:
    """Annotate frame with bounding boxes, health status badges, and Coral Edge TPU telemetry."""
    if frame is None or frame.size == 0:
        return frame

    out = frame.copy()
    h, w = out.shape[:2]
    scale = _compute_scale(w)
    font = cv2.FONT_HERSHEY_SIMPLEX
    tag_h = int(22 * (scale / 0.5))

    # Draw detected plant bounding boxes & status badges
    for res in results:
        bx, by, bw, bh = res.bbox
        hue_index = res.hue_index if res.hue_index > 0.0 else hue_vegetation_index(res.mean_hue)
        color = _status_color(hue_index)

        if show_bbox:
            cv2.rectangle(out, (bx, by), (bx + bw, by + bh), color, 2)

        line1_text = f"VI: {hue_index:.2f}, Coverage: {res.canopy_coverage:.0f}%"
        tag_y1 = max(0, by - tag_h) if by >= tag_h else by
        tag_y2 = by if by >= tag_h else min(h, by + tag_h)
        tag_w = max(bw, int(180 * (scale / 0.5)))

        cv2.rectangle(out, (bx, tag_y1), (min(w, bx + tag_w), tag_y2), color, -1)
        text_color = (255, 255, 255) if hue_index < 0.3 else (0, 0, 0)
        cv2.putText(out, line1_text, (bx + 4, tag_y1 + int(16 * (scale / 0.5))), font, scale, text_color, 1, cv2.LINE_AA)

    _draw_hud(out, latency_ms, scale, tpu_available=tpu_available)
    return out


def draw_full_frame_heatmap(
    frame: np.ndarray,
    latency_ms: float = 0.0,
    show_hud: bool = True,
    dim_background: bool = True,
    *, tpu_available: bool,
) -> np.ndarray:
    """Render RGB hue heatmap overlay across all plant foliage in the full frame with dimmed background."""
    if frame is None or frame.size == 0:
        return frame

    h, w = frame.shape[:2]
    scale = _compute_scale(w)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    _, _, foliage_mask = _build_foliage_masks(hsv, _HUE_THRESHOLDS)

    out = cv2.convertScaleAbs(frame, alpha=0.4).copy() if dim_background else frame.copy()

    if np.any(foliage_mask):
        h_chan = hsv[..., 0]
        h_float = h_chan.astype(np.float32)
        lut_indices = np.zeros_like(h_float)

        # Yellow foliage: map H [29, 34) -> LUT indices [80, 160) (amber to yellow-green)
        m_y = (h_chan >= 29) & (h_chan < 34)
        lut_indices[m_y] = 80.0 + ((h_float[m_y] - 29.0) / 5.0) * 80.0

        # Green foliage: map H [34, 60) -> LUT indices [160, 255] (vibrant green)
        m_g = (h_chan >= 34) & (h_chan < 60)
        lut_indices[m_g] = 160.0 + ((h_float[m_g] - 34.0) / 26.0) * 95.0

        colored_foliage = RDYLGN_LUT[np.clip(lut_indices, 0, 255).astype(np.uint8)]
        out[foliage_mask] = colored_foliage[foliage_mask]

    _draw_heatmap_legend(out, scale)
    if show_hud:
        _draw_hud(out, latency_ms, scale, tpu_available=tpu_available)
    return out


def _draw_heatmap_legend(out: np.ndarray, scale: float) -> None:
    """Draw RGB hue RdYlGn color legend bar in the bottom-left corner."""
    h, w = out.shape[:2]
    if w < 120 or h < 60:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX

    bar_w = int(140 * (scale / 0.5))
    bar_h = int(10 * (scale / 0.5))
    pad   = int(8  * (scale / 0.5))
    bg_w  = bar_w + pad * 2
    bg_h  = int(36 * (scale / 0.5))
    leg_x = 10
    leg_y = max(6, h - bg_h - 10)

    _draw_semitransparent_bg(out, (leg_x, leg_y, leg_x + bg_w, leg_y + bg_h))

    text_y = leg_y + int(12 * (scale / 0.5))
    cv2.putText(out, "Stressed", (leg_x + pad, text_y), font, scale * 0.7, (0, 100, 255), 1, cv2.LINE_AA)
    healthy_text = "Healthy"
    (th_w, _), _ = cv2.getTextSize(healthy_text, font, scale * 0.7, 1)
    cv2.putText(out, healthy_text, (leg_x + pad + bar_w - th_w, text_y), font, scale * 0.7, (50, 220, 50), 1, cv2.LINE_AA)

    bar_x = leg_x + pad
    bar_y = leg_y + int(18 * (scale / 0.5))
    grad_1d = RDYLGN_LUT[np.linspace(0, 255, bar_w).astype(np.uint8)]
    out[bar_y : bar_y + bar_h, bar_x : bar_x + bar_w] = np.tile(grad_1d, (bar_h, 1, 1))
    cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (120, 120, 120), 1)


def _draw_hud(out: np.ndarray, latency_ms: float = 0.0, scale: float = 0.5, *, tpu_available: bool) -> None:
    """Draw Coral Edge TPU latency and status badge in bottom-right corner."""
    h, w = out.shape[:2]
    if w < 120 or h < 60:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    fps = 1000.0 / max(latency_ms, 0.1) if latency_ms > 0 else 0.0

    if tpu_available:
        hud_text  = f"Coral TPU: {latency_ms:.1f} ms ({fps:.0f} FPS)"
        dot_color = (0, 255, 0)
        hud_bg_w  = int(240 * (scale / 0.5))
    else:
        hud_text  = "TPU: Disconnected (Plant AI Inactive)"
        dot_color = (0, 0, 255)
        hud_bg_w  = int(280 * (scale / 0.5))

    hud_bg_h = int(24 * (scale / 0.5))
    hud_x = max(6, w - hud_bg_w - 6)
    hud_y = max(6, h - hud_bg_h - 6)

    _draw_semitransparent_bg(out, (hud_x, hud_y, hud_x + hud_bg_w, hud_y + hud_bg_h))

    cv2.circle(out, (hud_x + 10, hud_y + hud_bg_h // 2), max(3, int(4 * (scale / 0.5))), dot_color, -1)
    cv2.putText(out, hud_text, (hud_x + 20, hud_y + int(hud_bg_h * 0.70)), font, scale * 0.85, (255, 255, 255), 1, cv2.LINE_AA)


