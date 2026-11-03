"""LiteRT initialization, inference, and plant detection filtering."""

from __future__ import annotations
from pathlib import Path
import logging
import time
import cv2
import numpy as np
from cea_irrigation.settings import PLANT_MODEL_PATH
from cea_irrigation.vision.analysis import PlantAnalysisResult, analyze_plant_crop, hue_vegetation_index

logger = logging.getLogger("cea_irrigation.plant_ai")
try:
    import ai_edge_litert.interpreter as tflite
except ImportError:
    tflite = None

CONF_THRESHOLD = 0.10
IOM_THRESHOLD = 0.50

def _intersection_over_minimum(
    box_a: tuple[int, int, int, int] | list[int],
    box_b: tuple[int, int, int, int] | list[int],
) -> float:
    """Return intersection area divided by the smaller box area for (x, y, w, h) boxes."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    smaller_area = min(max(0, aw) * max(0, ah), max(0, bw) * max(0, bh))
    if smaller_area == 0:
        return 0.0
    overlap_w = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    overlap_h = max(0, min(ay + ah, by + bh) - max(ay, by))
    return overlap_w * overlap_h / smaller_area


class PlantDetector:
    """2-Stage Plant AI detector combining Edge TPU plant localization with canopy stress profiling."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        confidence_threshold: float = CONF_THRESHOLD,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.is_available = False
        self.interpreter = None
        self.input_details = None
        self.output_details = None
        self.last_latency_ms = 0.0

        yolo_model = PLANT_MODEL_PATH
        self.model_path = Path(model_path) if model_path else yolo_model
        self._init_edgetpu()

    def _init_edgetpu(self) -> bool:
        """Attempt to initialize LiteRT with libedgetpu.so.1 delegate."""
        if tflite is None or not self.model_path.is_file():
            self.is_available = False
            logger.warning("Plant AI inactive", extra={"event": "plant_ai.unavailable", "context": {
                "reason": "runtime_missing" if tflite is None else "model_missing", "model_path": self.model_path,
            }})
            return False

        try:
            delegate = tflite.load_delegate("libedgetpu.so.1")
            self.interpreter = tflite.Interpreter(
                model_path=str(self.model_path),
                experimental_delegates=[delegate],
            )
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            self.is_available = True
            logger.info("Coral Edge TPU initialized", extra={"event": "plant_ai.started", "context": {"model_path": self.model_path}})
            return True
        except Exception:
            self.is_available = False
            self.interpreter = None
            logger.warning("Coral Edge TPU unavailable; plant AI inactive", exc_info=True,
                           extra={"event": "plant_ai.init_failed", "context": {"model_path": self.model_path}})
            return False

    def detect_and_analyze(self, frame: np.ndarray, min_score: float | None = None) -> tuple[list[PlantAnalysisResult], float]:
        """Execute Stage 1 Edge TPU localization (YOLO) and Stage 2 canopy stress profiling.
        
        Returns:
            tuple of (results_list, latency_ms)
        """
        if frame is None or frame.size == 0:
            return [], 0.0

        threshold = min_score if min_score is not None else self.confidence_threshold
        h, w = frame.shape[:2]
        results: list[PlantAnalysisResult] = []
        latency_ms = 0.0

        if self.is_available and self.interpreter is not None:
            try:
                start_time = time.perf_counter()

                in_det = self.input_details[0]
                target_h, target_w = in_det["shape"][1], in_det["shape"][2]

                # Convert BGR -> RGB and resize
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (target_w, target_h))

                # Handle INT8 / UINT8 / FLOAT32 input quantization
                if in_det["dtype"] == np.int8:
                    scale, zp = in_det["quantization"]
                    input_tensor = ((resized / 255.0) / scale + zp).astype(np.int8)
                elif in_det["dtype"] == np.uint8:
                    scale, zp = in_det["quantization"]
                    input_tensor = ((resized / 255.0) / scale + zp).astype(np.uint8) if scale > 0 else resized.astype(np.uint8)
                else:
                    input_tensor = (resized / 255.0).astype(np.float32)

                self.interpreter.set_tensor(in_det["index"], np.expand_dims(input_tensor, axis=0))
                self.interpreter.invoke()
                latency_ms = (time.perf_counter() - start_time) * 1000.0
                self.last_latency_ms = latency_ms

                candidate_boxes: list[tuple[int, int, int, int]] = []
                candidate_scores: list[float] = []

                # YOLO architecture (single output tensor [1, 5, 8400] or [1, num_anchors, channels])
                if len(self.output_details) >= 1:
                    out_det = self.output_details[0]
                    raw_out = self.interpreter.get_tensor(out_det["index"])[0]
                    out_scale, out_zp = out_det["quantization"]
                    out_float = (raw_out.astype(np.float32) - out_zp) * out_scale if out_scale > 0 else raw_out.astype(np.float32)

                    if out_float.shape[0] < out_float.shape[1]:
                        out_float = out_float.T  # Transpose [5, 8400] -> [8400, 5]

                    cx, cy = out_float[:, 0], out_float[:, 1]
                    bw_norm, bh_norm = out_float[:, 2], out_float[:, 3]
                    scores = out_float[:, 4] if out_float.shape[1] == 5 else np.max(out_float[:, 4:], axis=1)
                    class_ids = np.argmax(out_float[:, 4:], axis=1) if out_float.shape[1] > 5 else None

                    mask = scores >= threshold
                    cx, cy, bw_norm, bh_norm, scores = cx[mask], cy[mask], bw_norm[mask], bh_norm[mask], scores[mask]
                    if class_ids is not None:
                        class_ids = class_ids[mask]

                    boxes_for_nms = [
                        [int((c_x - b_w / 2.0) * w), int((c_y - b_h / 2.0) * h), int(b_w * w), int(b_h * h)]
                        for c_x, c_y, b_w, b_h in zip(cx, cy, bw_norm, bh_norm)
                    ]

                    indices = cv2.dnn.NMSBoxes(boxes_for_nms, scores.tolist(), threshold, 0.45)
                    if len(indices) > 0:
                        # Normal IoU NMS misses small boxes nested inside larger boxes:
                        # their IoU can be low even when they depict the same plant.
                        # Apply IoM only to NMS survivors, keeping the best score first.
                        kept_indices: list[int] = []
                        for idx in sorted(indices.flatten(), key=lambda i: float(scores[i]), reverse=True):
                            if any(
                                (class_ids is None or class_ids[idx] == class_ids[kept])
                                and _intersection_over_minimum(boxes_for_nms[idx], boxes_for_nms[kept]) > IOM_THRESHOLD
                                for kept in kept_indices
                            ):
                                continue
                            kept_indices.append(idx)

                        for idx in kept_indices:
                            candidate_boxes.append(tuple(boxes_for_nms[idx]))
                            candidate_scores.append(float(scores[idx]))

                # Stage 2: Canopy stress profiling on all candidate plant regions
                for (bx, by, bw, bh), score in zip(candidate_boxes, candidate_scores):
                    bx_c = max(0, min(w - 1, bx))
                    by_c = max(0, min(h - 1, by))
                    bw_c = max(5, min(w - bx_c, bw))
                    bh_c = max(5, min(h - by_c, bh))

                    crop = frame[by_c : by_c + bh_c, bx_c : bx_c + bw_c]
                    status, healthy_pct, yellowing_pct, mean_hue, color_bgr, canopy_coverage = analyze_plant_crop(crop)

                    if status == "NO VEGETATION":
                        continue

                    results.append(
                        PlantAnalysisResult(
                            bbox=(bx_c, by_c, bw_c, bh_c),
                            label="Plant",
                            confidence=score,
                            status=status,
                            healthy_pct=healthy_pct,
                            yellowing_pct=yellowing_pct,
                            mean_hue=mean_hue,
                            color_bgr=color_bgr,
                            canopy_coverage=canopy_coverage,
                            hue_index=hue_vegetation_index(mean_hue),
                        )
                    )
            except Exception:
                logger.exception("Edge TPU inference failed", extra={"event": "plant_ai.inference_failed", "rate_limit": True})

        # When TPU is disconnected or no plants detected, returns empty results
        return results, latency_ms

