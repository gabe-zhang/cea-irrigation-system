"""Behavior captured before separating startup, inference, and rendering."""

from pathlib import Path
import runpy
import signal
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from cea_irrigation.vision import detector as plant_ai
from cea_irrigation.vision import overlays


@pytest.mark.parametrize("dtype,scale,zero", [
    (np.float32, 0.0, 0), (np.uint8, 0.0, 0),
    (np.uint8, 1 / 255, 0), (np.int8, 1 / 255, -128),
])
def test_inference_input_conversion_and_failure(litert_backend, monkeypatch, dtype, scale, zero):
    monkeypatch.setattr(plant_ai, "tflite", litert_backend)
    detector = plant_ai.PlantDetector()
    detector.input_details[0].update(dtype=dtype, quantization=(scale, zero))
    frame = np.full((40, 50, 3), (10, 100, 200), dtype=np.uint8)
    original = frame.copy()
    results, latency = detector.detect_and_analyze(frame)
    assert results == [] and latency >= 0
    tensor = detector.interpreter.set_tensor.call_args.args[1]
    expected = np.array([200, 100, 10])
    if dtype == np.float32:
        expected = expected / 255
    elif scale:
        expected = (expected / 255) / scale + zero
    assert tensor.dtype == dtype
    assert tensor.shape == (1, 200, 200, 3)
    np.testing.assert_allclose(tensor[0, 0, 0], expected.astype(dtype))
    np.testing.assert_array_equal(frame, original)
    detector.interpreter.invoke.side_effect = RuntimeError("unplugged")
    assert detector.detect_and_analyze(frame) == ([], 0.0)


def test_heatmap_preserves_hue_mapping_and_input():
    detector = plant_ai.PlantDetector()
    hsv = np.zeros((50, 100, 3), dtype=np.uint8)
    hsv[:, :50] = (30, 150, 150)
    hsv[:, 50:] = (50, 150, 150)
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    original = frame.copy()
    out = overlays.draw_full_frame_heatmap(frame, show_hud=False, tpu_available=detector.is_available)
    # Small frames omit the legend and HUD, leaving exact foliage colors.
    np.testing.assert_array_equal(out[0, 0], overlays.RDYLGN_LUT[96])
    np.testing.assert_array_equal(out[0, 70], overlays.RDYLGN_LUT[218])
    np.testing.assert_array_equal(frame, original)


def test_startup_owns_watchdog_and_signals(tmp_path):
    events = []
    window = MagicMock()
    window.mainloop.side_effect = lambda: events.append("loop")
    watchdog = MagicMock()
    watchdog.start.side_effect = lambda: events.append("watchdog start")
    watchdog.stop.side_effect = lambda: events.append("watchdog stop")
    from cea_irrigation import app
    with patch.object(app, "create_runtime_directories"), \
         patch.object(app, "MainWindow", return_value=window), \
         patch.object(app, "configure_logging", return_value=tmp_path / "gui.jsonl"), \
         patch.object(app, "install_exception_hooks"), \
         patch.object(app, "GuiWatchdog", return_value=watchdog), \
         patch("signal.signal") as signals:
        app.main()
    assert events == ["watchdog start", "loop", "watchdog stop"]
    assert [call.args[0] for call in signals.call_args_list] == [signal.SIGINT, signal.SIGTERM]
    signals.call_args_list[0].args[1](signal.SIGINT, None)
    window.on_closing.assert_called_once()
