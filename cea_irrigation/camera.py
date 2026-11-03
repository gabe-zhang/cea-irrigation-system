"""Picamera2 camera wrapper for Raspberry Pi."""

from __future__ import annotations
import logging
import numpy as np

logger = logging.getLogger("cea_irrigation.camera")

try:
    from picamera2 import Picamera2
except ImportError:
    Picamera2 = None


class Camera:
    """Lightweight, context-managed camera interface wrapping Picamera2."""

    def __init__(self, width: int = 1536, height: int = 864) -> None:
        self.picam2: Picamera2 | None = None
        if Picamera2 is None:
            logger.warning("Picamera2 is unavailable; camera inactive", extra={"event": "camera.unavailable"})
            return

        try:
            self.picam2 = Picamera2()
            self.picam2.preview_configuration.main.size = (int(width), int(height))
            self.picam2.preview_configuration.main.format = "RGB888"
            self.picam2.preview_configuration.align()
            self.picam2.configure("preview")
            self.picam2.start()
            logger.info("Camera started", extra={"event": "camera.started", "context": {"width": width, "height": height}})
        except Exception:
            logger.exception("Camera initialization failed", extra={"event": "camera.init_failed"})
            self.picam2 = None

    @property
    def is_available(self) -> bool:
        return self.picam2 is not None

    def capture_array(self) -> np.ndarray | None:
        """Capture and return the current frame as a numpy array."""
        try:
            return self.picam2.capture_array() if self.picam2 else None
        except Exception:
            logger.exception("Camera capture failed", extra={"event": "camera.capture_failed", "rate_limit": True})
            return None

    def stop(self) -> None:
        """Release camera hardware."""
        if self.picam2:
            try:
                self.picam2.stop()
                logger.info("Camera stopped", extra={"event": "camera.stopped"})
            except Exception:
                logger.exception("Camera stop failed", extra={"event": "camera.stop_failed"})
            finally:
                self.picam2 = None

    def __enter__(self) -> Camera:
        return self

    def __exit__(self, *args) -> None:
        self.stop()


