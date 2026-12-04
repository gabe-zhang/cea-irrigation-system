"""Operating defaults, calibration, and runtime paths; no resources on import."""

import os
from pathlib import Path

# Constants & Soil Calibration
BAUDRATE = 9600
AUTO_START_MOISTURE_PCT = 20.0  # Start irrigation below this moisture %
AUTO_STOP_MOISTURE_PCT = 60.0   # Stop irrigation at or above this moisture %
SOIL_WATER_SETPOINT = AUTO_START_MOISTURE_PCT
AUTO_TARGET_PCT = AUTO_STOP_MOISTURE_PCT
MAX_WATERING_SEC = 60  # hard safety timeout
AUTO_MAX_WATERING_SEC = 15
PUMP_LOCKOUT_SEC = 24 * 60 * 60
AUTO_CHECK_INTERVAL_MS = 2000
AUTO_START_READINGS = 3
WATERING_RECORD_EVERY = 2  # Save every second fresh telemetry update during watering.
PUMP_FLOW_RATE_MLPS = 200.0 / 30.0  # Measured flow per plant, mL/second
PUMP_FLOW_RATE_LPS = PUMP_FLOW_RATE_MLPS / 1000.0
PUMP_FLOW_RATE_LPH = PUMP_FLOW_RATE_LPS * 3600.0
DRY_BASELINES = [432.14, 408.12, 436.08, 429.70]
WET_BASELINES = [136.16, 91.98, 113.18, 117.40]

# Measure from the sensor face to the bucket bottom and maximum water line.
WATER_EMPTY_GAP_CM = 36.4
WATER_FULL_GAP_CM = 3.4

# Hardware Safety Bounds and Home
PAN_MIN, PAN_MAX = 0, 130
TILT_MIN, TILT_MAX = 0, 60
PAN_HOME, TILT_HOME = 90, 35
GIMBAL_STEP = 5  # degrees per nudge click

# Runtime paths are resolved here; directories are created only during startup.
DATA_DIR = Path(os.environ.get("CEA_DATA_DIR", Path.home() / "Desktop" / "Data")).expanduser().resolve()
TELEMETRY_DIR = DATA_DIR / "telemetry"
IMAGES_DIR = DATA_DIR / "images"
AUTO_WATERING_DIR = IMAGES_DIR / "auto_watering"
DEFAULT_LOG_DIR = DATA_DIR / "logs"
DEFAULT_STATE_PATH = DATA_DIR / "safety_state.json"
MODEL_DIR = Path(__file__).resolve().parent / "models"
PLANT_MODEL_PATH = MODEL_DIR / "yolo26n_exp2.tflite"


def parse_interval_to_ms(val: str, default_ms: int = 10_000) -> int:
    """Parse interval string into milliseconds.
    
    Supports '10s', '1min', '1hr', 'sec', 'min', 'hr', 'day', etc.
    """
    if not val:
        return default_ms
    s = str(val).strip().lower()
    mapping = {
        "1sec": 1_000,
        "sec": 1_000,
        "1s": 1_000,
        "10s": 10_000,
        "1min": 60_000,
        "min": 60_000,
        "1m": 60_000,
        "1hr": 3_600_000,
        "hr": 3_600_000,
        "1h": 3_600_000,
        "1day": 86_400_000,
        "day": 86_400_000,
        "24hr": 86_400_000,
    }
    return mapping.get(s, default_ms)


def create_runtime_directories() -> None:
    """Create recording directories only when the application starts."""
    for directory in (DATA_DIR, TELEMETRY_DIR, IMAGES_DIR, AUTO_WATERING_DIR):
        directory.mkdir(parents=True, exist_ok=True)
