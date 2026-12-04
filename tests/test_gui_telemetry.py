"""Unit tests for GUI telemetry parsing, calibration, serial commands, and core logic."""

import csv
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from cea_irrigation.settings import (
    BAUDRATE, DRY_BASELINES, WET_BASELINES, GIMBAL_STEP, PAN_HOME, PAN_MAX,
    PAN_MIN, SOIL_WATER_SETPOINT, TILT_HOME, TILT_MAX, TILT_MIN,
)
from cea_irrigation.telemetry import _safe_float, _safe_int, parse_telemetry_line, raw_to_moisture, write_telemetry_csv, read_historical_telemetry
from cea_irrigation.ui.main_window import find_arduino_port


# --- Helper Conversion Tests ---

def test_safe_float():
    assert _safe_float("23.5") == 23.5
    assert _safe_float("-4.2") == -4.2
    assert _safe_float("0") == 0.0
    assert _safe_float("null") is None
    assert _safe_float("none") is None
    assert _safe_float("nan") is None
    assert _safe_float("") is None
    assert _safe_float("abc") is None


def test_safe_int():
    assert _safe_int("450") == 450
    assert _safe_int("0") == 0
    assert _safe_int("350.5") == 350
    assert _safe_int("null") is None
    assert _safe_int("none") is None
    assert _safe_int("nan") is None
    assert _safe_int("") is None
    assert _safe_int("corrupt") is None


# --- Telemetry Parsing Tests ---

def test_parse_tagged_full():
    raw = "soil,450,430,460,440,soil_temp,21.5,temp,24.2,humi,55.0,light,350,relays,0000,pan,65,tilt,60"
    data = parse_telemetry_line(raw)
    assert data is not None
    assert data["soil"] == [450, 430, 460, 440]
    assert data["soil_temp"] == 21.5
    assert data["temp"] == 24.2
    assert data["humidity"] == 55.0
    assert data["light"] == 350
    assert data["relays"] == "0000"
    assert data["pan"] == 65
    assert data["tilt"] == 60


def test_parse_tagged_partial_null():
    raw = "soil,380,null,null,null,soil_temp,null,temp,null,humi,null,light,null,relays,1000,pan,90,tilt,45"
    data = parse_telemetry_line(raw)
    assert data is not None
    assert data["soil"] == [380, None, None, None]
    assert data["soil_temp"] is None
    assert data["temp"] is None
    assert data["humidity"] is None
    assert data["light"] is None
    assert data["relays"] == "1000"
    assert data["pan"] == 90
    assert data["tilt"] == 45


def test_parse_tagged_all_null():
    raw = "soil,null,null,null,null,soil_temp,null,temp,null,humi,null,light,null,relays,0000,pan,65,tilt,60"
    data = parse_telemetry_line(raw)
    assert data is not None
    assert data["soil"] == [None, None, None, None]
    assert data["soil_temp"] is None
    assert data["relays"] == "0000"


def test_parse_tagged_short_soil():
    # Only 2 soil values provided before next tag
    raw = "soil,410,420,soil_temp,22.0,relays,0011"
    data = parse_telemetry_line(raw)
    assert data is not None
    assert data["soil"] == [410, 420, None, None]
    assert data["soil_temp"] == 22.0
    assert data["relays"] == "0011"


@pytest.mark.parametrize(
    "fields,expected_gap,expected_status",
    [
        ("water_distance_cm,18.3,water_status,ok,", 18.3, "ok"),
        ("water_distance_cm,null,water_status,no_echo,", None, "no_echo"),
        ("water_status,crc_error,water_distance_cm,18.3,", None, "crc_error"),
        ("water_status,ok,water_distance_cm,inf,", None, "ok"),
        ("", None, None),
    ],
)
def test_parse_water_telemetry(fields, expected_gap, expected_status):
    data = parse_telemetry_line(f"soil,410,420,{fields}relays,0011")
    assert data["soil"] == [410, 420, None, None]
    assert data["relays"] == "0011"
    assert data["water_distance_cm"] == expected_gap
    assert data["water_status"] == expected_status


def test_parse_ignore_system_and_invalid():
    assert parse_telemetry_line("") is None
    assert parse_telemetry_line("   ") is None
    assert parse_telemetry_line("soil1,soil2,soil3,soil4,soil_temp,temp,humidity,light,relays,pan,tilt") is None
    assert parse_telemetry_line("ACK: Pan rotated to 65 deg") is None
    assert parse_telemetry_line("ERR: Unknown command 'x'") is None
    assert parse_telemetry_line("STATUS: Controller booted") is None
    assert parse_telemetry_line("random junk text without soil") is None


# --- Soil Moisture Calibration Tests ---

def test_raw_to_moisture_channels():
    # Dry baseline reading should be ~0.0%
    for ch, base in enumerate(DRY_BASELINES):
        val = raw_to_moisture(base, ch)
        assert pytest.approx(val, 0.1) == 0.0

    # Wet baseline reading should be ~100.0%
    for ch, base in enumerate(WET_BASELINES):
        val = raw_to_moisture(base, ch)
        assert pytest.approx(val, 0.1) == 100.0

    # Halfway (midpoint between dry and wet) should be ~50.0%
    mid_ch0 = (DRY_BASELINES[0] + WET_BASELINES[0]) / 2.0
    assert pytest.approx(raw_to_moisture(mid_ch0, 0), 0.1) == 50.0

    # Out of bounds clamping
    assert raw_to_moisture(0.0, 0) == 100.0  # wetter than wet baseline clamped to 100%
    assert raw_to_moisture(550.0, 0) == 0.0  # drier than dry baseline clamped to 0%

    # Disconnected sensor (None) returns None
    assert raw_to_moisture(None, 0) is None
    assert raw_to_moisture(None, 3) is None

    # Channel beyond baseline lists uses average baselines
    avg_dry = sum(DRY_BASELINES) / len(DRY_BASELINES)
    avg_wet = sum(WET_BASELINES) / len(WET_BASELINES)
    assert pytest.approx(raw_to_moisture(avg_dry, 5), 0.1) == 0.0
    assert pytest.approx(raw_to_moisture(avg_wet, 5), 0.1) == 100.0


# --- Serial Port Detection Tests ---

def test_find_arduino_port_vid():
    mock_port = MagicMock()
    mock_port.vid = 0x2341
    mock_port.device = "/dev/ttyACM0"
    mock_port.description = "Arduino Uno"

    with patch("serial.tools.list_ports.comports", return_value=[mock_port]):
        assert find_arduino_port() == "/dev/ttyACM0"


def test_find_arduino_port_keyword():
    mock_port = MagicMock()
    mock_port.vid = None
    mock_port.device = "/dev/ttyUSB0"
    mock_port.description = "USB-Serial CH340"

    with patch("serial.tools.list_ports.comports", return_value=[mock_port]):
        assert find_arduino_port() == "/dev/ttyUSB0"


def test_find_arduino_port_none():
    with patch("serial.tools.list_ports.comports", return_value=[]):
        assert find_arduino_port() is None


# --- CSV Logging Tests ---

def test_log_telemetry_csv(tmp_path):
    (tmp_path / "telemetry").mkdir(parents=True, exist_ok=True)

    data = {
        "soil": [450, 430, None, None],
        "soil_temp": 21.5,
        "temp": 24.2,
        "humidity": 55.0,
        "light": 100,
        "relays": "1000",
        "pan": 65,
        "tilt": 60,
    }
    moist = [15.2, 22.4, None, None]

    # First log creates file and header
    write_telemetry_csv(tmp_path / "telemetry", data, moist)

    today_str = datetime.now().strftime("%Y%m%d")
    csv_file = tmp_path / "telemetry" / f"telemetry_{today_str}.csv"
    assert csv_file.exists()

    lines = csv_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2
    assert lines[0].startswith("timestamp,soil1_raw")
    assert "450,430,null,null,15.2,22.4,null,null,21.5,24.2,55.0,100,1000,65,60" in lines[1]

    # Second log appends row without re-writing header
    write_telemetry_csv(tmp_path / "telemetry", data, moist)
    lines_after = csv_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines_after) == 3


def test_csv_write_failure_is_logged_without_raising(tmp_path, caplog):
    missing_directory = tmp_path / "missing"
    assert write_telemetry_csv(missing_directory, {}, []) is None
    event = next(record for record in caplog.records if getattr(record, "event", None) == "telemetry.write_failed")
    assert event.context == {"directory": missing_directory}
    assert event.exc_info is not None


def test_water_telemetry_preserves_legacy_daily_csv(tmp_path):
    day = datetime.now().strftime("%Y%m%d")
    old_file = tmp_path / f"telemetry_{day}.csv"
    old_contents = "timestamp,soil1_raw\n2026-01-01T12:00:00,410\n"
    old_file.write_text(old_contents, encoding="utf-8")

    data = {"water_distance_cm": 18.3, "water_status": "ok"}
    write_telemetry_csv(tmp_path, data, [])
    write_telemetry_csv(tmp_path, {"water_status": "no_echo"}, [])

    assert old_file.read_text(encoding="utf-8") == old_contents
    new_file = tmp_path / f"telemetry_{day}_water.csv"
    with new_file.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["water_distance_cm"] for row in rows] == ["18.3", "null"]
    assert [row["water_status"] for row in rows] == ["ok", "no_echo"]


@pytest.mark.parametrize("data,moist,expected", [
    ({}, [], [None, None, None, None]),
    ({"soil": [450, 430], "soil_temp": 21.57, "temp": 24.14, "humidity": 55.66,
      "light": 123}, [14.26, None], [14.3, None, None, None]),
])
def test_recorded_csv_can_be_read_as_history(tmp_path, monkeypatch, data, moist, expected):
    from cea_irrigation import telemetry

    now = datetime(2026, 11, 3, 12, 30)

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls):
            return now

    monkeypatch.setattr(telemetry, "datetime", FrozenDatetime)
    write_telemetry_csv(tmp_path, data, moist)
    history = read_historical_telemetry(tmp_path, "day", now=now)
    assert history["timestamps"] == [now]
    assert history["moisture"] == [[value] for value in expected]
    assert history["soil_temp"] == ([21.6] if data else [None])
    assert history["air_temp"] == ([24.1] if data else [None])
    assert history["humidity"] == ([55.7] if data else [None])
    assert history["light"] == ([123] if data else [None])
    assert history["pump_events"] == []
    assert history["pump_volumes"] == [[0.0], [0.0], [0.0], [0.0]]


# --- Gimbal and Safety Bounds Tests ---

def test_constants_and_bounds():
    assert PAN_MIN == 0 and PAN_MAX == 130
    assert TILT_MIN == 0 and TILT_MAX == 60
    assert PAN_HOME == 90 and TILT_HOME == 35
    assert GIMBAL_STEP == 5
    assert BAUDRATE == 9600
    assert SOIL_WATER_SETPOINT == 40.0


def test_gimbal_nudging(gui_app_factory):
    app = gui_app_factory()
    app.ser = MagicMock()
    app.ser.is_open = True

    # Pan limits
    app._last_servo_cmd = 0.0
    app.current_pan = 129
    app.nudge_pan(5)  # should cap at PAN_MAX (130)
    assert app.current_pan == 130
    app.ser.write.assert_called_with(b"p 130\n")

    app._last_servo_cmd = 0.0
    app.current_pan = 1
    app.nudge_pan(-5)  # should cap at PAN_MIN (0)
    assert app.current_pan == 0
    app.ser.write.assert_called_with(b"p 0\n")

    # Tilt limits
    app._last_servo_cmd = 0.0
    app.current_tilt = 58
    app.nudge_tilt(10)  # should cap at TILT_MAX (60)
    assert app.current_tilt == 60
    app.ser.write.assert_called_with(b"t 60\n")

    # Home
    app._last_servo_cmd = 0.0
    app.home_gimbal()
    assert app.current_pan == PAN_HOME
    assert app.current_tilt == TILT_HOME
    app.ser.write.assert_called_with(b"h\n")
