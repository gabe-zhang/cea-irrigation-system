"""Telemetry parsing, calibration, CSV recording, and historical data."""

from __future__ import annotations

import csv
import logging
from math import isfinite
from datetime import date, datetime, timedelta
from pathlib import Path

from cea_irrigation.settings import DRY_BASELINES, WET_BASELINES, PAN_HOME, TILT_HOME, MAX_WATERING_SEC, PUMP_FLOW_RATE_LPS
from cea_irrigation.safety_state import SAFETY_TAGS

logger = logging.getLogger("cea_irrigation.gui")

WATER_TAGS = ("water_distance_cm", "water_status")

def _safe_float(val: str | None) -> float | None:
    """Convert string to float, treating 'null', 'none', 'nan', or empty as None."""
    if val is None:
        return None
    s = str(val).strip().lower()
    if not s or s in ("null", "none", "nan"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _safe_int(val: str | None) -> int | None:
    """Convert string to int, treating 'null', 'none', 'nan', or empty as None."""
    if val is None:
        return None
    s = str(val).strip().lower()
    if not s or s in ("null", "none", "nan"):
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def parse_telemetry_line(raw_line: str) -> dict | None:
    """Parse tagged CSV telemetry string into a dictionary."""
    line = raw_line.strip()
    if not line or line.lower().startswith(("soil1,", "format:", "status:", "ack:", "err:")):
        return None

    tokens = [t.strip() for t in line.split(",")]
    if "soil" not in [t.lower() for t in tokens]:
        return None

    data = {
        "soil": [None, None, None, None],
        "soil_temp": None,
        "temp": None,
        "humidity": None,
        "light": None,
        "water_distance_cm": None,
        "water_status": None,
        "relays": "0000",
        "pan": PAN_HOME,
        "tilt": TILT_HOME,
    }
    try:
        i, n = 0, len(tokens)
        while i < n:
            tag = tokens[i].lower()
            if tag == "soil":
                soil_vals, j = [], i + 1
                while j < n and len(soil_vals) < 4:
                    if tokens[j].lower() in (
                        "soil_temp", "temp", "air_temp", "humi", "humidity",
                        "light", "relays", "pan", "tilt", *WATER_TAGS,
                        *SAFETY_TAGS,
                    ):
                        break
                    soil_vals.append(_safe_int(tokens[j]))
                    j += 1
                data["soil"] = soil_vals + [None] * (4 - len(soil_vals))
                i = j
            elif tag == "soil_temp" and i + 1 < n:
                data["soil_temp"] = _safe_float(tokens[i + 1])
                i += 2
            elif tag in ("temp", "air_temp") and i + 1 < n:
                data["temp"] = _safe_float(tokens[i + 1])
                i += 2
            elif tag in ("humi", "humidity") and i + 1 < n:
                data["humidity"] = _safe_float(tokens[i + 1])
                i += 2
            elif tag == "light" and i + 1 < n:
                data["light"] = _safe_int(tokens[i + 1])
                i += 2
            elif tag == "water_distance_cm" and i + 1 < n:
                gap = _safe_float(tokens[i + 1])
                if gap is not None and isfinite(gap) and gap >= 0:
                    data[tag] = gap
                i += 2
            elif tag == "water_status" and i + 1 < n:
                data[tag] = tokens[i + 1].lower() or None
                i += 2
            elif tag == "relays" and i + 1 < n:
                data["relays"] = tokens[i + 1].strip()
                i += 2
            elif tag == "pan" and i + 1 < n:
                data["pan"] = _safe_int(tokens[i + 1])
                i += 2
            elif tag == "tilt" and i + 1 < n:
                data["tilt"] = _safe_int(tokens[i + 1])
                i += 2
            elif tag in SAFETY_TAGS and i + 1 < n:
                data[tag] = tokens[i + 1]
                i += 2
            else:
                i += 1
        if data["water_status"] != "ok":
            data["water_distance_cm"] = None
        return data
    except Exception:
        return None


def raw_to_moisture(raw: float | int | None, ch: int) -> float | None:
    """Convert raw soil ADC to 0-100% moisture percentage using two-point dry/wet calibration."""
    if raw is None:
        return None
    dry = DRY_BASELINES[ch] if ch < len(DRY_BASELINES) else (sum(DRY_BASELINES) / len(DRY_BASELINES))
    wet = WET_BASELINES[ch] if ch < len(WET_BASELINES) else (sum(WET_BASELINES) / len(WET_BASELINES))
    if dry == wet:
        return 0.0
    pct = ((dry - float(raw)) / (dry - wet)) * 100.0
    return max(0.0, min(100.0, pct))


def write_telemetry_csv(telemetry_dir: Path, data: dict, moist: list[float | None]) -> None:
    """Append a telemetry record to daily CSV file in telemetry_dir with a single header row."""
    try:
        csv_path = telemetry_dir / f"telemetry_{datetime.now().strftime('%Y%m%d')}.csv"
        if csv_path.exists() and csv_path.stat().st_size:
            with csv_path.open(encoding="utf-8", newline="") as existing:
                columns = next(csv.reader(existing), [])
            if columns[-2:] != list(WATER_TAGS):
                csv_path = csv_path.with_stem(f"{csv_path.stem}_water")
        write_header = not csv_path.exists() or csv_path.stat().st_size == 0
        with csv_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow([
                    "timestamp", "soil1_raw", "soil2_raw", "soil3_raw",
                    "soil4_raw", "soil1_pct", "soil2_pct", "soil3_pct",
                    "soil4_pct", "soil_temp_c", "air_temp_c", "humidity_pct",
                    "light", "relays", "pan_deg", "tilt_deg", *WATER_TAGS,
                ])
            s_raw = [(str(v) if v is not None else "null") for v in (data.get("soil", []) + [None] * 4)[:4]]
            s_pct = [(f"{m:.1f}" if m is not None else "null") for m in (moist + [None] * 4)[:4]]
            st = f"{data['soil_temp']:.1f}" if data.get("soil_temp") is not None else "null"
            at = f"{data['temp']:.1f}" if data.get("temp") is not None else "null"
            ah = f"{data['humidity']:.1f}" if data.get("humidity") is not None else "null"
            lv = str(data["light"]) if data.get("light") is not None else "null"
            row = [datetime.now().strftime("%Y-%m-%d %H:%M:%S")] + s_raw + s_pct + [
                st, at, ah, lv, data.get("relays", "0000"), str(data.get("pan", PAN_HOME)), str(data.get("tilt", TILT_HOME))
            ]
            gap = data.get("water_distance_cm")
            row += [
                f"{gap:.1f}" if gap is not None else "null",
                data.get("water_status") or "null",
            ]
            writer.writerow(row)
    except Exception:
        logger.exception("Cannot write telemetry CSV", extra={"event": "telemetry.write_failed", "context": {"directory": telemetry_dir}, "rate_limit": True})


def telemetry_range_bounds(
    mode: str, now: datetime, start_date: date | None = None,
    end_date: date | None = None,
) -> tuple[datetime, datetime]:
    """Resolve the same bounds for filtering, plot limits, and date labels."""
    mode = mode.strip().lower()
    if mode == "day":
        return (datetime.combine(now.date(), datetime.min.time()),
                datetime.combine(now.date(), datetime.max.time()))
    if mode in ("week", "month"):
        return now - timedelta(days=7 if mode == "week" else 30), now
    if mode == "period":
        start_date, end_date = start_date or now.date(), end_date or now.date()
        if start_date > end_date:
            raise ValueError("Period start date must not be after end date")
        return (datetime.combine(start_date, datetime.min.time()),
                datetime.combine(end_date, datetime.max.time()))
    raise ValueError(f"Unknown telemetry range: {mode}")


def read_historical_telemetry(
    telemetry_dir: Path,
    range_mode: str,
    now: datetime | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> dict:
    """Read telemetry CSV records for a live-relative or inclusive calendar range.

    Returns:
        dict with keys: 'timestamps', 'moisture', 'soil_temp', 'air_temp',
        'humidity', 'light', 'pump_volumes', 'pump_events'
    """
    if now is None:
        now = datetime.now()

    mode = range_mode.strip().lower()
    cutoff, end_cutoff = telemetry_range_bounds(mode, now, start_date, end_date)

    timestamps: list[datetime] = []
    moistures: list[list[float | None]] = [[], [], [], []]
    soil_temps: list[float | None] = []
    air_temps: list[float | None] = []
    humidities: list[float | None] = []
    light_levels: list[float | None] = []
    pump_volumes: list[list[float]] = [[], [], [], []]
    pump_events: list[dict] = []

    result = {
        "timestamps": timestamps,
        "moisture": moistures,
        "soil_temp": soil_temps,
        "air_temp": air_temps,
        "humidity": humidities,
        "light": light_levels,
        "pump_volumes": pump_volumes,
        "pump_events": pump_events,
    }

    if not telemetry_dir.exists():
        return result

    csv_files = sorted(telemetry_dir.glob("telemetry_*.csv"))
    rows: list[tuple[datetime, list[float | None], float | None, float | None, float | None, float | None, str]] = []

    for fpath in csv_files:
        try:
            with fpath.open("r", encoding="utf-8", errors="replace") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if not header:
                    continue
                for row in reader:
                    if not row or len(row) < 12:
                        continue
                    ts_str = row[0].strip()
                    dt = None
                    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
                        try:
                            dt = datetime.strptime(ts_str, fmt)
                            break
                        except ValueError:
                            pass
                    if dt is None or dt < cutoff:
                        continue
                    if end_cutoff is not None and dt > end_cutoff:
                        continue

                    m1 = _safe_float(row[5])
                    m2 = _safe_float(row[6])
                    m3 = _safe_float(row[7])
                    m4 = _safe_float(row[8])
                    st = _safe_float(row[9])
                    at = _safe_float(row[10])
                    rh = _safe_float(row[11])
                    light = _safe_float(row[12]) if len(row) > 12 else None
                    relays_str = row[13].strip() if len(row) > 13 else "0000"
                    rows.append((dt, [m1, m2, m3, m4], st, at, rh, light, relays_str))
        except Exception:
            logger.exception("Cannot read telemetry history", extra={"event": "telemetry.history_read_failed", "context": {"path": fpath}})

    rows.sort(key=lambda x: x[0])
    active_runs: dict[int, dict] = {}

    for idx, (dt, m_list, st, at, rh, light, r_str) in enumerate(rows):
        timestamps.append(dt)
        for i in range(4):
            moistures[i].append(m_list[i])
        soil_temps.append(st)
        air_temps.append(at)
        humidities.append(rh)
        light_levels.append(light)

        if idx > 0:
            dt_step = (dt - rows[idx - 1][0]).total_seconds()
            if dt_step < 0 or dt_step > 300.0:
                dt_step = 0.0
        else:
            dt_step = 0.0

        for i in range(4):
            is_on = (i < len(r_str) and r_str[i] == "1")
            step_vol = (dt_step * PUMP_FLOW_RATE_LPS) if is_on else 0.0
            pump_volumes[i].append(round(step_vol, 3))

            if is_on:
                if i not in active_runs:
                    active_runs[i] = {"start": dt, "last": dt}
                else:
                    active_runs[i]["last"] = dt
            else:
                if i in active_runs:
                    run = active_runs.pop(i)
                    dur = max(1.0, min((dt - run["start"]).total_seconds(), float(MAX_WATERING_SEC)))
                    vol = dur * PUMP_FLOW_RATE_LPS
                    pump_events.append({
                        "timestamp": run["start"],
                        "pump": i,
                        "volume": vol,
                        "duration": dur,
                    })

    for i, run in list(active_runs.items()):
        dur = max(1.0, min((run["last"] - run["start"]).total_seconds(), float(MAX_WATERING_SEC)))
        if dur <= 1.0 and rows:
            dur = 10.0
        vol = dur * PUMP_FLOW_RATE_LPS
        pump_events.append({
            "timestamp": run["start"],
            "pump": i,
            "volume": vol,
            "duration": dur,
        })

    return result
