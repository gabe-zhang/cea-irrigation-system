# CEA Irrigation System

An AI-powered automated irrigation system for **Controlled Environment Agriculture (CEA)**, built on Raspberry Pi 5 with Google Coral Edge TPU acceleration. The system monitors soil moisture, temperature, humidity, and light in real time, drives up to 4 independent pump channels, and provides a desktop GUI with a live camera feed, plant detection, and RGB hue canopy analysis. Hue scores come from visible color; they are not multispectral measurements.

![Hardware Architecture](docs/hardware_architecture.png)

---

## Features

- **4 independent irrigation channels** — per-channel soil moisture sensing and pump relay control
- **AI plant health monitoring** — YOLO inference on Google Coral USB TPU via a pan-tilt camera gimbal
- **Auto & manual watering modes** — moisture-setpoint-based auto-loop and one-click manual control
- **Real-time automatic watering** — checks every 2 seconds; starts after 3 consecutive fresh checks below the start threshold; stops each channel at its moisture target (default 80%) or after 15 seconds. A channel still below target at the AUTO soil-moisture timeout rests for 24 hours, with its moisture checks skipped until it automatically becomes eligible again. Rest deadlines survive app restarts.
- **Real-time telemetry** — soil moisture, soil/air temperature, humidity, and ambient light
- **Historical data plots** — day / week / month views with water volume per plant at 200 mL per 30 seconds (6.67 mL/s); the volume axis spans 0–100 mL, switching to 0–250 mL when any individual event exceeds 100 mL
- **Camera home position** — pan 90°, tilt 35° in the GUI and controller firmware
- **Remote access** — Tailscale VPN for SSH and dashboard access from anywhere
- **Watering records** — telemetry and images saved every second telemetry update during automatic watering; telemetry also records pump starts and stops
---

## Hardware Requirements

| Component                  | Part / SKU                                 | Notes                                                      |
| -------------------------- | ------------------------------------------ | ---------------------------------------------------------- |
| Raspberry Pi 5             |                                            | Main compute controller                                    |
| Arduino (Uno/Mega)         |                                            | Serial sensor & relay bridge via USB                       |
| Soil Moisture Sensor ×4   | Generic analog capacitive                  | Wired to Arduino analog pins A0–A3                        |
| Air Temp & Humidity Sensor | **DHT22**                            | Arduino digital pin 7                                      |
| Soil Temperature Sensor    | **DS18S20 / DS18B20**                | OneWire, Arduino digital pin 8                             |
| Ambient Light Sensor       | **DFRobot SEN0228** (VEML7700, I²C) | [GitHub](https://github.com/DFRobot/DFRobot_VEML7700)       |
| IO Expansion Shield        | **DFRobot DFR0265**                  | [Wiring guide](https://wiki.dfrobot.com/dfr0265/docs/22453) |
| Relay Module ×4           | Any 4-channel 5 V relay                    | Arduino digital pins 2–5                                  |
| Submersible Water Pump ×4 | —                                         | One per irrigation channel                                 |
| Google Coral USB TPU       | Coral USB Accelerator                      | AI inference accelerator (optional)                        |
| Camera Module              | ArduCam / Raspberry Pi Camera              | Mounted on pan-tilt gimbal                                 |
| Pan-Tilt Servos            | 2× standard servo                         | Arduino pins 9 (pan), 10 (tilt)                            |

The water bucket measures 35.4 cm from bottom to top.

---

## Project Structure

```
cea-irrigation/
├── cea_irrigation/           # Production Python package
│   ├── app.py               # Startup, logging, signals, watchdog
│   ├── settings.py          # Defaults, calibration, runtime/model paths
│   ├── telemetry.py         # Parsing, calibration, CSV writing/history
│   ├── camera.py            # Picamera2 wrapper
│   ├── safety_state.py      # Persistent safety coordination
│   ├── logging_config.py
│   ├── gui_watchdog.py
│   ├── ui/                  # MainWindow, plots, calendar, widgets
│   ├── vision/              # Detector, RGB hue analysis, overlays
│   └── models/              # Packaged TFLite model
├── firmware/                # Production firmware, hardware tests, libraries
├── scripts/                 # Production launcher
├── tests/                   # pytest suite and screenshot harness
├── docs/                    # Diagrams for README
├── setup.sh                 # One-shot setup script
└── pyproject.toml
```

---

## Software Requirements

- Raspberry Pi OS **Bookworm** 64-bit (recommended)
- Arduino IDE (for flashing firmware)
- Python **3.13+**
- `uv` (Python package manager — installed automatically by `setup.sh`)
- Google Coral USB TPU driver (`libedgetpu1-std`) — installed by `setup.sh`

## Quick Setup (Raspberry Pi 5)

```bash
git clone https://github.com/gabe-zhang/cea_irrigation.git cea-irrigation
cd cea-irrigation
bash setup.sh
```

> **Reboot required** after setup for the USB3 max current setting to take effect.

---

## Usage

### Run the GUI

```bash
uv run --extra gui python -m cea_irrigation
```

### Operator data

Recordings, new logs, watchdog dumps, and safety state default to
`~/Desktop/Data`, regardless of the launch directory. Set `CEA_DATA_DIR` to override
this root; `CEA_LOG_DIR` overrides the logging directory separately. Imports do not
create operator-data directories. Existing Desktop history stays in place.

Local serial diagnostics are in ignored `dev/serial_diagnostics.py`; development
tools are not required to run the application or tests.

### Event and error logs

The GUI automatically logs watering events, hardware failures, and errors
to `~/Desktop/Data/logs/gui.jsonl`, with readable console
output. Records include Chicago local timestamps (`America/Chicago`, CST/CDT),
session/run IDs, context, and tracebacks. JSON timestamps include the UTC offset;
console timestamps show CST or CDT according to daylight saving time.
Files rotate at 5 MiB with five backups.

Logging defaults to `INFO`. Set `CEA_LOG_LEVEL=DEBUG` for detailed diagnostics
or `CEA_LOG_DIR` to change the directory:

```bash
CEA_LOG_LEVEL=DEBUG uv run --extra gui python -m cea_irrigation
tail -f ~/Desktop/Data/logs/gui.jsonl
```

Repeated errors are rate limited; critical errors always emit. Console logging
continues if file storage fails. Use separate log directories for concurrent
instances of the same application.

The GUI also checks its event loop every five seconds. If it stops responding
for 30 seconds, a native watchdog writes all Python thread stacks to
`~/Desktop/Data/logs/gui-stacks-<timestamp>-<pid>.log`, even if a native call holds Python's
GIL. Each freeze produces one dump; the latest five sessions are retained.
`gui.watchdog_started` in `gui.jsonl` identifies the dump file and process ID.
If the GUI recovers, `gui.event_loop_recovered` records the heartbeat gap.
Stack dumps contain filenames, line numbers, and functions, without local values.

For troubleshooting a freeze, preserve the stack file and `gui.jsonl` before
restarting. You can request an additional dump from another terminal using the
GUI's `process_id` from `gui.watchdog_started`:

```bash
kill -USR1 <GUI_PROCESS_ID>
```

Use this command only after `gui.watchdog_started` confirms diagnostics are
enabled. Automatic capture needs no interaction with the frozen window. A
terminated process cannot produce a watchdog dump; Python stacks may identify a
native call without showing its internal C stack.

---

## Firmware

Flash the production firmware to your Arduino:

1. Open **Arduino IDE**
2. Load `firmware/controller/controller.ino`
3. Install libraries (already copied to `~/Arduino/libraries/` by `setup.sh`):
   - `DHT` (DHT22 air sensor)
   - `OneWire` (DS18S20 soil temp)
   - `DFRobot_VEML7700` (ambient light)
4. Select your board and port, then upload

Hardware test sketches are available in `firmware/hardware_tests/` for validating each sensor individually.

---

## Troubleshooting

**Coral TPU not detected**

```bash
lsusb | grep Google   # should show "Google Inc. Coral USB Accelerator"
ls /dev/bus/usb/      # verify device node exists
```

Make sure `usb_max_current_enable=1` is in `/boot/firmware/config.txt` and you have **rebooted**. Also confirm your user is in the `plugdev` group (`groups $USER`).

**Serial port not found (`/dev/ttyACM0`)**

```bash
ls /dev/ttyACM*
sudo usermod -aG dialout $USER   # then log out and back in
```

**Camera not initializing**

```bash
libcamera-hello --list-cameras   # verify camera is detected
# Ensure picamera2 is installed (system package, not pip):
sudo apt install python3-picamera2
```

**Tailscale re-authentication**

```bash
sudo tailscale up
```

**uv command not found after setup**

```bash
source ~/.local/bin/env
# or add to ~/.bashrc:
export PATH="$HOME/.local/bin:$PATH"
```

---

## Authors

James Y. Kim (USDA-ARS) · Yuan Zhang

---

*Note: `cea_irrigation/ui/main_window.py` carries a USDA-ARS proprietary notice. Licensing terms will be updated in a future release.*
