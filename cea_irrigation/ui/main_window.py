'''
/*****************************************************************************************************
*                                   NOTICE
*
* THIS COMPUTER SOFTWARE CONTAINS PROPRIETARY INFORMATION OF USDA-ARS-SPRU.
* NEITHER RECEIPT NOR POSSESSION THEREOF COVERS ANY RIGHT TO
* REPRODUCE OR USE, OR DISCLOSE IN WHOLE OR IN PART, ANY SUCH INFORMATION
* WITHOUT WRITTEN AUTHORIZATION FROM USDA-ARS/ALARC.  
* 
* ****************************************************************************************************
* Program: PSC_VG_GUI (GUI-based Pi Serial Communication for Vertual Garden)
* ****************************************************************************************************
* Purpose: Serial communication to Arduino from PC or RPi
* Author: James Kim (james.y.kim@usda.gov), Yuan Zhang
* Version:  V2.0
* Date:  2025-08-08  
* Revision: 2026-08-26
* ****************************************************************************************************/
'''

from __future__ import annotations

from pathlib import Path
import sys

# Resolve the real source when launched through the PSC Desktop symlink.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from cea_irrigation.app import main
    if __name__ == "__main__":
        main()
        raise SystemExit(0)

import logging
from datetime import date, datetime
import threading
import time
import tkinter as tk
from tkinter import filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk
import serial
import serial.tools.list_ports

from cea_irrigation.camera import Camera
from cea_irrigation.vision.detector import PlantDetector
from cea_irrigation.vision import overlays
from cea_irrigation.safety_state import SafetyState, SAFETY_TAGS
from cea_irrigation.settings import (
    DATA_DIR, TELEMETRY_DIR, IMAGES_DIR, AUTO_WATERING_DIR,
    BAUDRATE, SOIL_WATER_SETPOINT, AUTO_TARGET_PCT, MAX_WATERING_SEC,
    AUTO_CHECK_INTERVAL_MS, AUTO_START_READINGS, WATERING_RECORD_EVERY,
    PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX, PAN_HOME, TILT_HOME, GIMBAL_STEP,
    parse_interval_to_ms,
)
from cea_irrigation.telemetry import parse_telemetry_line, raw_to_moisture, write_telemetry_csv
from cea_irrigation.ui.widgets import style_dropdown, Calendar, DateRangePicker, range_date_label
from cea_irrigation.ui.plots import TelemetryPlotWindow, AIR_TEMP_COLOR, DARK_YELLOW, HUMIDITY_COLOR, LIGHT_COLOR, OUTPUT_FONT

logger = logging.getLogger("cea_irrigation.gui")


def find_arduino_port() -> str | None:
    """Auto-detect connected Arduino or serial adapter port."""
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        if getattr(p, "vid", None) in (0x2341, 0x3343, 0x1A86, 0x10C4):
            return p.device
    for p in ports:
        dev = f"{p.description or ''} {p.device or ''}".lower()
        if any(k in dev for k in ("arduino", "serial", "ch340", "cp210", "ftdi", "ttyacm", "ttyusb")):
            return p.device
    return ports[0].device if ports else None


class MainWindow(tk.Tk):
    """Main Application coordinating Camera, Serial Telemetry, and User Interface."""

    def __init__(self) -> None:
        super().__init__()
        self.title("CEA Irrigation Controller GUI")

        self.scr_w = self.winfo_screenwidth()
        self.scr_h = self.winfo_screenheight() - 75
        self.geometry(f"{self.scr_w}x{self.scr_h}+0+0")
        self.margin_w = max(380, int(self.scr_w / 4.0))
        margin_w = self.margin_w

        # Hardware & Telemetry State
        self.ser: serial.Serial | None = None
        self.serial_lock = threading.Lock()  # guards self.ser against reader/writer races
        self.stop_threads = threading.Event()
        self.telemetry = {
            "soil": [], "moisture_pct": [], "soil_temp": None,
            "temp": None, "humidity": None, "light": None,
            "relays": "0000", "pan": PAN_HOME, "tilt": TILT_HOME
        }
        self.safety = SafetyState()
        self._safety_window = None
        self._safety_warning_shown = False
        self._safety_error = None
        self._safety_status_issue = None
        self.current_pan, self.current_tilt = PAN_HOME, TILT_HOME
        self._repeat_job: str | None = None
        self._data_logger_job: str | None = None
        self._image_logger_job: str | None = None
        self._auto_ticker_job: str | None = None
        self._auto_monitor_job: str | None = None
        self._auto_safety_job: str | None = None
        self._auto_time_job: str | None = None

        self.camera = Camera(width=self.scr_w - margin_w, height=self.scr_h - int(self.scr_h / 5))
        self.plant_ai = PlantDetector()
        self.flag_capture = False
        self.photo_ref: ImageTk.PhotoImage | None = None

        # State Models & Options
        self.auto_var = tk.IntVar(value=1)
        self.soil_water_setpoint = tk.DoubleVar(value=SOIL_WATER_SETPOINT)
        self.soil_water_stop_setpoint = tk.DoubleVar(value=AUTO_TARGET_PCT)
        self.start_setpoint_display = tk.StringVar(value=f"{SOIL_WATER_SETPOINT:.0f}%")
        self.stop_setpoint_display = tk.StringVar(value=f"{AUTO_TARGET_PCT:.0f}%")
        self.plot_var = tk.IntVar(value=0)
        self.plot_range_var = tk.StringVar(value="min")
        self.period_start = self.period_end = date.today()
        self.range_summary_var = tk.StringVar(value="")
        self._period_picker = None
        self._range_refresh_job = None
        self._range_refresh_date = date.today()
        self.data_record_var = tk.StringVar(value="10s")
        self.image_record_var = tk.StringVar(value="1hr")
        self.live_var = tk.IntVar(value=1)
        self.plant_ai_var = tk.IntVar(value=0)
        self.heatmap_var = tk.IntVar(value=0)

        # Irrigation turn-off method: "SW" (soil %) or "Time" (seconds)
        self.off_method_var = tk.StringVar(value="SW")   # default: soil-based stop
        self.off_value_display = tk.StringVar(value=f"{AUTO_TARGET_PCT:.0f}%")  # shown in turn-off row
        self.pump_duration_var = tk.IntVar(value=5)        # seconds, 1-60, step 1
        self.pump_duration_display = tk.StringVar(value=" 5 sec")
        self._relay_timers: list[str | None] = []         # after() job IDs, one per relay

        # Automatic watering state. Count only fresh readings at each 2s check.
        self._telemetry_sequence = 0
        self._auto_checked_sequence = 0
        self._below_threshold_counts: list[int] = []
        self._watering_record_count = 0
        self._auto_watering_active: bool = False
        self._auto_run_dir: Path | None = None
        self._auto_start_time: float | None = None
        self._auto_channels_active: list[int] = []
        self._auto_off_method = "SW"
        self._auto_duration_sec = 0

        # Build UI Layout
        paned = tk.PanedWindow(self, orient=tk.HORIZONTAL, sashrelief=tk.RAISED, sashwidth=4)
        paned.pack(fill=tk.BOTH, expand=True)
        left_frame = tk.Frame(paned, relief=tk.SUNKEN)
        right_frame = tk.Frame(paned, width=margin_w, bg="#f8f9fa")
        paned.add(left_frame, stretch="always")
        paned.add(right_frame, stretch="never", width=margin_w)

        self._build_bottom_bar(left_frame)

        # Left Camera Canvas (scrollbars removed, frame fits automatically)
        self.x_scrl = None
        self.y_scrl = None
        self._last_display_img: np.ndarray | Image.Image | None = None
        self.canvas = tk.Canvas(left_frame, bg="black", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        # Scrollable Sidebar Container
        self.sidebar_canvas = tk.Canvas(right_frame, bg="#f8f9fa", highlightthickness=0)
        self.sidebar_scrl = tk.Scrollbar(right_frame, orient=tk.VERTICAL, command=self.sidebar_canvas.yview)
        self.sidebar_content = tk.Frame(self.sidebar_canvas, bg="#f8f9fa")

        self.sidebar_win_id = self.sidebar_canvas.create_window((0, 0), window=self.sidebar_content, anchor="nw")
        self.sidebar_canvas.config(yscrollcommand=self.sidebar_scrl.set)

        self.sidebar_scrl.pack(side=tk.RIGHT, fill=tk.Y)
        self.sidebar_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.sidebar_content.bind("<Configure>", lambda e: self.sidebar_canvas.configure(scrollregion=self.sidebar_canvas.bbox("all")))
        self.sidebar_canvas.bind("<Configure>", lambda e: self.sidebar_canvas.itemconfig(self.sidebar_win_id, width=e.width))

        def _on_mousewheel(event):
            if event.num == 4:
                self.sidebar_canvas.yview_scroll(-1, "units")
            elif event.num == 5:
                self.sidebar_canvas.yview_scroll(1, "units")
            elif getattr(event, "delta", 0):
                self.sidebar_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        self.sidebar_canvas.bind_all("<Button-4>", _on_mousewheel)
        self.sidebar_canvas.bind_all("<Button-5>", _on_mousewheel)

        # Build Sidebar Cards
        self._build_sidebar_cards()
        self._build_safety_warning()

        self.plotter = TelemetryPlotWindow(
            self,
            lambda: self.telemetry,
            range_var=self.plot_range_var,
            setpoint_var=self.soil_water_setpoint,
            start_date_var=lambda: self.period_start,
            end_date_var=lambda: self.period_end,
        )
        self._range_refresh_job = self.after(1000, self._refresh_range_day)
        self._build_menu()
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        self._init_serial()
        self._camera_loop()
        self._start_periodic_loggers()
        self._start_auto_ticker()

    def _build_safety_warning(self) -> None:
        self.safety_panel = tk.Frame(self.sidebar_content, bg="#fff3cd")
        self.safety_panel.pack(fill=tk.X, padx=10, pady=5, before=self.sidebar_content.winfo_children()[0])
        self.safety_banner = tk.Label(self.safety_panel, wraplength=self.margin_w - 40,
                                      bg="#fff3cd", fg="#842029", font=("arial", 14, "bold"),
                                      justify=tk.LEFT, padx=8, pady=8)
        self.safety_banner.pack(fill=tk.X)
        self.safety_banner.bind("<Button-1>", lambda _event: self._show_safety_warning())
        self.safety_resume_button = tk.Button(self.safety_panel, text="Resolved — resume watering",
                                             command=self._resolve_safety, state=tk.DISABLED)
        self.safety_resume_button.pack(fill=tk.X, padx=8, pady=(0, 8))
        self._refresh_safety_ui()

    def _refresh_safety_ui(self) -> None:
        if self.safety.locked:
            context = self.safety.state["context"]
            mask = context.get("channel_mask", 0)
            channels = ", ".join(f"W{i + 1}" for i in range(4) if mask & (1 << i))
            detail = f" ({channels})" if channels else ""
            reason = {"safety_timeout": "Watering reached the 60-second safety limit",
                      "firmware_timeout": "A pump reached the 60-second safety limit",
                      "controller_lock": "Controller safety stop",
                      "state_unavailable": "Saved safety status cannot be read"}.get(
                          context.get("reason"), "Controller safety stop")
            if context.get("source") == 3:
                reason = "Saved controller safety state needs recovery"
            text = f"ALL PUMPS LOCKED{detail}\n{reason}\n"
            text += f"Triggered: {context.get('timestamp', 'unknown time')}\n"
            text += "Check water, tubing, pump and sensor, then click Resolved below."
            if not self.safety.online:
                text += "\nWaiting for current controller status before reset."
            if self._safety_error:
                text += "\n" + self._safety_error
        elif self.safety.storage_error:
            text = self.safety.storage_error
        elif not self.safety.can_water:
            text = "Watering paused: waiting for current safety status from the controller."
        else:
            text = ""
        if text and self._safety_status_issue:
            text += "\n" + self._safety_status_issue
        if text and self.safety.reset_generation is not None:
            text += "\nReset requested; waiting for confirmation."
        self.safety_banner.configure(text=text)
        if text:
            self.safety_panel.pack(fill=tk.X, padx=10, pady=5, before=self.sidebar_content.winfo_children()[0])
        else:
            self.safety_panel.pack_forget()
        can_resolve = (self.safety.online and self.safety.locked
                       and not self.safety.state["pending_trip"]
                       and self.safety.reset_generation is None)
        self.safety_resume_button.configure(state=tk.NORMAL if can_resolve else tk.DISABLED)
        for button in self.water_btns:
            button.configure(state=tk.NORMAL if self.safety.can_water and not self.auto_var.get() else tk.DISABLED)
        if self.safety.locked and not self._safety_warning_shown:
            self._show_safety_warning()
        if self._safety_window and self._safety_window.winfo_exists():
            self._safety_message.set(text)
            self._safety_resolve_button.configure(state=tk.NORMAL if can_resolve else tk.DISABLED)
            if not self.safety.locked and not self.safety.storage_error:
                self._safety_window.destroy()
                self._safety_window = None
                self._safety_warning_shown = False

    def _show_safety_warning(self) -> None:
        if not self.safety.locked:
            return
        if self._safety_window and self._safety_window.winfo_exists():
            self._safety_window.lift()
            return
        self._safety_warning_shown = True
        self._safety_window = tk.Toplevel(self)
        self._safety_window.title("Pump safety stop — all pumps locked")
        self._safety_window.transient(self)
        self._safety_message = tk.StringVar(value=self.safety_banner.cget("text"))
        tk.Label(self._safety_window, textvariable=self._safety_message, wraplength=440,
                 justify=tk.LEFT, font=("arial", 14), padx=18, pady=18).pack()
        self._safety_resolve_button = tk.Button(self._safety_window, text="Resolved — resume watering",
            command=self._resolve_safety, state=self.safety_resume_button.cget("state"))
        self._safety_resolve_button.pack(padx=18, pady=(0, 18))

    def _inhibit_watering(self) -> None:
        for i, job in enumerate(self._relay_timers):
            if job is not None:
                try:
                    self.after_cancel(job)
                except (tk.TclError, ValueError):
                    pass
                self._relay_timers[i] = None
        self._finish_auto_watering(reason="safety_lock" if self.safety.locked else "safety_status_unavailable")

    def _resolve_safety(self) -> None:
        command = self.safety.resolve_command()
        if command is None or not self.ser or not self.ser.is_open:
            self.safety.reset_generation = None
            self._safety_error = "Reset unavailable. Reconnect the controller and try again."
            logger.warning("Safety reset unavailable; lock remains active", extra={"event": "safety.resolve_unavailable"})
            self._refresh_safety_ui()
            return
        self._inhibit_watering()
        self._safety_error = None
        if not self.send_command(command):
            self.safety.reset_generation = None
            self._safety_error = "Reset command failed. The safety lock remains active."
            logger.error(self._safety_error, extra={"event": "safety.resolve_failed"})
        self._refresh_safety_ui()

    def _sync_safety(self, data: dict) -> None:
        was_locked = self.safety.locked
        action = self.safety.observe(data)
        if action == "invalid":
            self._safety_status_issue = (
                "Controller telemetry has no safety status. Update the Arduino firmware, then reopen the app."
                if any(tag not in data for tag in SAFETY_TAGS) else
                "Controller safety status is invalid or unsupported. Check the Arduino firmware version."
            )
        elif action == "stale":
            self._safety_status_issue = "Controller safety status is out of date. Waiting for current status."
        else:
            self._safety_status_issue = None
        if (self.safety.locked and not was_locked or not self.safety.can_water
                and (self._auto_watering_active or any(v.get() for v in self.water_vars))):
            self._inhibit_watering()
        if action == "trip":
            self.send_command(self.safety.trip_command())
        if action == "resolved":
            self._safety_error = None
            self._below_threshold_counts = [0] * len(self.water_vars)
            self._auto_checked_sequence = self._telemetry_sequence + 1
            self._safety_warning_shown = False
        if self.safety.locked and data.get("relays") == "0000" and getattr(self, "_safety_off_generation", None) != self.safety.state["generation"]:
            self._safety_off_generation = self.safety.state["generation"]
            logger.info("Controller reports all relay outputs OFF", extra={"event": "safety.outputs_off", "context": self.safety.state})
        self._refresh_safety_ui()

    def _receive_safety_error(self, message: str) -> None:
        if self.stop_threads.is_set():
            return
        self.safety.reset_failed(message)
        self._safety_error = "Controller rejected the safety operation. The lock remains active."
        self._refresh_safety_ui()

    def _adjust_stop_setpoint(self, delta: float) -> None:
        try:
            cur = float(self.soil_water_stop_setpoint.get())
        except (ValueError, tk.TclError):
            cur = AUTO_TARGET_PCT
        new_val = round(cur + delta, 1)
        new_val = max(10.0, min(100.0, new_val))
        self.soil_water_stop_setpoint.set(new_val)

    def _adjust_start_setpoint(self, delta: float) -> None:
        try:
            cur = float(self.soil_water_setpoint.get())
        except (ValueError, tk.TclError):
            cur = SOIL_WATER_SETPOINT
        new_val = round(cur + delta, 1)
        new_val = max(10.0, min(90.0, new_val))
        self.soil_water_setpoint.set(new_val)

    def _adjust_duration(self, delta: int) -> None:
        """Adjust pump time duration by delta seconds, clamped to [1, 60]."""
        cur = self.pump_duration_var.get()
        new_val = max(1, min(60, cur + delta))
        self.pump_duration_var.set(new_val)
        self.pump_duration_display.set(f" {new_val} sec")
        # Keep off_value_display in sync when Time method is selected
        if self.off_method_var.get() == "Time":
            self.off_value_display.set(f" {new_val} sec")

    def _adjust_off_value(self, delta) -> None:
        """Adjust the turn-off value (±5% for SW, ±1 sec for Time)."""
        if self.off_method_var.get() == "SW":
            self._adjust_stop_setpoint(delta if isinstance(delta, float) else float(delta))
        else:
            self._adjust_duration(delta if isinstance(delta, int) else int(delta))

    def _update_setpoint_displays(self, *_args) -> None:
        """Keep the large threshold readouts synchronized with their variables."""
        self.start_setpoint_display.set(f"{float(self.soil_water_setpoint.get()):.0f}%")
        self.stop_setpoint_display.set(f"{float(self.soil_water_stop_setpoint.get()):.0f}%")
        # Also keep the turn-off row value label in sync when SW is active
        if hasattr(self, "off_method_var") and self.off_method_var.get() == "SW":
            self.off_value_display.set(f"{float(self.soil_water_stop_setpoint.get()):.0f}%")

    def _on_off_method_change(self, *_args) -> None:
        """Update the turn-off row display when the dropdown selection changes."""
        method = self.off_method_var.get()
        if method == "SW":
            val = float(self.soil_water_stop_setpoint.get())
            self.off_value_display.set(f"{val:.0f}%")
            self._off_step_float = 5.0
            self._off_step_int = None
        else:  # Time
            val = self.pump_duration_var.get()
            self.off_value_display.set(f" {val} sec")
            self._off_step_float = None
            self._off_step_int = 1

    def _on_irr_mode_change(self) -> None:
        """Switch turn-off method when toggling AUTO/MANUAL.

        In MANUAL mode the dropdown is switched to Time (but stays enabled).
        In AUTO mode the dropdown is fully interactive.
        """
        is_auto = bool(self.auto_var.get())
        if not is_auto:
            self.off_method_var.set("Time")
            self._on_off_method_change()

    def _auto_off_relay(self, idx: int) -> None:
        """Called by per-relay one-shot timer: turn off pump idx and update bitmask."""
        if idx < len(self.water_vars):
            self.water_vars[idx].set(0)
        if idx < len(self._relay_timers):
            self._relay_timers[idx] = None
        # Send full updated bitmask with this relay cleared
        mask = "".join(str(v.get()) for v in self.water_vars)
        self.send_bitmask(mask)
        logger.info("Manual watering timer expired", extra={"event": "watering.manual_stopped", "context": {"channel": idx + 1, "reason": "duration_elapsed"}})

    def _build_sidebar_cards(self) -> None:
        # Card 1: IRRIGATION
        card_irrigation = tk.LabelFrame(
            self.sidebar_content, text=" IRRIGATION ", font=("arial", 17, "bold"),
            bd=2, relief=tk.GROOVE, bg="#ffffff", fg="#212529"
        )
        card_irrigation.pack(fill=tk.X, padx=10, pady=(6, 5))
        card_irrigation.grid_columnconfigure(0, weight=1, uniform="irr_col")
        card_irrigation.grid_columnconfigure(1, weight=3, uniform="irr_col")

        self.ckb_auto = tk.Checkbutton(
            card_irrigation, text="AUTO", font=("arial", 19, "bold"), bg="white",
            selectcolor="#2ecc71", bd=3, indicatoron=False, variable=self.auto_var,
            height=2, command=self._on_auto_toggle
        )
        self.ckb_auto.grid(row=0, column=0, sticky="ew", padx=(6, 3), pady=0)

        set_box = tk.Frame(card_irrigation, bg="white")
        set_box.grid(row=0, column=1, sticky="nsew", padx=(3, 6), pady=0)

        # ── Turn-on row: always SW (soil moisture) ───────────────────────────
        turn_on_row = tk.Frame(set_box, bg="white")
        turn_on_row.pack(side=tk.TOP, fill=tk.X, padx=2, pady=(2, 0))
        tk.Label(turn_on_row, text="Turn on:", font=("arial", 16, "bold"), bg="white", anchor="w").pack(
            side=tk.LEFT, padx=(2, 4)
        )
        tk.Label(turn_on_row, text="SW", font=("arial", 16, "bold"), bg="white", fg="#212529").pack(
            side=tk.LEFT, padx=(0, 2)
        )
        tk.Label(
            turn_on_row, textvariable=self.start_setpoint_display, font=("arial", 16, "bold"),
            bg="white", width=4, anchor="e"
        ).pack(side=tk.LEFT, padx=(1, 0))
        self.btn_start_down = tk.Button(
            turn_on_row, text="▼", font=("arial", 14, "bold"), width=1, bd=2, bg="#f1f3f5",
            activebackground="#ced4da", repeatdelay=400, repeatinterval=150,
            command=lambda: self._adjust_start_setpoint(-5.0)
        )
        self.btn_start_down.pack(side=tk.LEFT, padx=(2, 0))
        self.btn_start_up = tk.Button(
            turn_on_row, text="▲", font=("arial", 14, "bold"), width=1, bd=2, bg="#f1f3f5",
            activebackground="#ced4da", repeatdelay=400, repeatinterval=150,
            command=lambda: self._adjust_start_setpoint(5.0)
        )
        self.btn_start_up.pack(side=tk.LEFT, padx=(0, 2))

        # ── Turn-off row: OptionMenu(SW / Time) + value + arrows ─────────────
        turn_off_row = tk.Frame(set_box, bg="white")
        turn_off_row.pack(side=tk.TOP, fill=tk.X, padx=2, pady=(0, 2))
        tk.Label(turn_off_row, text="Turn off:", font=("arial", 16, "bold"), bg="white", anchor="w").pack(
            side=tk.LEFT, padx=(2, 2)
        )
        self.off_method_dropdown = tk.OptionMenu(
            turn_off_row, self.off_method_var, "SW", "Time"
        )
        self.off_method_dropdown.config(
            font=("arial", 14, "bold"), bg="#f8f9fa", width=4, pady=1, bd=2
        )
        try:
            self.off_method_dropdown["menu"].config(font=("arial", 14, "bold"))
        except Exception:
            pass
        style_dropdown(self.off_method_dropdown, self.off_method_var)
        self.off_method_dropdown.pack(side=tk.LEFT, padx=(0, 2))
        tk.Label(
            turn_off_row, textvariable=self.off_value_display, font=("arial", 16, "bold"),
            bg="white", width=5, anchor="e"
        ).pack(side=tk.LEFT, padx=(1, 0))
        self.btn_off_down = tk.Button(
            turn_off_row, text="▼", font=("arial", 14, "bold"), width=1, bd=2, bg="#f1f3f5",
            activebackground="#ced4da", repeatdelay=400, repeatinterval=150,
            command=lambda: self._adjust_off_value(
                -5.0 if self.off_method_var.get() == "SW" else -1
            )
        )
        self.btn_off_down.pack(side=tk.LEFT, padx=(2, 0))
        self.btn_off_up = tk.Button(
            turn_off_row, text="▲", font=("arial", 14, "bold"), width=1, bd=2, bg="#f1f3f5",
            activebackground="#ced4da", repeatdelay=400, repeatinterval=150,
            command=lambda: self._adjust_off_value(
                5.0 if self.off_method_var.get() == "SW" else 1
            )
        )
        self.btn_off_up.pack(side=tk.LEFT, padx=(0, 2))

        # The irrigation controller shares these variables with the UI.
        self.btn_setpoint_down = self.btn_start_down
        self.btn_setpoint_up = self.btn_start_up
        self.btn_stop_down = self.btn_off_down
        self.btn_stop_up = self.btn_off_up
        # lbl_stop_val alias (used by _update_setpoint_displays indirectly)
        self.lbl_start_val = None
        self.lbl_stop_val = None

        self.btn_manual_mode = tk.Button(
            card_irrigation, text="Manual", font=("arial", 19, "bold"), bg="#6c757d", fg="white",
            activebackground="#5c636a", activeforeground="white", bd=3,
            height=2, command=lambda: (self.auto_var.set(1), self._on_auto_toggle())
        )
        self.btn_manual_mode.grid(row=0, column=0, sticky="ew", padx=(6, 3), pady=0)
        self.soil_water_setpoint.trace_add("write", self._update_setpoint_displays)
        self.soil_water_stop_setpoint.trace_add("write", self._update_setpoint_displays)
        # Sync off_value_display when off_method changes
        self.off_method_var.trace_add("write", self._on_off_method_change)
        # Apply initial state
        self._on_off_method_change()
        self._on_irr_mode_change()

        self.water_frame = tk.Frame(card_irrigation, bg="white")
        self.water_frame.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=6, pady=(2, 8))
        self.water_vars: list[tk.IntVar] = []
        self.water_btns: list[tk.Checkbutton] = []
        self.rebuild_relays(4)
        self._on_auto_toggle()

        # Plot and recording controls share one Data card.
        self.card_data = tk.LabelFrame(
            self.sidebar_content, text=" DATA ", font=("arial", 17, "bold"),
            bd=2, relief=tk.GROOVE, bg="white", fg="#212529",
        )
        self.card_data.pack(fill=tk.X, padx=10, pady=5)
        self.card_data.grid_columnconfigure(0, weight=1, uniform="data_col")
        self.card_data.grid_columnconfigure(1, weight=1, uniform="data_col")
        self.ckb_plot = tk.Checkbutton(
            self.card_data, text="PLOT", font=("arial", 23, "bold"), bg="white",
            selectcolor="#b0bec5", bd=3, indicatoron=False, variable=self.plot_var,
            command=lambda: self.plotter.toggle(bool(self.plot_var.get()), lambda: self.plot_var.set(0)),
        )
        self.ckb_plot.grid(row=0, column=0, sticky="nsew", padx=(6, 3), pady=2)
        range_box = tk.Frame(self.card_data, bg="white")
        range_box.grid(row=0, column=1, sticky="nsew", padx=(3, 6), pady=2)
        tk.Label(range_box, text="Range:", font=("arial", 18, "bold"), bg="white", anchor="w", width=6).pack(side=tk.LEFT, padx=(4, 2))
        self.plot_range_dropdown = tk.OptionMenu(range_box, self.plot_range_var, "min", "day", "week", "month", "period")
        self.plot_range_dropdown.config(font=("arial", 17, "bold"), bg="#f8f9fa", width=7, pady=3)
        self.plot_range_dropdown["menu"].config(font=("arial", 15, "bold"))
        style_dropdown(self.plot_range_dropdown, self.plot_range_var)
        self.plot_range_dropdown.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self._date_range_frame = tk.Frame(self.card_data, bg="white", height=44)
        self._date_range_frame.grid(row=1, column=0, columnspan=2, sticky="ew", padx=6)
        self._date_range_frame.grid_propagate(False)
        self._date_range_frame.grid_columnconfigure(0, weight=1)
        self._date_range_frame.grid_rowconfigure(0, weight=1)
        self.range_summary_label = tk.Label(
            self._date_range_frame, textvariable=self.range_summary_var,
            font=("arial", 17, "bold"), bg="white", anchor="center",
        )
        self.range_summary_label.grid(row=0, column=0, sticky="ew", padx=(4, 2))
        self.range_summary_button = tk.Button(
            self._date_range_frame, textvariable=self.range_summary_var, font=("arial", 17, "bold"),
            command=self._open_period_picker, pady=2,
        )
        self.range_summary_button.grid(row=0, column=0, sticky="ew", padx=(4, 2))
        self.record_label = tk.Label(self.card_data, text="Record", font=("arial", 18, "bold"), bg="white", anchor="center")
        self.record_label.grid(row=2, column=0, rowspan=2, sticky="nsew", padx=10, pady=8)
        self.data_record_frame = tk.Frame(self.card_data, bg="white")
        self.data_record_frame.grid(row=2, column=1, sticky="nsew", padx=(3, 6), pady=4)
        self.image_record_frame = tk.Frame(self.card_data, bg="white")
        self.image_record_frame.grid(row=3, column=1, sticky="nsew", padx=(3, 6), pady=4)
        tk.Label(self.data_record_frame, text="Data:", font=("arial", 18, "bold"), bg="white", anchor="w", width=6).pack(
            side=tk.LEFT, padx=(4, 2),
        )
        self.data_record_dropdown = tk.OptionMenu(self.data_record_frame, self.data_record_var, "10s", "1min", "1hr")
        self.data_record_dropdown.config(font=("arial", 17, "bold"), bg="#f8f9fa", width=7, pady=3)
        self.data_record_dropdown["menu"].config(font=("arial", 15, "bold"))
        style_dropdown(self.data_record_dropdown, self.data_record_var)
        self.data_record_dropdown.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Label(self.image_record_frame, text="Image:", font=("arial", 18, "bold"), bg="white", anchor="w", width=6).pack(
            side=tk.LEFT, padx=(4, 2),
        )
        self.image_record_dropdown = tk.OptionMenu(self.image_record_frame, self.image_record_var, "1sec", "1min", "1hr", "1day")
        self.image_record_dropdown.config(font=("arial", 17, "bold"), bg="#f8f9fa", width=7, pady=3)
        self.image_record_dropdown["menu"].config(font=("arial", 15, "bold"))
        style_dropdown(self.image_record_dropdown, self.image_record_var)
        self.image_record_dropdown.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.plot_range_var.trace_add("write", self._on_plot_range_changed)
        self._on_plot_range_changed()

        # Card 4: IMAGE
        card_image = tk.LabelFrame(
            self.sidebar_content, text=" IMAGE ", font=("arial", 17, "bold"),
            bd=2, relief=tk.GROOVE, bg="#ffffff", fg="#212529"
        )
        card_image.pack(fill=tk.X, padx=10, pady=5)
        card_image.grid_columnconfigure(0, weight=1)
        card_image.grid_columnconfigure(1, weight=1)

        self.ckb_live = tk.Checkbutton(
            card_image, text="LIVE", font=("arial", 23, "bold"), bg="white",
            selectcolor="#f1c40f", bd=3, indicatoron=False, variable=self.live_var,
            command=self._on_live_toggle
        )
        self.ckb_live.grid(row=0, column=0, sticky="nsew", padx=(6, 3), pady=4, ipady=10)

        self.btn_capture = tk.Button(
            card_image, text="Capture", font=("arial", 23, "bold"), bg="white", fg="black",
            activebackground="white", activeforeground="black", bd=3, command=self._on_capture
        )
        self.btn_capture.grid(row=0, column=1, sticky="nsew", padx=(3, 6), pady=4, ipady=10)
        self._bind_capture_click_hold()

        # Card 5: PLANT
        card_plant = tk.LabelFrame(
            self.sidebar_content, text=" PLANT ", font=("arial", 17, "bold"),
            bd=2, relief=tk.GROOVE, bg="#ffffff", fg="#212529"
        )
        card_plant.pack(fill=tk.X, padx=10, pady=5)
        card_plant.grid_columnconfigure(0, weight=1)
        card_plant.grid_columnconfigure(1, weight=1)

        self.ckb_plant_ai = tk.Checkbutton(
            card_plant, text="AI", font=("arial", 25, "bold"), bg="white",
            selectcolor="#ffb703", bd=3, indicatoron=False, variable=self.plant_ai_var,
            command=self._on_plant_ai_toggle
        )
        self.ckb_plant_ai.grid(row=0, column=0, sticky="nsew", padx=(6, 3), pady=4, ipady=10)

        self.ckb_heatmap = tk.Checkbutton(
            card_plant, text="Heatmap", font=("arial", 25, "bold"), bg="white",
            selectcolor="#e63946", bd=3, indicatoron=False, variable=self.heatmap_var,
            command=self._on_heatmap_toggle
        )
        self.ckb_heatmap.grid(row=0, column=1, sticky="nsew", padx=(3, 6), pady=4, ipady=10)

        # Card 6: Camera Gimbal (Untitled card with groove border)
        self.gimbal_frame = tk.Frame(self.sidebar_content, bg="#f8f9fa", bd=2, relief=tk.GROOVE)
        self.gimbal_frame.pack(fill=tk.X, padx=10, pady=(6, 4))
        for i in range(3):
            self.gimbal_frame.grid_columnconfigure(i, weight=1, uniform="g_col")
            self.gimbal_frame.grid_rowconfigure(i, weight=1, uniform="g_row")

        self.lbl_gimbal = tk.Label(
            self.gimbal_frame, text="Camera\nGimbal", font=("arial", 22, "bold"),
            fg="#0d6efd", bg="#f8f9fa"
        )
        self.lbl_gimbal.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

        gcfg = {
            "font": ("arial", 30, "bold"), "bd": 3, "bg": "#495057", "fg": "white",
            "activebackground": "#6c757d", "activeforeground": "white"
        }
        dpad = [
            ("btn_tilt_up", "▲", 0, 1, lambda: self.nudge_tilt(-GIMBAL_STEP)),
            ("btn_pan_left", "◀", 1, 0, lambda: self.nudge_pan(GIMBAL_STEP)),
            ("btn_pan_right", "▶", 1, 2, lambda: self.nudge_pan(-GIMBAL_STEP)),
            ("btn_tilt_down", "▼", 2, 1, lambda: self.nudge_tilt(GIMBAL_STEP)),
        ]
        for attr, text, r, c, action in dpad:
            btn = tk.Button(self.gimbal_frame, text=text, **gcfg)
            btn.grid(row=r, column=c, sticky="nsew", padx=4, pady=4, ipady=8)
            btn.bind("<ButtonPress-1>", lambda e, a=action: self._start_repeat(a))
            btn.bind("<ButtonRelease-1>", self._stop_repeat)
            btn.bind("<Leave>", self._stop_repeat)
            setattr(self, attr, btn)

        self.btn_home = tk.Button(
            self.gimbal_frame, text="Home", font=("arial", 25, "bold"), bd=3,
            bg="#0d6efd", fg="white", activebackground="#0b5ed7", activeforeground="white",
            command=self.home_gimbal
        )
        self.btn_home.grid(row=1, column=1, sticky="nsew", padx=4, pady=4, ipady=8)

    def _refresh_range_summary(self, now=None):
        now = now or datetime.now()
        mode = self.plot_range_var.get()
        self.range_summary_var.set(range_date_label(mode, now, self.period_start, self.period_end))
        if mode == "period" and Calendar is None:
            self.range_summary_var.set("Calendar unavailable")

    def _on_plot_range_changed(self, *_args):
        self._refresh_range_summary()
        if self.plot_range_var.get() == "period":
            self.range_summary_label.grid_remove()
            self.range_summary_button.grid()
            self.range_summary_button.configure(state=tk.NORMAL if Calendar else tk.DISABLED)
        else:
            self.range_summary_button.grid_remove()
            self.range_summary_label.grid()
            self._close_period_picker()

    def _refresh_range_day(self):
        now = datetime.now()
        if now.date() != self._range_refresh_date:
            self._range_refresh_date = now.date()
            self._refresh_range_summary(now)
            if self.plot_range_var.get() in ("day", "week", "month") and self.plotter.window:
                self.plotter._render_current_mode()
        self._range_refresh_job = self.after(1000, self._refresh_range_day)

    def _open_period_picker(self):
        if Calendar is None or self.plot_range_var.get() != "period":
            return
        if self._period_picker is not None and self._period_picker.winfo_exists():
            self._period_picker.lift()
            self._period_picker.focus_set()
            return
        self._period_picker = DateRangePicker(
            self, self.period_start, self.period_end, self._apply_period, self.range_summary_button,
        )

    def _apply_period(self, start: date, end: date):
        self.period_start, self.period_end = start, end
        self._refresh_range_summary()
        if self.plot_range_var.get() == "period" and self.plotter.window:
            self.plotter._render_current_mode()

    def _close_period_picker(self):
        if self._period_picker is not None and self._period_picker.winfo_exists():
            self._period_picker.destroy()
        self._period_picker = None

    def destroy(self):
        job = getattr(self, "_range_refresh_job", None)
        if job is not None:
            self.after_cancel(job)
            self._range_refresh_job = None
        if hasattr(self, "_period_picker"):
            self._close_period_picker()
        super().destroy()

    def _build_bottom_bar(self, parent: tk.Frame) -> None:
        bar = tk.Frame(parent, bg="#1a1d20", height=130, relief=tk.GROOVE, bd=3)
        bar.pack(side=tk.BOTTOM, fill=tk.X, padx=2, pady=2)
        bar.pack_propagate(False)

        self.btn_exit = tk.Button(
            bar,
            text="✕ Exit",
            font=("arial", 18, "bold"),
            bg="#dc3545",
            fg="white",
            activebackground="#bb2d3b",
            activeforeground="white",
            bd=3,
            padx=16,
            pady=8,
            command=self.on_closing,
        )
        self.btn_exit.pack(side=tk.RIGHT, padx=14, pady=10)

        row1 = tk.Frame(bar, bg="#1a1d20")
        row1.pack(side=tk.TOP, fill=tk.X, padx=12, pady=(6, 0))
        tk.Label(row1, text="ENV:", font=OUTPUT_FONT, fg="#90e0ef", bg="#1a1d20").pack(side=tk.LEFT, padx=(0, 12))

        self.lbl_soil_temp = tk.Label(row1, text="Soil: --.-°C", font=OUTPUT_FONT, fg=DARK_YELLOW, bg="#1a1d20")
        self.lbl_air_temp = tk.Label(row1, text="Air: --.-°C", font=OUTPUT_FONT, fg=AIR_TEMP_COLOR, bg="#1a1d20")
        self.lbl_air_humi = tk.Label(row1, text="RH: --.-%", font=OUTPUT_FONT, fg=HUMIDITY_COLOR, bg="#1a1d20")
        self.lbl_light = tk.Label(row1, text="Light: -- lux", font=OUTPUT_FONT, fg=LIGHT_COLOR, bg="#1a1d20")
        
        tpu_init_text = "AI: Ready" if getattr(self, "plant_ai", None) and self.plant_ai.is_available else "TPU: Disconnected"
        tpu_init_color = "#06d6a0" if getattr(self, "plant_ai", None) and self.plant_ai.is_available else "#e63946"
        self.lbl_tpu_status = tk.Label(row1, text=tpu_init_text, font=OUTPUT_FONT, fg=tpu_init_color, bg="#1a1d20")

        for lbl in (self.lbl_soil_temp, self.lbl_air_temp, self.lbl_air_humi, self.lbl_light, self.lbl_tpu_status):
            lbl.pack(side=tk.LEFT, padx=10)

        row2 = tk.Frame(bar, bg="#1a1d20")
        row2.pack(side=tk.TOP, fill=tk.X, padx=12, pady=(2, 6))
        tk.Label(row2, text="Soil moisture:", font=OUTPUT_FONT, fg=DARK_YELLOW, bg="#1a1d20").pack(side=tk.LEFT, padx=(0, 12))
        self.lbl_soil_moist = tk.Label(row2, text="S1: --  |  S2: --  |  S3: --  |  S4: --", font=OUTPUT_FONT, fg="white", bg="#1a1d20")
        self.lbl_soil_moist.pack(side=tk.LEFT, padx=10)

    def _start_periodic_loggers(self) -> None:
        data_ms = parse_interval_to_ms(self.data_record_var.get(), default_ms=10_000)
        self._data_logger_job = self.after(data_ms, self._periodic_data_logger)

        img_ms = parse_interval_to_ms(self.image_record_var.get(), default_ms=3_600_000)
        self._image_logger_job = self.after(img_ms, self._periodic_image_logger)

    def _periodic_data_logger(self) -> None:
        try:
            if not self._auto_watering_active:
                moist = self.telemetry.get("moisture_pct", [])
                write_telemetry_csv(TELEMETRY_DIR, self.telemetry, moist)
        except Exception:
            logger.exception("Periodic telemetry recording failed", extra={"event": "telemetry.periodic_write_failed", "rate_limit": True})
        finally:
            interval_ms = parse_interval_to_ms(self.data_record_var.get(), default_ms=10_000)
            self._data_logger_job = self.after(interval_ms, self._periodic_data_logger)

    def _periodic_image_logger(self) -> None:
        try:
            if not self._auto_watering_active and self.camera and self.camera.is_available:
                clean_frame = self.camera.capture_array()
                if clean_frame is not None:
                    img_path = IMAGES_DIR / f"IMG_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    self._save_image(img_path, clean_frame)
        except Exception:
            logger.exception("Periodic image recording failed", extra={"event": "image.periodic_write_failed", "rate_limit": True})
        finally:
            interval_ms = parse_interval_to_ms(self.image_record_var.get(), default_ms=3_600_000)
            self._image_logger_job = self.after(interval_ms, self._periodic_image_logger)

    def _start_auto_ticker(self) -> None:
        self._auto_ticker_job = self.after(AUTO_CHECK_INTERVAL_MS, self._auto_check_ticker)

    def _auto_check_ticker(self) -> None:
        self._auto_ticker_job = None
        try:
            fresh = self._telemetry_sequence != self._auto_checked_sequence
            self._auto_checked_sequence = self._telemetry_sequence
            self._refresh_safety_ui()
            if not self.safety.can_water or not self.auto_var.get() or self._auto_watering_active or not fresh:
                self._below_threshold_counts = [0] * len(self.water_vars)
                return
            moistures = self.telemetry.get("moisture_pct", [])
            setpoint = float(self.soil_water_setpoint.get())
            previous = self._below_threshold_counts
            self._below_threshold_counts = [
                (previous[ch] if ch < len(previous) else 0) + 1
                if ch < len(moistures) and moistures[ch] is not None and moistures[ch] < setpoint
                else 0
                for ch in range(len(self.water_vars))
            ]
            self._start_auto_watering()
        except Exception:
            self._below_threshold_counts = [0] * len(self.water_vars)
            logger.exception("Automatic watering check failed", extra={"event": "watering.check_failed", "rate_limit": True})
        finally:
            self._start_auto_ticker()

    def _start_auto_watering(self) -> None:
        if not self.safety.can_water or not self.auto_var.get() or self._auto_watering_active:
            return
        moistures = self.telemetry.get("moisture_pct", [])
        setpoint = float(self.soil_water_setpoint.get())
        active_channels = [
            ch for ch, m in enumerate(moistures[:len(self.water_vars)])
            if m is not None and m < setpoint
            and ch < len(self._below_threshold_counts)
            and self._below_threshold_counts[ch] >= AUTO_START_READINGS
        ]
        if not active_channels:
            return

        # Resolve settings and arm BOTH stop paths before energizing any pump.
        # Use the same mode variable as the SW/Time dropdown.
        try:
            self._auto_off_method = self.off_method_var.get()
            if self._auto_off_method not in ("SW", "Time"):
                raise ValueError("Unknown irrigation turn-off method")
            self._auto_duration_sec = max(
                1, min(MAX_WATERING_SEC, int(self.pump_duration_var.get()))
            )
            run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self._auto_run_dir = AUTO_WATERING_DIR / run_stamp
            self._auto_run_dir.mkdir(parents=True, exist_ok=True)
            self._auto_start_time = time.monotonic()
            self._auto_channels_active = list(active_channels)
            self._auto_watering_active = True
            self._below_threshold_counts = [0] * len(self.water_vars)
            self._watering_record_count = 0
            self._auto_safety_job = self.after(
                MAX_WATERING_SEC * 1000, self._auto_safety_stop
            )
            if self._auto_off_method == "Time":
                self._auto_time_job = self.after(
                    self._auto_duration_sec * 1000, self._finish_auto_watering
                )
            self._auto_monitor_job = self.after(AUTO_CHECK_INTERVAL_MS, self._auto_watering_monitor)
            self._apply_auto_channels()
            self._log_watering_telemetry()
            logger.info("Automatic watering requested", extra={"event": "watering.auto_started", "context": {
                "run_id": run_stamp, "channels": [c + 1 for c in active_channels],
                "off_method": self._auto_off_method, "duration_sec": self._auto_duration_sec,
                "start_threshold_pct": setpoint, "stop_threshold_pct": self.soil_water_stop_setpoint.get(),
                "moisture_pct": moistures, "safety_timeout_sec": MAX_WATERING_SEC,
            }})
        except Exception:
            logger.exception("Automatic watering startup failed", extra={"event": "watering.start_failed"})
            self._finish_auto_watering(reason="startup_failed")
            raise

    def _apply_auto_channels(self) -> None:
        mask = "".join(
            "1" if i in self._auto_channels_active else "0"
            for i in range(len(self.water_vars))
        )
        for i, var in enumerate(self.water_vars):
            var.set(1 if i in self._auto_channels_active else 0)
        self.send_bitmask(mask)

    def _finish_auto_watering(self, reason: str = "duration_elapsed") -> None:
        """Stop pumps and cancel every callback owned by this watering run."""
        was_active = self._auto_watering_active
        stop_context = None
        if was_active:
            stop_context = {
                "run_id": self._auto_run_dir.name if self._auto_run_dir else None,
                "reason": reason, "channels": [c + 1 for c in self._auto_channels_active],
                "elapsed_sec": round(time.monotonic() - self._auto_start_time, 3) if self._auto_start_time is not None else None,
            }
        self._auto_watering_active = False
        self._auto_channels_active = []
        self._auto_start_time = None
        self._below_threshold_counts = [0] * len(self.water_vars)
        self._auto_checked_sequence = self._telemetry_sequence
        for var in self.water_vars:
            var.set(0)
        self.send_bitmask("0" * len(self.water_vars))
        for attr in ("_auto_monitor_job", "_auto_time_job", "_auto_safety_job"):
            job = getattr(self, attr)
            setattr(self, attr, None)
            if job is not None:
                try:
                    self.after_cancel(job)
                except (tk.TclError, ValueError):
                    pass
        if was_active:
            logger.info("Automatic watering stop requested", extra={"event": "watering.auto_stopped", "context": stop_context})
            self._log_watering_telemetry()

    def _auto_safety_stop(self) -> None:
        self._auto_safety_job = None
        if self._auto_watering_active:
            # At a shared deadline, planned Time completion is an ordinary stop.
            # A firmware timeout reported independently still always locks.
            if self._auto_off_method == "Time" and time.monotonic() - self._auto_start_time >= self._auto_duration_sec:
                self._finish_auto_watering()
                return
            channels = list(self._auto_channels_active)
            self.safety.trip({"reason": "safety_timeout", "channel_mask": sum(1 << ch for ch in channels),
                "run_id": self._auto_run_dir.name if self._auto_run_dir else None,
                "elapsed_sec": time.monotonic() - self._auto_start_time,
                "moisture_pct": self.telemetry.get("moisture_pct", [])},
                stop=lambda: self._finish_auto_watering(reason="safety_timeout"))
            logger.warning("Hard watering safety timeout reached", extra={"event": "watering.safety_stop", "context": {"timeout_sec": MAX_WATERING_SEC}})
            self._inhibit_watering()
            self.send_command(self.safety.trip_command())
            self._refresh_safety_ui()

    def _auto_watering_monitor(self) -> None:
        self._auto_monitor_job = None
        self._check_auto_watering_stop()
        if self._auto_watering_active:
            self._auto_monitor_job = self.after(AUTO_CHECK_INTERVAL_MS, self._auto_watering_monitor)

    def _check_auto_watering_stop(self) -> None:
        """Apply stop decisions on every fresh reading, before optional recording."""
        if not self._auto_watering_active:
            return
        try:
            elapsed = time.monotonic() - self._auto_start_time
            if not self.auto_var.get():
                self._finish_auto_watering(reason="mode_changed")
                return
            if self._auto_off_method == "Time":
                if elapsed >= self._auto_duration_sec:
                    self._finish_auto_watering()
                    return
            if elapsed >= MAX_WATERING_SEC:
                self._auto_safety_stop()
                return
            if self._auto_off_method != "Time":
                stop_target = float(self.soil_water_stop_setpoint.get())
                moistures = self.telemetry.get("moisture_pct", [])
                previous_channels = self._auto_channels_active
                self._auto_channels_active = [
                    ch for ch in self._auto_channels_active
                    if ch < len(moistures) and moistures[ch] is not None
                    and moistures[ch] < stop_target
                ]
                for ch in previous_channels:
                    if ch not in self._auto_channels_active:
                        moisture = moistures[ch] if ch < len(moistures) else None
                        logger.info("Channel watering stop requested", extra={"event": "watering.channel_stopped", "context": {
                            "run_id": self._auto_run_dir.name if self._auto_run_dir else None,
                            "channel": ch + 1, "reason": "sensor_missing" if moisture is None else "moisture_target_reached",
                            "moisture_pct": moisture, "stop_threshold_pct": stop_target,
                        }})
                if not self._auto_channels_active:
                    self._finish_auto_watering(reason="channels_finished")
                    return
            self._apply_auto_channels()
        except Exception:
            logger.exception("Automatic watering control failed; requesting pump stop", extra={"event": "watering.control_failed"})
            self._finish_auto_watering(reason="control_failed")

    def _log_watering_telemetry(self) -> None:
        data = {**self.telemetry, "relays": "".join(str(var.get()) for var in self.water_vars)}
        write_telemetry_csv(TELEMETRY_DIR, data, data.get("moisture_pct", []))

    def _record_watering_image(self, run_dir: Path) -> None:
        if self.camera and self.camera.is_available:
            try:
                clean_frame = self.camera.capture_array()
                if clean_frame is not None:
                    img_name = f"IMG_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
                    self._save_image(run_dir / img_name, clean_frame)
            except Exception:
                logger.exception("Watering image recording failed", extra={"event": "image.watering_write_failed", "context": {"run_id": run_dir.name}, "rate_limit": True})

    def _save_image(self, path: Path, frame: np.ndarray) -> None:
        """OpenCV reports some write failures as False rather than exceptions."""
        if not cv2.imwrite(str(path), frame):
            logger.error("Image write failed", extra={"event": "image.write_failed", "context": {"path": path}, "rate_limit": True})
            return
        logger.debug("Image saved", extra={"event": "image.saved", "context": {"path": path}})

    def _bind_capture_click_hold(self) -> None:
        def on_press(event=None):
            if self.live_var.get():
                self.btn_capture.config(bg="purple", fg="white", activebackground="purple", activeforeground="white")

        def on_release(event=None):
            if self.live_var.get():
                self.btn_capture.config(bg="white", fg="black", activebackground="white", activeforeground="black")

        self.btn_capture.bind("<ButtonPress-1>", on_press)
        self.btn_capture.bind("<ButtonRelease-1>", on_release)
        self.btn_capture.bind("<Leave>", on_release)

    def rebuild_relays(self, count: int) -> None:
        """Dynamically create W1..WN relay buttons in 1 row with solid black text."""
        # Cancel any live relay timers before rebuilding
        for job in self._relay_timers:
            if job is not None:
                try:
                    self.after_cancel(job)
                except Exception:
                    pass
        self._relay_timers.clear()

        for b in self.water_btns:
            b.destroy()
        self.water_btns.clear()
        self.water_vars.clear()
        relays_str = self.telemetry.get("relays", "")
        state = tk.DISABLED if self.auto_var.get() or not self.safety.can_water else tk.NORMAL
        n = max(1, min(5, count))

        for i in range(n):
            var = tk.IntVar(value=1 if (i < len(relays_str) and relays_str[i] == '1') else 0)
            self.water_vars.append(var)
            btn = tk.Checkbutton(
                self.water_frame, text=f"W{i+1}", font=("arial", 22, "bold"), bg="white",
                fg="black", activeforeground="black", disabledforeground="#9e9e9e",
                selectcolor="#1e88e5", indicatoron=False, variable=var, bd=3, state=state,
                command=lambda idx=i: self._send_manual_relays(idx)
            )
            btn.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2, ipady=14, pady=2)
            self.water_btns.append(btn)
            self._relay_timers.append(None)

    def _on_auto_toggle(self) -> None:
        is_auto = bool(self.auto_var.get())
        logger.info("Irrigation mode changed", extra={"event": "watering.mode_changed", "context": {"mode": "auto" if is_auto else "manual"}})
        self.ckb_auto.config(text="AUTO" if is_auto else "MANUAL")
        if is_auto:
            self.ckb_auto.grid()
            self.btn_manual_mode.grid_remove()
            self.btn_manual_mode.config(state=tk.DISABLED)
        else:
            self.ckb_auto.grid_remove()
            self.btn_manual_mode.config(state=tk.NORMAL)
            self.btn_manual_mode.grid()
            # In Manual: force Time turn-off and disable dropdown
            self.off_method_var.set("Time")
        self._on_irr_mode_change()
        state = tk.DISABLED if is_auto or not self.safety.can_water else tk.NORMAL
        for b in self.water_btns:
            b.config(state=state, disabledforeground="#9e9e9e")
        # Stop any existing run on either mode transition. Old callbacks must
        # never re-energize pumps after the user has switched to MANUAL.
        self._finish_auto_watering(reason="mode_changed")
        for i, job in enumerate(self._relay_timers):
            if job is not None:
                self.after_cancel(job)
                self._relay_timers[i] = None

    def _on_live_toggle(self) -> None:
        live = bool(self.live_var.get())
        self.btn_capture.config(
            state=tk.NORMAL if live else tk.DISABLED,
            bg="white" if live else "light grey",
            fg="black" if live else "dark grey",
            activebackground="white" if live else "light grey",
            activeforeground="black" if live else "dark grey"
        )

    def _update_tpu_status_label(self) -> None:
        ai_active = bool(self.plant_ai_var.get() or self.heatmap_var.get())
        if ai_active:
            if self.plant_ai.is_available:
                self.lbl_tpu_status.config(text=f"AI: Active ({self.plant_ai.last_latency_ms:.1f} ms)", fg="#06d6a0")
            else:
                self.lbl_tpu_status.config(text="TPU: Disconnected", fg="#e63946")
        else:
            if self.plant_ai.is_available:
                self.lbl_tpu_status.config(text="AI: Ready", fg="#06d6a0")
            else:
                self.lbl_tpu_status.config(text="TPU: Disconnected", fg="#e63946")

    def _on_plant_ai_toggle(self) -> None:
        self._update_tpu_status_label()

    def _on_heatmap_toggle(self) -> None:
        self._update_tpu_status_label()

    def _on_capture(self) -> None:
        if self.live_var.get() and self.camera.is_available:
            self.flag_capture = True
            self.btn_capture.config(bg="purple", fg="white", activebackground="purple", activeforeground="white")
            self.after(200, lambda: self.live_var.get() and self.btn_capture.config(
                bg="white", fg="black", activebackground="white", activeforeground="black"
            ))

    def _send_manual_relays(self, relay_idx: int | None = None) -> None:
        """Handle manual relay toggle. Always time-based one-shot in manual mode."""
        if not self.safety.can_water or self.auto_var.get():
            return
        if relay_idx is not None:
            # One-shot timed run for this relay
            is_on = bool(self.water_vars[relay_idx].get())
            logger.info("Manual relay toggle requested", extra={"event": "watering.manual_requested", "context": {
                "channel": relay_idx + 1, "enabled": is_on,
                "duration_sec": max(1, min(MAX_WATERING_SEC, self.pump_duration_var.get())),
            }})
            if is_on:
                # Cancel any existing timer for this relay first
                if relay_idx < len(self._relay_timers) and self._relay_timers[relay_idx] is not None:
                    try:
                        self.after_cancel(self._relay_timers[relay_idx])
                    except Exception:
                        pass
                    self._relay_timers[relay_idx] = None
                # Send bitmask with this relay on
                mask = "".join(str(v.get()) for v in self.water_vars)
                self.send_bitmask(mask)
                # Schedule auto-off after duration
                duration_ms = max(1, min(MAX_WATERING_SEC, self.pump_duration_var.get())) * 1000
                job = self.after(duration_ms, lambda i=relay_idx: self._auto_off_relay(i))
                if relay_idx < len(self._relay_timers):
                    self._relay_timers[relay_idx] = job
            else:
                # User pressed again mid-run: cancel timer and turn off immediately
                if relay_idx < len(self._relay_timers) and self._relay_timers[relay_idx] is not None:
                    try:
                        self.after_cancel(self._relay_timers[relay_idx])
                    except Exception:
                        pass
                    self._relay_timers[relay_idx] = None
                mask = "".join(str(v.get()) for v in self.water_vars)
                self.send_bitmask(mask)
        else:
            self.send_bitmask("".join(str(v.get()) for v in self.water_vars))

    def send_bitmask(self, bitmask: str) -> None:
        self.send_command(bitmask)

    def send_command(self, cmd: str) -> bool:
        command = cmd.strip()
        is_bitmask = bool(command) and all(c in "01" for c in command)
        is_stop = is_bitmask and "1" not in command
        if is_bitmask and not is_stop and not self.safety.can_water:
            logger.warning("Pump ON command blocked by safety state", extra={"event": "safety.command_blocked", "context": {"command": command}})
            return False
        if self.ser and self.ser.is_open:
            try:
                with self.serial_lock:
                    self.ser.write((cmd.strip() + "\n").encode("utf-8"))
                    self.ser.flush()
                changed = is_bitmask and command != getattr(self, "_last_logged_bitmask", None)
                logger.log(logging.INFO if changed else logging.DEBUG,
                           "Serial command written (awaiting device confirmation)",
                           extra={"event": "serial.command_sent", "context": {"command": command}})
                if is_bitmask:
                    self._last_logged_bitmask = command
                return True
            except Exception:
                logger.log(logging.CRITICAL if is_stop else logging.ERROR, "Serial command failed", exc_info=True,
                           extra={"event": "serial.write_failed", "context": {"command": command}, "rate_limit": True})
        else:
            logger.log(logging.CRITICAL if is_stop else logging.WARNING, "Cannot send command; serial connection unavailable",
                       extra={"event": "serial.command_unavailable", "context": {"command": command}, "rate_limit": True})
        return False

    def _start_repeat(self, action_fn) -> None:
        """Execute action immediately, then schedule repeated execution while held."""
        self._stop_repeat()
        action_fn()

        def _repeat_step():
            action_fn()
            self._repeat_job = self.after(100, _repeat_step)

        self._repeat_job = self.after(200, _repeat_step)

    def _stop_repeat(self, event=None) -> None:
        """Cancel active press-and-hold repeat timer."""
        if self._repeat_job is not None:
            try:
                self.after_cancel(self._repeat_job)
            except Exception:
                pass
            self._repeat_job = None

    def nudge_pan(self, delta: int) -> None:
        new_pan = max(PAN_MIN, min(PAN_MAX, self.current_pan + delta))
        if new_pan == self.current_pan:
            return
        self.current_pan = new_pan
        self.send_command(f"p {new_pan}")

    def nudge_tilt(self, delta: int) -> None:
        new_tilt = max(TILT_MIN, min(TILT_MAX, self.current_tilt + delta))
        if new_tilt == self.current_tilt:
            return
        self.current_tilt = new_tilt
        self.send_command(f"t {new_tilt}")

    def home_gimbal(self) -> None:
        self._stop_repeat()
        self.current_pan, self.current_tilt = PAN_HOME, TILT_HOME
        self.send_command("h")

    def _init_serial(self) -> None:
        port = find_arduino_port()
        if not port:
            logger.warning("No Arduino detected", extra={"event": "serial.not_found"})
            return
        try:
            self.ser = serial.Serial(port=port, baudrate=BAUDRATE, timeout=1.0)
            time.sleep(2.0)
            self.ser.reset_input_buffer()
            self.send_bitmask("0000")
            self.send_command("safety status")
            logger.info("Serial connection opened", extra={"event": "serial.connected", "context": {"port": port, "baud": BAUDRATE}})
            threading.Thread(target=self._serial_reader, name="serial-reader", daemon=True).start()
        except Exception:
            logger.exception("Cannot open serial connection", extra={"event": "serial.connection_failed", "context": {"port": port}})

    def _update_telemetry_ui(self, data: dict, moist: list[float | None]) -> None:
        st, at, ah, lv = data.get("soil_temp"), data.get("temp"), data.get("humidity"), data.get("light")
        self.lbl_soil_temp.config(text=f"Soil: {st:.1f}°C" if st is not None else "Soil: N/A")
        self.lbl_air_temp.config(text=f"Air: {at:.1f}°C" if at is not None else "Air: N/A")
        self.lbl_air_humi.config(text=f"RH: {ah:.1f}%" if ah is not None else "RH: N/A")
        self.lbl_light.config(text=f"Light: {lv} lux" if lv is not None else "Light: N/A")

        moist_strs = [f"S{i+1}: {m:.1f}%" if m is not None else f"S{i+1}: --" for i, m in enumerate(moist)]
        self.lbl_soil_moist.config(text="  |  ".join(moist_strs) if moist_strs else "No sensors")

        relays_str = data.get("relays", "")
        for i in range(min(len(relays_str), len(self.water_vars))):
            expected = 1 if relays_str[i] == "1" else 0
            if self.water_vars[i].get() != expected:
                self.water_vars[i].set(expected)

    def _receive_telemetry(self, data: dict, moist: list[float | None]) -> None:
        """Process each serial frame once, on the Tk thread."""
        if self.stop_threads.is_set():
            return
        self.telemetry = {**data, "moisture_pct": moist}
        self._sync_safety(data)
        previous_relays = getattr(self, "_last_observed_relays", None)
        if data.get("relays") != previous_relays:
            logger.info("Device reported relay state", extra={"event": "serial.relay_state", "context": {"previous": previous_relays, "relays": data.get("relays")}})
            self._last_observed_relays = data.get("relays")
        logger.debug("Telemetry received", extra={"event": "telemetry.received", "context": self.telemetry})
        self._telemetry_sequence += 1
        soil = data.get("soil", [])
        if soil and len(soil) != len(self.water_vars):
            self.rebuild_relays(len(soil))
            self._below_threshold_counts = [0] * len(self.water_vars)
        self._update_telemetry_ui(data, moist)

        was_watering = self._auto_watering_active
        run_dir = self._auto_run_dir
        if was_watering:
            self._watering_record_count += 1
            self._check_auto_watering_stop()
            if self._watering_record_count % WATERING_RECORD_EVERY == 0:
                # Finish already logs OFF; avoid duplicating that final CSV row.
                if self._auto_watering_active:
                    self._log_watering_telemetry()
                if run_dir:
                    self._record_watering_image(run_dir)
        else:
            # A wet/missing reading between ticker checks breaks the dry streak.
            setpoint = float(self.soil_water_setpoint.get())
            for ch in range(len(self._below_threshold_counts)):
                if not self.auto_var.get() or ch >= len(moist) or moist[ch] is None or moist[ch] >= setpoint:
                    self._below_threshold_counts[ch] = 0

    def _serial_reader(self) -> None:
        rx_buf = ""
        failed = False
        while not self.stop_threads.is_set():
            if self.ser and self.ser.is_open:
                try:
                    n = self.ser.in_waiting
                    if n:
                        rx_buf += self.ser.read(n).decode("utf-8", errors="replace")
                        while "\n" in rx_buf:
                            line, rx_buf = rx_buf.split("\n", 1)
                            line = line.strip()
                            if not line:
                                continue
                            data = parse_telemetry_line(line)
                            if data:
                                soil = data.get("soil", [])
                                moist = [raw_to_moisture(v, i) for i, v in enumerate(soil)]
                                self.after(0, lambda d=data, m=moist: self._receive_telemetry(d, m))
                            else:
                                if line.lower().startswith("err:") and "safety" in line.lower():
                                    self.after(0, lambda msg=line: self._receive_safety_error(msg))
                                logger.log(logging.ERROR if line.lower().startswith("err:") else logging.DEBUG,
                                           "Arduino message", extra={"event": "serial.device_message", "context": {"message": line[:512]}, "rate_limit": True})
                        if failed:
                            logger.info("Serial reads recovered", extra={"event": "serial.reader_recovered"})
                            failed = False
                    else:
                        time.sleep(0.05)
                except Exception:
                    if not self.stop_threads.is_set():
                        logger.exception("Serial read failed", extra={"event": "serial.reader_failed", "rate_limit": True})
                        failed = True
                    time.sleep(0.1)
            else:
                self.stop_threads.wait(0.1)

    def _apply_plant_ai_overlays(self, frame: np.ndarray) -> tuple[np.ndarray, float | None]:
        pai = bool(self.plant_ai_var.get())
        hmap = bool(self.heatmap_var.get())
        if not (pai or hmap):
            return frame, None

        if pai and not hmap:
            # AI only: run TPU inference, draw bbox + health labels
            results, latency = self.plant_ai.detect_and_analyze(frame)
            out = overlays.draw_overlay(frame, results, latency, show_bbox=True, tpu_available=self.plant_ai.is_available)
        elif not pai and hmap:
            # Heatmap only: full-frame HSV colormap, no TPU needed
            out = overlays.draw_full_frame_heatmap(frame, tpu_available=self.plant_ai.is_available)
            latency = 0.0
        else:
            # Both ON: no interaction. AI shows bboxes, heatmap overlays entire frame with dimmed background
            results, latency = self.plant_ai.detect_and_analyze(frame)
            hmap_frame = overlays.draw_full_frame_heatmap(frame, latency_ms=latency, show_hud=False, tpu_available=self.plant_ai.is_available)
            out = overlays.draw_overlay(hmap_frame, results, latency, show_bbox=True, tpu_available=self.plant_ai.is_available)

        return out, latency

    def _camera_loop(self) -> None:
        if self.live_var.get() and self.camera.is_available:
            frame = self.camera.capture_array()
            if frame is not None:
                display_frame, latency = self._apply_plant_ai_overlays(frame)
                if latency is not None:
                    if self.plant_ai.is_available:
                        self.lbl_tpu_status.config(text=f"AI: Active ({latency:.1f} ms)", fg="#06d6a0")
                    else:
                        self.lbl_tpu_status.config(text="TPU: Disconnected", fg="#e63946")
                self.display_image(display_frame)
                if self.flag_capture:
                    # Guarantees saving clean raw camera frame without overlays
                    out = IMAGES_DIR / f"IMG_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    self._save_image(out, frame)
                    logger.info("Snapshot requested", extra={"event": "image.snapshot_requested", "context": {"path": out}})
                    self.flag_capture = False
        self.after(30, self._camera_loop)

    def display_image(self, img: np.ndarray | Image.Image) -> None:
        self._last_display_img = img
        c_w = self.canvas.winfo_width()
        c_h = self.canvas.winfo_height()

        if isinstance(img, np.ndarray):
            img_h, img_w = img.shape[:2]
        else:
            img_w, img_h = img.size

        if c_w > 10 and c_h > 10 and img_w > 0 and img_h > 0:
            scale = min(c_w / img_w, c_h / img_h)
            new_w = max(1, int(img_w * scale))
            new_h = max(1, int(img_h * scale))
            if isinstance(img, np.ndarray):
                resized = cv2.resize(
                    img, (new_w, new_h),
                    interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                )
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB) if resized.ndim == 3 and resized.shape[2] == 3 else resized
                pil_img = Image.fromarray(rgb)
            else:
                pil_img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
            pos_x = c_w // 2
            pos_y = c_h // 2
            anchor = "center"
        else:
            if isinstance(img, np.ndarray):
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 and img.shape[2] == 3 else img
                pil_img = Image.fromarray(rgb)
            else:
                pil_img = img
            pos_x = 0
            pos_y = 0
            anchor = "nw"

        self.photo_ref = ImageTk.PhotoImage(pil_img)
        self.canvas.delete("all")
        self.canvas.create_image(pos_x, pos_y, anchor=anchor, image=self.photo_ref)

    def _on_canvas_resize(self, event=None) -> None:
        if getattr(self, "_last_display_img", None) is not None and not getattr(self, "_is_closing", False):
            self.display_image(self._last_display_img)

    def _build_menu(self) -> None:
        menubar = tk.Menu(self)
        self.config(menu=menubar)
        fmenu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=fmenu)
        fmenu.add_command(label="Open Image", command=self._open_image)
        fmenu.add_command(label="Exit", command=self.on_closing)
        menubar.add_cascade(label="View", menu=tk.Menu(menubar, tearoff=0))

    def _open_image(self) -> None:
        p = filedialog.askopenfilename(title="Open Image", filetypes=[("Images", "*.jpg *.png *.tif")])
        if p:
            img = cv2.imread(p)
            if img is not None:
                display_frame, latency = self._apply_plant_ai_overlays(img)
                if latency is not None:
                    if self.plant_ai.is_available:
                        self.lbl_tpu_status.config(text=f"AI: Active ({latency:.1f} ms)", fg="#06d6a0")
                    else:
                        self.lbl_tpu_status.config(text="TPU: Disconnected", fg="#e63946")
                self.display_image(display_frame)
            else:
                self.display_image(Image.open(p))

    def report_callback_exception(self, exc, val, tb) -> None:
        if issubclass(exc, KeyboardInterrupt):
            self.on_closing()
        else:
            logger.critical("Unhandled GUI callback exception", exc_info=(exc, val, tb),
                            extra={"event": "gui.callback_failed"})
            super().report_callback_exception(exc, val, tb)

    def on_closing(self) -> None:
        if getattr(self, "_is_closing", False):
            return
        self._is_closing = True
        self._stop_repeat()

        # Cancel all pending after() jobs
        for job in (
            getattr(self, "_data_logger_job", None),
            getattr(self, "_image_logger_job", None),
            getattr(self, "_auto_ticker_job", None),
            getattr(self, "_auto_monitor_job", None),
            getattr(self, "_auto_safety_job", None),
            getattr(self, "_auto_time_job", None),
            *self._relay_timers,
            getattr(self, "_repeat_job", None),
        ):
            if job is not None:
                try:
                    self.after_cancel(job)
                except Exception:
                    pass

        logger.info("Stopping GUI and requesting all pumps off", extra={"event": "application.stopping"})
        self.stop_threads.set()
        try:
            self.send_bitmask("0" * max(1, len(self.water_vars)))
            self.send_command("h")  # direct home (reader thread already stopped)
            time.sleep(0.3)
        except Exception:
            logger.critical("Shutdown commands failed", exc_info=True, extra={"event": "shutdown.command_failed"})
        if self.ser:
            try:
                self.ser.close()
            except Exception:
                logger.exception("Cannot close serial connection", extra={"event": "serial.close_failed"})
        try:
            self.camera.stop()
        except Exception:
            logger.exception("Cannot stop camera during shutdown", extra={"event": "shutdown.camera_failed"})
        try:
            self.destroy()
        except Exception:
            logger.exception("Cannot destroy GUI during shutdown", extra={"event": "shutdown.gui_failed"})
        logger.info("GUI stopped", extra={"event": "application.stopped"})
        sys.exit(0)


if __name__ == "__main__":
    from cea_irrigation.app import main
    main()
