"""Live and historical telemetry plotting."""

from __future__ import annotations
from datetime import datetime, timedelta
import time
import tkinter as tk
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.animation as animation
import matplotlib.dates as mdates
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np
from cea_irrigation.settings import TELEMETRY_DIR
from cea_irrigation.settings import AUTO_START_MOISTURE_PCT, AUTO_STOP_MOISTURE_PCT
from cea_irrigation.telemetry import read_historical_telemetry, telemetry_range_bounds
from cea_irrigation.ui.widgets import range_date_label

# Plot styling
AIR_TEMP_COLOR = "#d62728"
HUMIDITY_COLOR = "#00838f"
LIGHT_COLOR = "#FFD700"
DARK_YELLOW = "#B8860B"
LIGHT_AXIS_MAX_LUX = 4000
OUTPUT_FONT = ("arial", 28, "bold")
SENSOR_DOTS = {"marker": "o", "linestyle": "None", "markersize": 4}

def legend_strokes(artists):
    """Keep legend samples readable independently of sensor dot sizes."""
    return [Line2D([], [], color=a.get_color(), label=a.get_label(),
                   linestyle="-", marker="None", linewidth=3) for a in artists]


class TelemetryPlotWindow:
    """Dynamic Matplotlib window displaying 60s live or historical telemetry."""

    def __init__(
        self,
        master: tk.Tk,
        get_telemetry_fn,
        range_var: tk.StringVar | None = None,
        setpoint_var: tk.DoubleVar | None = None,
        stop_setpoint_var: tk.DoubleVar | None = None,
        start_date_var=None,
        end_date_var=None,
    ) -> None:
        self.master = master
        self.get_telemetry = get_telemetry_fn
        self.range_var = range_var or tk.StringVar(value="min")
        self.setpoint_var = setpoint_var or getattr(master, "auto_start_moisture_pct", None)
        self.stop_setpoint_var = stop_setpoint_var or getattr(master, "soil_water_stop_setpoint", None)
        self.start_date_var = start_date_var  # callables returning dates for period mode
        self.end_date_var = end_date_var
        self.window: tk.Toplevel | None = None
        self.canvas_widget: FigureCanvasTkAgg | None = None
        self.ani: animation.FuncAnimation | None = None
        self.max_ch = 4
        self.colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]
        self.xdata: list[float] = []
        self.ydata_moist: list[list[float]] = [[] for _ in range(self.max_ch)]
        self.ydata_soil_temp: list[float] = []
        self.ydata_temp: list[float] = []
        self.ydata_rh: list[float] = []
        self.ydata_light: list[float] = []

        self.fig = Figure(figsize=(15.0, 10.5), dpi=100)
        self.lines_moist = []
        self.line_setpoint = None
        self.line_stop = None
        self.line_temp = None
        self.line_soil_temp = None
        self.line_rh = None
        self.line_light = None
        self.ax_moist = None
        self.ax_vol = None
        self.ax_temp = None
        self.ax_light = None

        self._init_live_figure()
        self._trace_id = self.range_var.trace_add("write", self._on_range_changed)
        self._sp_trace_id = None
        self._stop_sp_trace_id = None
        if self.setpoint_var:
            self._sp_trace_id = self.setpoint_var.trace_add("write", self._on_setpoint_changed)
        if self.stop_setpoint_var:
            self._stop_sp_trace_id = self.stop_setpoint_var.trace_add("write", self._on_stop_setpoint_changed)

    def _on_setpoint_changed(self, *args) -> None:
        self._update_threshold_line(self.setpoint_var, self.line_setpoint)

    def _on_stop_setpoint_changed(self, *args) -> None:
        self._update_threshold_line(self.stop_setpoint_var, self.line_stop)

    def _update_threshold_line(self, variable, line) -> None:
        """Refresh one live threshold or redraw the selected historical range."""
        if self.window and tk.Toplevel.winfo_exists(self.window):
            mode = self.range_var.get().strip().lower()
            if mode == "min":
                try:
                    value = float(variable.get())
                    if line:
                        line.set_ydata([value, value])
                    if self.canvas_widget:
                        self.canvas_widget.draw_idle()
                except Exception:
                    pass
            else:
                self._render_current_mode()

    def _plot_environment(self, x, air_temp, soil_temp, rh, light, tick_size, dot_style=None):
        """Use the same sampled-sensor styling and axes in every plot mode."""
        self.ax_temp = self.fig.add_subplot(2, 1, 1)
        self.ax_light = self.ax_temp.twinx()
        artists = []
        for axis, values, color, label in (
            (self.ax_temp, air_temp, AIR_TEMP_COLOR, "Air temp, °C"),
            (self.ax_temp, soil_temp, DARK_YELLOW, "Soil temp, °C"),
            (self.ax_temp, rh, HUMIDITY_COLOR, "RH, %"),
            (self.ax_light, light, LIGHT_COLOR, "Light, Lux"),
        ):
            y = [v if v is not None else np.nan for v in values]
            (artist,) = axis.plot(x, y, color=color, label=label,
                                  **(dot_style if dot_style is not None else SENSOR_DOTS))
            artists.append(artist)
        self.line_temp, self.line_soil_temp, self.line_rh, self.line_light = artists
        self.ax_temp.set_ylim(0, 100)
        self.ax_temp.set_ylabel("Air T/RH, °C/%", fontsize=20, fontweight="bold")
        self.ax_temp.tick_params(axis="both", labelsize=tick_size)
        self.ax_temp.grid(True, linestyle="--", alpha=0.6, linewidth=1.5)
        self.ax_light.set_ylim(0, LIGHT_AXIS_MAX_LUX)
        self.ax_light.set_ylabel("Light, Lux", fontsize=20, fontweight="bold", color=LIGHT_COLOR)
        self.ax_light.tick_params(axis="y", labelcolor=LIGHT_COLOR, labelsize=tick_size)
        self.ax_temp.legend(
            legend_strokes(artists), [a.get_label() for a in artists], loc="lower right",
            fontsize=18, ncol=2, framealpha=0.92, handlelength=2,
        )

    def _init_live_figure(self) -> None:
        self.fig.clf()
        self.fig.suptitle("Environmental Telemetry and Soil Moisture (Last 60 sec)", fontsize=24, fontweight="bold")

        self.ax_vol = None
        self._plot_environment([], [], [], [], [], tick_size=18)
        self.ax_temp.set_xlim(0, 60)
        self.ax_temp.set_xticks([0, 10, 20, 30, 40, 50, 60])

        # Bottom Plot: Soil Moisture (0-100%)
        self.ax_moist = self.fig.add_subplot(2, 1, 2, sharex=self.ax_temp)
        self.lines_moist = []
        for i, c in enumerate(self.colors):
            (line,) = self.ax_moist.plot([], [], color=c, label=f"S{i+1}", **SENSOR_DOTS)
            self.lines_moist.append(line)

        sp = float(self.setpoint_var.get()) if self.setpoint_var else AUTO_START_MOISTURE_PCT
        ssp = float(self.stop_setpoint_var.get()) if self.stop_setpoint_var else AUTO_STOP_MOISTURE_PCT
        self.line_setpoint = self.ax_moist.axhline(
            sp, color="#e63946", linestyle="--", linewidth=2.5
        )
        self.line_stop = self.ax_moist.axhline(
            ssp, color="#2ecc71", linestyle="--", linewidth=2.5
        )

        self.ax_moist.set_ylim(0, 100)
        self.ax_moist.set_xlim(0, 60)
        self.ax_moist.set_xticks([0, 10, 20, 30, 40, 50, 60])
        self.ax_moist.set_xlabel("Time, sec", fontsize=20, fontweight="bold")
        self.ax_moist.set_ylabel("Soil moisture, %", fontsize=20, fontweight="bold")
        self.ax_moist.tick_params(axis="both", labelsize=18)
        self.ax_moist.grid(True, linestyle="--", alpha=0.6, linewidth=1.5)
        self.ax_moist.legend(handles=legend_strokes(self.lines_moist), loc="lower right",
                             fontsize=18, ncol=4, framealpha=0.92, handlelength=2)

        self.fig.tight_layout(rect=[0.02, 0.04, 0.98, 0.95])
        self.fig.subplots_adjust(hspace=0.35)

    def _render_historical_figure(self, mode: str) -> None:
        self.fig.clf()
        self.ax_temp = self.ax_light = self.ax_moist = self.ax_vol = None
        self.line_temp = self.line_soil_temp = self.line_rh = self.line_light = None
        self.line_setpoint = self.line_stop = None
        self.lines_moist = []

        # Custom dates apply only to period mode.
        start_date = None
        end_date = None
        if mode == "period":
            try:
                start_date = self.start_date_var() if callable(self.start_date_var) else None
            except Exception:
                start_date = None
            try:
                end_date = self.end_date_var() if callable(self.end_date_var) else None
            except Exception:
                end_date = None

        now = datetime.now()
        if hasattr(self.master, "_refresh_range_summary"):
            self.master._refresh_range_summary(now)
        hist = read_historical_telemetry(TELEMETRY_DIR, mode, now=now,
                                         start_date=start_date, end_date=end_date)
        ts = hist["timestamps"]

        first, last = telemetry_range_bounds(mode, now, start_date, end_date)
        start_date, end_date = first.date(), last.date()
        title_range = range_date_label(mode, now, start_date, end_date)
        plot_title = f"Environmental Telemetry and Soil Moisture\n({mode.capitalize()} \u2014 {title_range})"

        if not ts:
            ax = self.fig.add_subplot(1, 1, 1)
            ax.text(
                0.5, 0.5,
                f"No historical telemetry records found for range: '{mode}'.\nLogs are saved to {TELEMETRY_DIR}/",
                ha="center", va="center", fontsize=20, color="#6c757d", fontweight="bold"
            )
            ax.axis("off")
            self.fig.suptitle(plot_title, fontsize=20, fontweight="bold")
            self.fig.tight_layout(rect=[0.02, 0.04, 0.98, 0.89])
            return

        self.fig.suptitle(plot_title, fontsize=20, fontweight="bold")

        # Shrink dots as the displayed span grows, including custom periods.
        span_days = max(1.0, (last - first).total_seconds() / 86400)
        dot_style = {**SENSOR_DOTS, "markersize": max(0.65, 2.0 / span_days ** 0.25)}
        self._plot_environment(
            ts, hist["air_temp"], hist["soil_temp"], hist["humidity"],
            hist["light"], tick_size=16, dot_style=dot_style,
        )
        ax_temp = self.ax_temp

        # Bottom Plot: Soil Moisture (0-100%) & Secondary Water Volume Axis (mL)
        ax_moist = self.fig.add_subplot(2, 1, 2, sharex=ax_temp)
        ax_vol = ax_moist.twinx()
        self.ax_moist, self.ax_vol = ax_moist, ax_vol
        self.lines_moist = []

        for i, c in enumerate(self.colors):
            y_vals = [v if v is not None else np.nan for v in hist["moisture"][i]]
            (line,) = ax_moist.plot(ts, y_vals, color=c, label=f"S{i+1}", **dot_style)
            self.lines_moist.append(line)

        sp = float(self.setpoint_var.get()) if self.setpoint_var else AUTO_START_MOISTURE_PCT
        ssp = float(self.stop_setpoint_var.get()) if self.stop_setpoint_var else AUTO_STOP_MOISTURE_PCT
        self.line_setpoint = ax_moist.axhline(sp, color="#e63946", linestyle="--", linewidth=2.2)
        self.line_stop = ax_moist.axhline(ssp, color="#2ecc71", linestyle="--", linewidth=2.2)

        ax_moist.set_ylim(0, 100)
        ax_moist.set_ylabel("Soil moisture, %", fontsize=20, fontweight="bold")
        ax_moist.tick_params(axis="both", labelsize=16)
        ax_moist.grid(True, linestyle="--", alpha=0.6, linewidth=1.5)

        # Offset each pump's bar so simultaneous runs remain distinguishable.
        pump_events = hist.get("pump_events", [])
        if mode in ("day", "period"):
            base_w = timedelta(minutes=10)
            offsets = [timedelta(minutes=m) for m in (-15, -5, 5, 15)]
        elif mode == "week":
            base_w = timedelta(hours=1)
            offsets = [timedelta(minutes=m) for m in (-90, -30, 30, 90)]
        else:
            base_w = timedelta(hours=4)
            offsets = [timedelta(hours=h) for h in (-6, -2, 2, 6)]

        for ev in pump_events:
            p_idx = ev["pump"]
            vol_l = ev["volume"]
            vol_ml = vol_l * 1000.0
            ev_ts = ev["timestamp"]  # pump START time (from run["start"])
            if vol_ml > 0:
                ax_vol.bar(
                    ev_ts + offsets[p_idx],
                    vol_ml,
                    width=base_w,
                    color=self.colors[p_idx],
                    alpha=0.45,
                    edgecolor=self.colors[p_idx],
                    linewidth=1.5,
                )

        ax_vol.set_ylabel("Water per plant, mL", fontsize=20, fontweight="bold", color="#0288d1")
        ax_vol.tick_params(axis="y", labelcolor="#0288d1", labelsize=16)
        ax_vol.grid(False)
        max_plant_ml = max((ev["volume"] * 1000.0 for ev in pump_events), default=0.0)
        ax_vol.set_ylim(0, 250 if max_plant_ml > 100 else 100)

        # X-axis range and formatter
        ax_moist.set_xlim(first, last)
        if mode == "day" or (mode == "period" and start_date == end_date):
            ax_moist.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 4)))
            ax_moist.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            xlabel = "Time"
        else:
            span_days = (end_date - start_date).days + 1 if mode == "period" else (7 if mode == "week" else 30)
            tick_interval = max(1, (span_days + 6) // 7)
            # Date labels always mark midnight, including rolling ranges.
            # Start at the first midnight inside the range to preserve its limits.
            first_tick = datetime.combine(first.date(), datetime.min.time())
            if first_tick < first:
                first_tick += timedelta(days=1)
            ax_moist.set_xticks([
                first_tick + timedelta(days=offset)
                for offset in range(0, (last - first_tick).days + 1, tick_interval)
            ])
            ax_moist.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
            xlabel = "Date"
        ax_moist.set_xlabel(xlabel, fontsize=18, fontweight="bold")

        ax_moist.legend(
            handles=legend_strokes(self.lines_moist), handlelength=2,
            loc="lower right",
            fontsize=18,
            ncol=4,
            framealpha=0.92,
        )

        self.fig.tight_layout(rect=[0.02, 0.04, 0.98, 0.89])
        self.fig.subplots_adjust(hspace=0.35)

    def _render_current_mode(self) -> None:
        mode = self.range_var.get().strip().lower()
        if mode == "min":
            self.xdata.clear()
            for y_m in self.ydata_moist:
                y_m.clear()
            self.ydata_soil_temp.clear()
            self.ydata_temp.clear()
            self.ydata_rh.clear()
            self.ydata_light.clear()

            self._init_live_figure()
            if self.ani and self.ani.event_source:
                self.ani.event_source.stop()
            self.ani = animation.FuncAnimation(
                self.fig, self._update, self._gen, interval=500, cache_frame_data=False
            )
            if self.canvas_widget:
                # Start the animation before a close or range change can discard it.
                self.canvas_widget.draw()
            if self.window:
                self.window.title("Environmental Telemetry & Soil Moisture (Last 60s)")
        else:
            if self.ani and self.ani.event_source:
                self.ani.event_source.stop()
            self.ani = None

            self._render_historical_figure(mode)
            if self.canvas_widget:
                self.canvas_widget.draw_idle()
            if self.window:
                self.window.title(f"Historical Telemetry ({mode.capitalize()})")

    def _on_range_changed(self, *args) -> None:
        if self.window and tk.Toplevel.winfo_exists(self.window):
            self._render_current_mode()

    def _update(self, data: tuple):
        light = data[5] if len(data) >= 6 else None
        if len(data) >= 5:
            x, moistures, soil_temp, temp, rh = data[:5]
        elif len(data) == 4:
            x, moistures, temp, rh = data
            soil_temp = None
        else:
            x, moistures = data[0], data[1]
            soil_temp, temp, rh = None, None, None
        if not self.xdata or x < self.xdata[-1] or x == 0:
            self.xdata = [x]
            self.ydata_moist = [
                [m if m is not None else np.nan]
                for m in (moistures[:self.max_ch] + [None] * max(0, self.max_ch - len(moistures)))
            ]
            self.ydata_soil_temp = [soil_temp if soil_temp is not None else np.nan]
            self.ydata_temp = [temp if temp is not None else np.nan]
            self.ydata_rh = [rh if rh is not None else np.nan]
            self.ydata_light = [light if light is not None else np.nan]
        else:
            self.xdata.append(x)
            for i in range(self.max_ch):
                m = moistures[i] if i < len(moistures) else None
                self.ydata_moist[i].append(m if m is not None else np.nan)
            self.ydata_soil_temp.append(soil_temp if soil_temp is not None else np.nan)
            self.ydata_temp.append(temp if temp is not None else np.nan)
            self.ydata_rh.append(rh if rh is not None else np.nan)
            self.ydata_light.append(light if light is not None else np.nan)

        for i in range(self.max_ch):
            if i < len(self.lines_moist):
                self.lines_moist[i].set_data(self.xdata, self.ydata_moist[i])

        if self.line_temp:
            self.line_temp.set_data(self.xdata, self.ydata_temp)
        if self.line_soil_temp:
            self.line_soil_temp.set_data(self.xdata, self.ydata_soil_temp)
        if self.line_rh:
            self.line_rh.set_data(self.xdata, self.ydata_rh)
        if self.line_light:
            self.line_light.set_data(self.xdata, self.ydata_light)

        return tuple(self.lines_moist) + (self.line_temp, self.line_soil_temp, self.line_rh, self.line_light)

    def _gen(self):
        t0 = time.time()
        while True:
            elapsed = time.time() - t0
            if elapsed >= 60.0:
                t0, elapsed = time.time(), 0.0

            raw_data = self.get_telemetry()
            if isinstance(raw_data, dict):
                moistures = raw_data.get("moisture_pct", [])
                soil_temp = raw_data.get("soil_temp")
                temp = raw_data.get("temp")
                rh = raw_data.get("humidity")
                light = raw_data.get("light")
            elif isinstance(raw_data, (list, tuple)):
                moistures = list(raw_data)
                soil_temp, temp, rh = None, None, None
                light = None
            else:
                moistures, soil_temp, temp, rh = [], None, None, None
                light = None

            yield round(elapsed, 1), moistures, soil_temp, temp, rh, light
            time.sleep(0.5)

    def toggle(self, show: bool, on_close=None) -> None:
        if show:
            if self.window is None or not tk.Toplevel.winfo_exists(self.window):
                self.window = tk.Toplevel(self.master)
                scr_w = self.master.winfo_screenwidth()
                scr_h = getattr(self.master, "scr_h", self.master.winfo_screenheight() - 75)
                margin_w = getattr(self.master, "margin_w", max(380, int(scr_w / 4.0)))

                # Expose right control panel (width margin_w) and keep plot window docked to the left
                win_w = max(600, scr_w - margin_w - 6)
                win_h = max(600, scr_h)
                pos_x = 0
                pos_y = 0

                self.window.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
                if self.master.winfo_viewable():
                    # A transient stays above its parent while the control panel
                    # can still show its menus and calendar popups.
                    self.window.transient(self.master)
                self.window.protocol("WM_DELETE_WINDOW", lambda: (self.toggle(False), on_close and on_close()))
                self.fig.set_size_inches(win_w / self.fig.dpi, win_h / self.fig.dpi)
                self.canvas_widget = FigureCanvasTkAgg(self.fig, master=self.window)
                self.canvas_widget.get_tk_widget().pack(fill=tk.BOTH, expand=True)
                self._render_current_mode()
            else:
                self.window.deiconify()
                if self.master.winfo_viewable():
                    self.window.transient(self.master)
                self.window.lift()
        elif self.window and tk.Toplevel.winfo_exists(self.window):
            if self.ani and self.ani.event_source:
                self.ani.event_source.stop()
            self.window.destroy()
            self.window, self.ani, self.canvas_widget = None, None, None
