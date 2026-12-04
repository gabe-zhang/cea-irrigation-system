"""Reusable Tk widgets and date presentation."""

from __future__ import annotations
from datetime import date, datetime, timedelta
from math import isfinite
import tkinter as tk
from tkinter import ttk
from cea_irrigation.telemetry import telemetry_range_bounds

try:
    from tkcalendar import Calendar
except ImportError:
    Calendar = None


class WaterGauge(tk.Frame):
    """Show bucket depth as a top-down fill using two measured gaps."""

    def __init__(
        self, parent: tk.Widget, empty_gap: float | None,
        full_gap: float | None,
    ) -> None:
        background = parent.cget("bg")
        super().__init__(parent, bg=background)
        self.calibration = None
        if (
            empty_gap is not None and full_gap is not None
            and isfinite(empty_gap) and isfinite(full_gap)
            and 0 <= full_gap < empty_gap
        ):
            self.calibration = (empty_gap, full_gap)

        self._timeout_job = None
        self.gauge = tk.Canvas(
            self, width=44, height=64, bg=background, highlightthickness=0,
        )
        self.gauge.pack(side=tk.LEFT)
        self.gauge.create_rectangle(
            2, 2, 42, 62, fill="#252f3b", outline="#68798a",
        )
        self.fill = self.gauge.create_rectangle(
            4, 4, 41, 60, fill="#1268a9", width=0, state=tk.HIDDEN,
        )
        self.percentage = self.gauge.create_text(
            22, 32, fill="white", font=("Arial", 9, "bold"),
        )
        self.reading = tk.Label(
            self, fg="#343a40", bg=background, wraplength=72,
        )
        self.update_reading(None, None)

    def update_reading(
        self, gap: float | None, status: str | None,
    ) -> None:
        if self._timeout_job is not None:
            self.after_cancel(self._timeout_job)
            self._timeout_job = None
        self.gauge.itemconfigure(self.fill, state=tk.HIDDEN)
        self.gauge.itemconfigure(self.percentage, text="")

        if status != "ok" or gap is None:
            label = "Waiting for sensor"
            if status and status != "pending":
                label = (
                    "Invalid reading" if status == "ok"
                    else status.replace("_", " ").capitalize()
                )
        elif self.calibration is None:
            label = "Set empty and full gaps"
        else:
            empty, full = self.calibration
            fraction = max(0.0, min(1.0, (empty - gap) / (empty - full)))
            label = ""
            self.gauge.itemconfigure(self.percentage, text=f"{fraction:.0%}")
            if fraction > 0:
                self.gauge.coords(self.fill, 4, 4, 41, 4 + 56 * fraction)
                self.gauge.itemconfigure(self.fill, state=tk.NORMAL)
        self.reading.configure(text=label)
        if label:
            self.reading.pack(side=tk.LEFT, padx=(4, 0))
        else:
            self.reading.pack_forget()
        if status is not None:
            self._timeout_job = self.after(
                4000, self.update_reading, None, None,
            )

    def destroy(self) -> None:
        if self._timeout_job is not None:
            self.after_cancel(self._timeout_job)
        super().destroy()


def style_dropdown(widget: tk.OptionMenu, variable: tk.StringVar) -> None:
    """Decorate the selected label while leaving menu values and callbacks intact."""
    display = tk.StringVar(widget)

    def refresh(*_args):
        display.set(f"{variable.get()} ▼")

    trace = variable.trace_add("write", refresh)
    widget.configure(indicatoron=False, textvariable=display)
    # Keep the display variable alive and remove its source trace with the widget.
    widget._arrow_display = display
    widget.bind("<Destroy>", lambda event: variable.trace_remove("write", trace)
                if event.widget is widget else None, add="+")
    refresh()

##### Period range picker #####
VISIBLE_DATE_FORMAT = "%m/%d/%Y"

def visible_date(value: date | datetime) -> str:
    return value.strftime(VISIBLE_DATE_FORMAT)


def range_date_label(mode: str, now: datetime, start_date=None, end_date=None) -> str:
    if mode == "min":
        return ""
    first, last = telemetry_range_bounds(mode, now, start_date, end_date)
    if mode == "day":
        return visible_date(first)
    return f"{visible_date(first)} – {visible_date(last)}"


class DateRangePicker(tk.Toplevel):
    """One nonmodal calendar with draft dates committed only on Apply."""

    def __init__(self, master, start: date, end: date, on_apply, anchor):
        super().__init__(master)
        self.withdraw()
        self.title("Select period")
        self.resizable(False, False)
        self.on_apply = on_apply
        self.draft_start = self.draft_end = None
        self.committed_start, self.committed_end = start, end
        self.status = tk.StringVar(self, value="Choose start date")
        tk.Label(self, textvariable=self.status, font=("arial", 16, "bold"),
                 pady=8).pack(fill=tk.X)
        self.calendar = Calendar(
            self, selectmode="day", year=start.year, month=start.month, day=start.day,
            date_pattern="mm/dd/yyyy", font=("arial", 16), showweeknumbers=False,
        )
        self.calendar.pack(padx=10, pady=4)
        self.calendar.tag_config("range", background="#dce6ff", foreground="#212529")
        self.calendar.tag_config("endpoint", background="#4361ee", foreground="white")
        # tkcalendar exposes navigation widgets internally; these are the same
        # touch adjustments used by the previous calendar controls.
        style = ttk.Style(self)
        for button in (self.calendar._l_month, self.calendar._r_month,
                       self.calendar._l_year, self.calendar._r_year):
            button.configure(width=3)
            style.configure(button.cget("style"), arrowsize=24, padding=(10, 10))
            button.pack_configure(ipadx=12, ipady=10)
        self.calendar.bind("<<CalendarSelected>>", self._on_selected)
        self.calendar.bind("<<CalendarMonthChanged>>", lambda _e: self._highlight())
        buttons = tk.Frame(self)
        buttons.pack(fill=tk.X, padx=10, pady=10)
        self.apply_button = tk.Button(
            buttons, text="Apply", state=tk.DISABLED, command=self.apply,
            font=("arial", 16, "bold"), padx=18, pady=10,
        )
        self.apply_button.pack(side=tk.RIGHT)
        tk.Button(buttons, text="Cancel", command=self.destroy,
                  font=("arial", 16), padx=18, pady=10).pack(side=tk.LEFT)
        self.bind("<Escape>", lambda _e: self.destroy())
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.calendar.selection_clear()
        self._highlight()
        self.update_idletasks()
        parent = getattr(getattr(master, "plotter", None), "window", None)
        if parent is None or not parent.winfo_exists():
            parent = master
        if parent.winfo_viewable():
            self.transient(parent)
        width, height = self.winfo_reqwidth(), self.winfo_reqheight()
        left, top = max(0, master.winfo_rootx()), max(0, master.winfo_rooty())
        right = min(self.winfo_screenwidth(), master.winfo_rootx() + master.winfo_width())
        bottom = min(self.winfo_screenheight(), master.winfo_rooty() + master.winfo_height())
        x = max(left, min(anchor.winfo_rootx(), right - width))
        y = max(top, min(anchor.winfo_rooty() + anchor.winfo_height(), bottom - height))
        self.geometry(f"+{x}+{y}")
        self.deiconify()
        self.lift()
        self.focus_set()

    def _on_selected(self, _event=None):
        selected = self.calendar.selection_get()
        if selected is not None:
            self.select_date(selected)

    def select_date(self, selected: date):
        if self.draft_start is None or self.draft_end is not None:
            self.draft_start, self.draft_end = selected, None
            self.status.set(f"Start: {visible_date(selected)} · Choose end date")
            self.apply_button.configure(state=tk.DISABLED)
        else:
            self.draft_start, self.draft_end = sorted((self.draft_start, selected))
            self.status.set(f"{visible_date(self.draft_start)} – {visible_date(self.draft_end)}")
            self.apply_button.configure(state=tk.NORMAL)
        self.calendar.selection_clear()
        self._highlight()

    def _highlight(self):
        self.calendar.calevent_remove("all")
        first = self.draft_start or self.committed_start
        last = (self.draft_end or first) if self.draft_start else self.committed_end
        # Only tag the displayed month and neighboring days, so even a range
        # spanning many years takes a bounded amount of work on the Tk thread.
        month, year = self.calendar.get_displayed_month()
        month_start = date(year, month, 1)
        next_month = (month_start + timedelta(days=32)).replace(day=1)
        current = max(first, month_start - timedelta(days=7))
        stop = min(last, next_month + timedelta(days=7))
        while current <= stop:
            tag = "endpoint" if current in (first, last) else "range"
            self.calendar.calevent_create(current, "", tags=[tag])
            current += timedelta(days=1)

    def apply(self):
        if self.draft_start is None or self.draft_end is None:
            return
        self.on_apply(self.draft_start, self.draft_end)
        self.destroy()

##########
