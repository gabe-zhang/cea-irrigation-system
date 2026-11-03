"""Application startup, logging, signals, and watchdog ownership."""

import signal
from cea_irrigation.settings import create_runtime_directories
from cea_irrigation.logging_config import configure_logging, install_exception_hooks, DEFAULT_LOG_DIR
from cea_irrigation.gui_watchdog import GuiWatchdog
from cea_irrigation.ui.main_window import MainWindow
from pathlib import Path
import os


def main() -> None:
    create_runtime_directories()
    log_path = configure_logging("gui")
    install_exception_hooks()
    app = MainWindow()
    watchdog_dir = log_path.parent if log_path else Path(os.environ.get("CEA_LOG_DIR", DEFAULT_LOG_DIR)).expanduser()
    watchdog = GuiWatchdog(app, watchdog_dir)
    watchdog.start()
    signal.signal(signal.SIGINT, lambda sig, frame: app.on_closing())
    signal.signal(signal.SIGTERM, lambda sig, frame: app.on_closing())
    try:
        app.mainloop()
    except KeyboardInterrupt:
        app.on_closing()
    finally:
        watchdog.stop()
