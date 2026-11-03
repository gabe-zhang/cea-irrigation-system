"""Launch paths and runtime roots are independent of the caller's directory."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("working_directory", ["first", "second"])
def test_runtime_paths_and_import_isolation(tmp_path, override, working_directory):
    home = tmp_path / "home"
    home.mkdir()
    cwd = tmp_path / working_directory
    cwd.mkdir()
    data = tmp_path / "custom data" if override else home / "Desktop/Data"
    env = {**os.environ, "HOME": str(home), "PYTHONPATH": str(REPO)}
    env.pop("CEA_DATA_DIR", None)
    env.pop("CEA_LOG_DIR", None)
    if override:
        env["CEA_DATA_DIR"] = str(data)
    script = '''
from pathlib import Path
from unittest.mock import patch
import sys
with patch('tkinter.Tk', side_effect=AssertionError('Tk constructed')), \\
     patch('serial.Serial', side_effect=AssertionError('Serial opened')):
    import cea_irrigation.telemetry
    import cea_irrigation.camera
    import cea_irrigation.safety_state as safety
    import cea_irrigation.logging_config as logging
    import cea_irrigation.vision.detector
    from cea_irrigation import settings
assert settings.DATA_DIR == Path(sys.argv[1])
assert safety.DEFAULT_STATE_PATH == settings.DATA_DIR / 'safety_state.json'
assert logging.DEFAULT_LOG_DIR == settings.DATA_DIR / 'logs'
assert settings.PLANT_MODEL_PATH.is_file()
assert not settings.DATA_DIR.exists()
assert not list(Path('.').iterdir())
settings.create_runtime_directories()
assert settings.AUTO_WATERING_DIR.is_dir()
'''
    result = subprocess.run([sys.executable, "-c", script, str(data)], cwd=cwd, env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("launch", ["package", "source", "psc_symlink"])
def test_launch_delegates_to_common_startup(tmp_path, launch):
    source = REPO / "cea_irrigation/ui/main_window.py"
    symlink = tmp_path / "psc_irr_gui.py"
    symlink.symlink_to(source)
    # A stub common entry point ensures launch dispatch never touches hardware.
    script = '''
import runpy
import sys
from types import ModuleType
entry = ModuleType('cea_irrigation.app')
entry.main = lambda: print('common startup')
sys.modules['cea_irrigation.app'] = entry
if sys.argv[1] == 'package':
    runpy.run_module('cea_irrigation', run_name='__main__')
else:
    runpy.run_path(sys.argv[2], run_name='__main__')
'''
    env = {**os.environ}
    env.pop("PYTHONPATH", None)
    if launch == "package":
        env["PYTHONPATH"] = str(REPO)
    target = symlink if launch == "psc_symlink" else source
    result = subprocess.run([sys.executable, "-c", script, launch, str(target)],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "common startup"


def test_log_override_wins_over_data_root(tmp_path, monkeypatch):
    from cea_irrigation import logging_config
    monkeypatch.setenv("CEA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CEA_LOG_DIR", str(tmp_path / "explicit logs"))
    logging_config.shutdown_logging()
    try:
        path = logging_config.configure_logging("gui")
        assert path == tmp_path / "explicit logs/gui.jsonl"
    finally:
        logging_config.shutdown_logging()


@pytest.mark.parametrize("launch", ["package", "source", "psc_symlink"])
def test_entrypoint_runs_real_gui_with_mocked_hardware(tmp_path, launch):
    source = REPO / "cea_irrigation/ui/main_window.py"
    symlink = tmp_path / "psc_irr_gui.py"
    symlink.symlink_to(source)
    script = '''
import runpy
import sys
from unittest.mock import MagicMock, patch
from cea_irrigation import app
from cea_irrigation.ui import main_window
camera = MagicMock()
camera.is_available = False
real_window = main_window.MainWindow
def create():
    window = real_window()
    window.auto_var.set(0)
    window.plot_var.set(1)
    window.plotter.toggle(True)
    window.update_idletasks()
    window.plotter.toggle(False)
    window.after(100, window.on_closing)
    return window
with patch.object(main_window, 'Camera', return_value=camera), \\
     patch.object(main_window, 'PlantDetector', return_value=MagicMock(is_available=False)), \\
     patch.object(real_window, '_init_serial'), \\
     patch.object(real_window, '_start_auto_ticker'), \\
     patch.object(app, 'MainWindow', side_effect=create):
    if sys.argv[1] == 'package':
        runpy.run_module('cea_irrigation', run_name='__main__')
    else:
        runpy.run_path(sys.argv[2], run_name='__main__')
'''
    data = tmp_path / "data"
    env = {**os.environ, "PYTHONPATH": str(REPO), "CEA_DATA_DIR": str(data),
           "CEA_LOG_DIR": str(data / "logs")}
    target = symlink if launch == "psc_symlink" else source
    result = subprocess.run([sys.executable, "-c", script, launch, str(target)],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    logs = (data / "logs/gui.jsonl").read_text()
    assert '"event": "gui.watchdog_started"' in logs
    assert '"event": "application.stopped"' in logs
    assert data.joinpath("telemetry").is_dir()


@pytest.mark.parametrize("failure", [KeyboardInterrupt, RuntimeError])
def test_startup_stops_watchdog_when_mainloop_exits(tmp_path, monkeypatch, failure):
    from unittest.mock import MagicMock
    from cea_irrigation import app
    window, watchdog = MagicMock(), MagicMock()
    window.mainloop.side_effect = failure()
    monkeypatch.setattr(app, "create_runtime_directories", lambda: None)
    monkeypatch.setattr(app, "configure_logging", lambda _: tmp_path / "gui.jsonl")
    monkeypatch.setattr(app, "install_exception_hooks", lambda: None)
    monkeypatch.setattr(app, "MainWindow", lambda: window)
    monkeypatch.setattr(app, "GuiWatchdog", lambda *_: watchdog)
    monkeypatch.setattr(app.signal, "signal", lambda *_: None)
    if failure is RuntimeError:
        with pytest.raises(RuntimeError):
            app.main()
    else:
        app.main()
        window.on_closing.assert_called_once()
    watchdog.stop.assert_called_once()
