"""
Locations of pyabr3's resource folders (config/, protocols/, calfiles/, tdt_circuits/).

Bug: these folders were found relative to the current working directory ("config/abrs.cfg",
Path("protocols")), so pyabr3 only worked when started from the repository folder.
Fix: they are found from the location of this file, or in a build from the same place
main.set_working_directory uses. Users: pyabr_gui.py, protocol_reader.py, wave_generator.py,
read_calibration.py, calibrations.py, calibration/hardware.py, calibration/calibration_gui.py
and test_tdt.py.

Data folders (abr_data/) and output files are still relative to the working directory.
No Qt or hardware imports.
"""

import platform
import sys
from pathlib import Path


def _root() -> Path:
    if getattr(sys, "frozen", False):
        # as in main.set_working_directory: next to the program on Windows, in the app on macOS
        if platform.system() == "Windows":
            return Path(sys.executable).parent
        # getattr: _MEIPASS exists only in a build, and selfcheck reports a missing attribute
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[2]  # src/pyabr3/paths.py -> the repository


ROOT = _root()
CONFIG_DIR = ROOT / "config"
PROTOCOLS_DIR = ROOT / "protocols"
CALFILES_DIR = ROOT / "calfiles"
TDT_CIRCUITS_DIR = ROOT / "tdt_circuits"
