"""
pyabr3.readers is used by analysis programs (ABRPlotting, abr_analyzer2) that do not
install the GUI or the acquisition hardware libraries, so it must not import them.
"""

import subprocess
import sys

FORBIDDEN = ["PyQt6", "PyQt5", "PySide6", "pyqtgraph", "matplotlib", "nidaqmx", "sounddevice", "pyaudio", "tdt"]


def test_readers_import_without_gui_or_hardware(tmp_path):
    # a new interpreter, started outside the repository, so nothing is imported already
    code = (
        "import sys\n"
        "import pyabr3.readers\n"
        "from pyabr3.readers import abr4_sample_freq, find_runs, find_subject_runs\n"
        "from pyabr3.readers.runs import Run\n"
        "from pyabr3.readers import merge_series, parse_protocol_list, read_high_series, read_pyabr3_series\n"
        f"bad = sorted({{m.split('.')[0] for m in sys.modules}} & set({FORBIDDEN!r}))\n"
        "print(','.join(bad))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == ""


def test_analysis_classes_extend_the_readers():
    from pyabr3 import analyze_abr, read_abr4, read_calibration
    from pyabr3 import readers

    assert issubclass(analyze_abr.AnalyzeABR, readers.ABRFileReader)
    assert issubclass(read_abr4.READ_ABR4, readers.ABR4Reader)
    assert read_calibration.get_calibration_data is readers.get_calibration_data
