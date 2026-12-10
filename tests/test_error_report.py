"""Tests for reporting errors during an acquisition (pyabr3/error_report.py, and
PyABR.report_error in pyabr_gui.py): every error from the Start or Test press until the data
are written is logged with its traceback, the acquisition stops, and the user sees one
message, which says how to fix the errors a user can fix and where the log is.

No sound is played: the presentation loop is not started.
"""

import atexit
import errno
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pyqtgraph as pg
import pytest

from pyabr3 import error_report, presenter_thread, pystim3, run_log, wave_generator
from pyabr3.error_report import FILES, HARDWARE, PROGRAM, PROTOCOL


class DaqError(Exception):  # stands for nidaqmx.errors.DaqError, without importing nidaqmx
    pass


DaqError.__module__ = "nidaqmx.errors"


@pytest.mark.parametrize(
    "exc, stage, kind",
    [
        (FileNotFoundError(errno.ENOENT, "No such file or directory", "D:/data/x"), "saving", FILES),
        (PermissionError(errno.EACCES, "Permission denied", "D:/data"), "files", FILES),
        (OSError(errno.ENOSPC, "No space left on device"), "saving", FILES),
        (OSError(errno.EINVAL, "Invalid argument", "D:/data/a:b"), "files", FILES),
        (OSError(errno.EIO, "I/O error"), "saving", PROGRAM),  # not a folder or name problem
        (pystim3.CircuitError("the flag is not reset"), "acquisition", HARDWARE),
        (DaqError("device not found"), "acquisition", HARDWARE),
        (OSError("Invalid sample rate"), "hardware", HARDWARE),  # any error while setting up
        (ValueError("Unable to connect to device"), "hardware", HARDWARE),
        (wave_generator.UnreachableLevelError("90 dB at 48 kHz"), "acquisition", PROTOCOL),
        (KeyError("dblist"), "protocol", PROTOCOL),
        (TypeError("NoneType"), "saving", PROGRAM),  # a program error, even while saving
        (ZeroDivisionError("division by zero"), "acquisition", PROGRAM),
        (RuntimeError("?"), None, PROGRAM),
    ],
)
def test_errors_are_sorted_into_what_the_user_can_fix(exc, stage, kind):
    assert error_report.classify(exc, stage) == kind


def test_the_message_says_how_to_fix_it_and_where_the_log_is():
    log = Path("C:/pyabr3/logs/pyabr3_2026-12-10_09-00-00.log")
    title, text = error_report.user_message(
        FileNotFoundError(errno.ENOENT, "No such file or directory", "D:/data"), "files", log, None
    )
    assert title == "Data could not be saved"
    assert "FileNotFoundError" in text and "(while making the data folder)" in text
    assert "Data Path" in text and str(log) in text
    assert "If this does not solve it, send the log file to the maintainer." in text

    title, text = error_report.user_message(RuntimeError("boom"), "acquisition", log, "someone@example.org")
    assert title == "Program error"
    assert "not something you did" in text and str(log) in text
    assert "send the log file to the maintainer (someone@example.org) by e-mail" in text

    _, text = error_report.user_message(RuntimeError("boom"), None, None, None)
    assert "No log file could be written" in text


# --- the presentation loop ---------------------------------------------------------------


def test_an_error_in_the_presentation_loop_stops_it_and_is_sent_to_the_gui(tmp_path):
    app = pg.mkQApp("test")
    log_file = run_log.start_logging([tmp_path])
    try:
        presenter = presenter_thread.Presenter()
        received = []
        presenter.signal_error.connect(received.append)
        presenter._waveloaded = True

        def fail():
            raise RuntimeError("the sound card went away")

        presenter.next_stimulus = fail
        loop = threading.Thread(target=presenter.run)
        loop.start()
        deadline = time.time() + 5.0
        while not received and time.time() < deadline:  # the signal is queued to this thread
            app.processEvents()
            time.sleep(0.01)
        presenter._quit = True
        loop.join(5.0)
    finally:
        run_log.stop_logging()

    assert len(received) == 1
    exc_type, exc_value, _, stage = received[0]
    assert exc_type is RuntimeError and stage == "acquisition"
    assert str(exc_value) == "the sound card went away"
    assert presenter._running is False  # stopped: no more stimuli
    text = log_file.read_text()
    assert "Presenter: error at wave 0" in text and "RuntimeError: the sound card went away" in text


# --- the window: one message, the stage of the error, and the log --------------------------


@pytest.fixture
def gui(tmp_path, monkeypatch):
    from pyabr3 import pyabr_gui

    pg.mkQApp("test")
    shown = []
    monkeypatch.setattr(
        pyabr_gui.MBox, "MessageBox", lambda message, title="", **kwargs: shown.append((title, message))
    )
    log_file = run_log.start_logging([tmp_path / "logs"])
    prog = pyabr_gui.PyABR("test")
    atexit.unregister(prog.quit)
    data = tmp_path / "data"
    data.mkdir()
    prog.get_data_paths = lambda: {"scratch": str(data)}
    prog.ptreedata.child("Data Path").setLimits(["scratch"])
    prog.ptreedata.child("Data Path").setValue("scratch")
    prog.ptreedata.child("Subject Data", "Subject ID").setValue("N999")
    prog.threadpool.start = lambda fn: None  # the presenter is not started: nothing is played
    yield SimpleNamespace(prog=prog, shown=shown, log=log_file, data=data, gui=pyabr_gui, monkeypatch=monkeypatch)
    prog.TrialTimer.stop()
    run_log.stop_logging()
    prog.win.close()


def test_a_hardware_error_while_starting_is_explained(gui):
    def no_device(**kwargs):
        raise OSError("Unable to open the RP2.1")

    gui.monkeypatch.setattr(gui.gui.pystim3, "PyStim", no_device)
    gui.prog.acquire(mode="collect")

    assert [title for title, _ in gui.shown] == ["Hardware problem"]
    assert "(while setting up the hardware)" in gui.shown[0][1] and "USB" in gui.shown[0][1]
    text = gui.log.read_text()
    assert "Error while setting up the hardware" in text and "OSError: Unable to open the RP2.1" in text


def test_a_data_folder_that_cannot_be_made_is_explained(gui, tmp_path):
    blocker = tmp_path / "a_file"
    blocker.write_text("not a folder")
    gui.prog.next_run_directory = lambda: blocker / "2026-12-10-N999_000" / "clickIO"
    gui.prog.acquire(mode="collect")

    assert [title for title, _ in gui.shown] == ["Data could not be saved"]
    assert "Data Path" in gui.shown[0][1]
    assert not gui.prog.TrialTimer.isActive()


def test_a_protocol_error_is_explained(gui):
    def bad_protocol(**kwargs):
        raise KeyError("dblist")

    gui.prog.make_and_plot = bad_protocol
    gui.prog.acquire(mode="test")

    assert [title for title, _ in gui.shown] == ["Protocol problem"]
    assert "protocol file" in gui.shown[0][1]


def test_a_program_error_asks_for_the_log_and_only_one_message_is_shown(gui):
    gui.prog.config["maintainer_email"] = "someone@example.org"

    def fail(**kwargs):
        raise RuntimeError("an unexpected fault")

    gui.prog.Presenter.setWaveforms = fail
    gui.prog.acquire(mode="collect")

    assert [title for title, _ in gui.shown] == ["Program error"]
    assert str(gui.log) in gui.shown[0][1] and "someone@example.org" in gui.shown[0][1]
    assert not gui.prog.TrialTimer.isActive()  # the acquisition was stopped

    # a second error in the same acquisition is logged, not shown
    gui.prog.report_error((RuntimeError, RuntimeError("again"), None), "acquisition")
    assert len(gui.shown) == 1
    assert "Not shown, as a message was already shown for this acquisition" in gui.log.read_text()


def test_a_failed_save_stops_and_is_explained(gui):
    gui.prog.acquire(mode="collect")
    gui.prog.TrialTimer.stop()
    run_directory = gui.prog.run_directory
    os.rename(run_directory.parent, run_directory.parent.with_name("moved"))  # e.g. a drive disconnected
    gui.prog.PS.acquisition_points = 100

    assert gui.prog.update_ABR(np.array([np.ones(100), np.ones(100)]), 0, 1) is False
    assert [title for title, _ in gui.shown] == ["Data could not be saved"]
    assert "(while saving a data file)" in gui.shown[0][1]
    assert "Error while saving a data file" in gui.log.read_text()


def test_an_error_from_the_presentation_loop_is_shown(gui):
    gui.prog.thread_error((RuntimeError, RuntimeError("the loop failed"), None, "acquisition"))
    assert [title for title, _ in gui.shown] == ["Program error"]


def test_an_uncaught_exception_anywhere_is_shown(gui):
    try:
        raise ValueError("raised in a slot")
    except ValueError:
        sys.excepthook(*sys.exc_info())
    pg.mkQApp().processEvents()  # the report is queued to the main thread

    assert [title for title, _ in gui.shown] == ["Program error"]
    assert "ValueError: raised in a slot" in gui.shown[0][1]
    assert "Uncaught exception" in gui.log.read_text()
