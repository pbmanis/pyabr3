"""
The run log: one file for each start of the program, kept so that problems on the rig can
be found later, remotely.

    <program folder>/logs/pyabr3_<yyyy-mm-dd>_<HH-MM-SS>.log

The program folder is pyabr3.paths.ROOT (the repository, or the folder of PyABR3.exe in a
Windows build). If logs/ cannot be created or written there (e.g. inside the macOS app),
~/pyabr3_logs is used instead. The program never deletes log files.

Added 2026-12-10, after a session on the rig in which neither data nor calibrations were
saved, and nothing showed why. The log records the start (version, platform, configuration,
hardware), and every uncaught exception in any thread with its traceback; faulthandler
writes to the same file, so a crash inside a driver (TDT, NI) also leaves a traceback.
Acquisitions, saved files and calibration files are logged by the modules that make them,
with logging.getLogger("pyabr3").

No Qt imports: the error dialogs are made in the GUI.
"""

import datetime
import faulthandler
import logging
import os
import platform
import sys
import threading
from pathlib import Path
from typing import TextIO

from pyabr3.version import get_version_string
from pyabr3.paths import ROOT

LOGGER_NAME = "pyabr3"
LOG_FORMAT = "%(asctime)s %(levelname)-8s [%(threadName)s] %(message)s"
log = logging.getLogger(LOGGER_NAME)

_log_path: Path | None = None
_handler: logging.Handler | None = None
_fault_file: TextIO | None = None
_previous_excepthook = None
_previous_thread_excepthook = None
_faulthandler_was_enabled = False
_listeners: list = []


def log_directories() -> list[Path]:
    """Where the log may be written, in order of preference."""
    return [ROOT / "logs", Path.home() / "pyabr3_logs"]


def is_started() -> bool:
    """True between start_logging and stop_logging."""
    return _handler is not None


def log_path() -> Path | None:
    """The log file of this run, or None if logging has not started (or no folder could be written)."""
    return _log_path


def maintainer_contact(config) -> str | None:
    """The maintainer's e-mail address, from the optional "maintainer_email" entry of the
    configuration; None if it has none."""
    try:
        contact = config.get("maintainer_email")
    except AttributeError:
        return None
    if contact is None or not str(contact).strip():
        return None
    return str(contact).strip()


def _open_log_file(directories: list[Path], stamp: str) -> tuple[Path, logging.FileHandler] | None:
    for directory in directories:
        directory = Path(directory).absolute()  # the path is shown to the user
        try:
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"pyabr3_{stamp}.log"
            n = 1
            while path.exists():  # two starts within one second
                path = directory / f"pyabr3_{stamp}_{n}.log"
                n += 1
            return path, logging.FileHandler(path, encoding="utf-8")
        except OSError as e:
            print(f"run_log: cannot write a log in {directory!s}: {e!s}", file=sys.stderr)
    return None


def add_exception_listener(listener):
    """Call listener(exc_type, exc_value, exc_traceback, thread_name) after each uncaught
    exception has been logged (pyabr_gui uses this to tell the user). thread_name is None for
    the main thread. A listener's own errors are logged and ignored."""
    if listener not in _listeners:
        _listeners.append(listener)


def remove_exception_listener(listener):
    if listener in _listeners:
        _listeners.remove(listener)


def _notify(exc_type, exc_value, exc_traceback, thread_name):
    for listener in list(_listeners):  # noqa: PERF101 (a listener may remove itself)
        try:
            listener(exc_type, exc_value, exc_traceback, thread_name)
        except Exception:
            log.exception("An exception listener failed")


def _excepthook(exc_type, exc_value, exc_traceback):
    log.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))
    if _previous_excepthook is not None:
        _previous_excepthook(exc_type, exc_value, exc_traceback)
    _notify(exc_type, exc_value, exc_traceback, None)


def _thread_excepthook(args):
    if args.exc_type is SystemExit:
        return
    name = args.thread.name if args.thread is not None else "unknown"
    log.critical(
        f"Uncaught exception in thread {name}",
        exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
    )
    if _previous_thread_excepthook is not None:
        _previous_thread_excepthook(args)
    _notify(args.exc_type, args.exc_value, args.exc_traceback, name)


def start_logging(directories: list[Path] | None = None) -> Path | None:
    """Start the run log (once; later calls return the same file).

    Parameters
    ----------
    directories : list[Path] | None
        folders to try, in order; None for log_directories()

    Returns
    -------
    Path | None
        the log file, or None if no folder could be written: the log then goes to the
        console, and uncaught exceptions are still reported to the listeners
    """
    global _log_path, _handler, _fault_file, _previous_excepthook, _previous_thread_excepthook
    global _faulthandler_was_enabled
    if _handler is not None:
        return _log_path
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    opened = _open_log_file(directories if directories is not None else log_directories(), stamp)
    if opened is not None:
        _log_path, _handler = opened  # a FileHandler writes each entry to the disk at once
    else:
        _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter(LOG_FORMAT))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)

    if _log_path is not None:  # a crash in compiled code (a driver) writes its traceback here
        _faulthandler_was_enabled = faulthandler.is_enabled()
        _fault_file = open(_log_path, "a", encoding="utf-8")  # noqa: SIM115 (open until stop_logging)
        faulthandler.enable(file=_fault_file, all_threads=True)
    _previous_excepthook, sys.excepthook = sys.excepthook, _excepthook
    _previous_thread_excepthook, threading.excepthook = threading.excepthook, _thread_excepthook

    log.info(f"pyabr3 {get_version_string()} started; log file {_log_path!s}")
    log.info(f"Python {sys.version.split()[0]} on {platform.platform()}; executable {sys.executable}")
    log.info(f"Command line: {sys.argv!r}; working folder {os.getcwd()}; program folder {ROOT!s}")
    log.info(f"Built program (frozen): {getattr(sys, 'frozen', False)}")
    return _log_path


def stop_logging():
    """Stop the run log and restore the exception hooks (for tests, and the end of the program)."""
    global _log_path, _handler, _fault_file, _previous_excepthook, _previous_thread_excepthook
    if _handler is None:
        return
    log.info("Log closed")
    if _previous_excepthook is not None:
        sys.excepthook = _previous_excepthook
    if _previous_thread_excepthook is not None:
        threading.excepthook = _previous_thread_excepthook
    if _fault_file is not None:
        faulthandler.disable()
        if _faulthandler_was_enabled:  # e.g. by pytest
            faulthandler.enable()
        _fault_file.close()
    log.removeHandler(_handler)
    _handler.close()
    _log_path = _handler = _fault_file = None
    _previous_excepthook = _previous_thread_excepthook = None
    _listeners.clear()  # the listeners belong to this run
