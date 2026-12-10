"""Tests for the run log (pyabr3.run_log): one file per start, kept in logs/, recording the
start and every uncaught exception with its traceback."""

import faulthandler
import re
import sys
import threading
from types import SimpleNamespace

import pytest

from pyabr3 import run_log


@pytest.fixture
def logging_to(tmp_path):
    """Start the run log in tmp_path/logs, and stop it afterwards."""
    path = run_log.start_logging([tmp_path / "logs"])
    yield path
    run_log.stop_logging()


def _raise(exc: Exception):
    try:
        raise exc
    except type(exc) as e:
        return type(e), e, e.__traceback__


def test_a_log_file_is_made_for_each_start(tmp_path, logging_to):
    path = logging_to
    assert path.parent == tmp_path / "logs"
    assert re.fullmatch(r"pyabr3_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.log", path.name)
    assert run_log.log_path() == path
    assert run_log.start_logging([tmp_path / "other"]) == path  # already started
    text = path.read_text()
    assert "started; log file" in text and "Python" in text and "Command line" in text
    assert faulthandler.is_enabled()


def test_a_second_start_in_the_same_second_gets_its_own_file(tmp_path):
    first = run_log.start_logging([tmp_path])
    run_log.stop_logging()
    stamp = first.stem[len("pyabr3_"):]
    (tmp_path / f"pyabr3_{stamp}.log").touch()  # (it already exists; make sure)
    second = run_log._open_log_file([tmp_path], stamp)
    assert second is not None and second[0] != first
    second[1].close()


def test_an_unwritable_folder_falls_back_to_the_next(tmp_path):
    blocked = tmp_path / "not_a_folder"
    blocked.write_text("a file where the logs folder would be")
    path = run_log.start_logging([blocked / "logs", tmp_path / "fallback"])
    try:
        assert path.parent == tmp_path / "fallback"
    finally:
        run_log.stop_logging()


def test_no_writable_folder_gives_no_log(tmp_path):
    blocked = tmp_path / "not_a_folder"
    blocked.write_text("x")
    assert run_log.start_logging([blocked / "logs"]) is None
    assert run_log.log_path() is None
    run_log.stop_logging()  # nothing to stop


def test_an_uncaught_exception_is_logged_with_its_traceback(logging_to, capsys):
    sys.excepthook(*_raise(ValueError("an example failure")))

    text = logging_to.read_text()
    assert "CRITICAL" in text and "Uncaught exception" in text
    assert "Traceback" in text and "ValueError: an example failure" in text
    assert "an example failure" in capsys.readouterr().err  # still shown on the console


def test_an_uncaught_exception_in_a_thread_is_logged(logging_to):
    exc_type, exc, tb = _raise(OSError("disk full"))
    args = SimpleNamespace(exc_type=exc_type, exc_value=exc, exc_traceback=tb,
                           thread=SimpleNamespace(name="Presenter"))
    run_log._previous_thread_excepthook = None  # not pytest's, which would report it as a test failure
    run_log._thread_excepthook(args)

    text = logging_to.read_text()
    assert "Uncaught exception in thread Presenter" in text and "OSError: disk full" in text


def test_stopping_restores_the_exception_hooks(tmp_path):
    hooks = (sys.excepthook, threading.excepthook)
    run_log.start_logging([tmp_path])
    assert sys.excepthook is run_log._excepthook
    run_log.stop_logging()
    assert (sys.excepthook, threading.excepthook) == hooks
    assert "Log closed" in next(tmp_path.glob("*.log")).read_text()


@pytest.mark.parametrize(
    "config, contact",
    [({"maintainer_email": " someone@example.org "}, "someone@example.org"), ({"maintainer_email": ""}, None),
     ({}, None), (None, None)],
)
def test_maintainer_contact_from_the_configuration(config, contact):
    assert run_log.maintainer_contact(config) == contact
