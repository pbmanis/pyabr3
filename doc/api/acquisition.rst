Acquisition
===========

Program entry point
-------------------

.. automodule:: main

Main window
-----------

.. automodule:: pyabr3.pyabr_gui

Parameter tree
--------------

.. automodule:: pyabr3.build_parametertree

Protocol files
--------------

.. automodule:: pyabr3.protocol_reader

Stimulus presentation thread
----------------------------

.. automodule:: pyabr3.presenter_thread

Stimulus waveforms
------------------

.. automodule:: pyabr3.wave_generator

Sound classes
-------------

.. automodule:: pyabr3.sound

Hardware control
----------------

.. automodule:: pyabr3.pystim3

Run log and error messages
--------------------------

Each start of the program writes a log, ``logs/pyabr3_<yyyy-mm-dd>_<HH-MM-SS>.log`` next to
the program (``~/pyabr3_logs`` if that folder cannot be written); log files are never
deleted by the program. The user manual (chapter "Logs and error messages") describes the
logs and the messages for users.

* ``run_log.start_logging`` is called first in ``main.py`` (and by the stand-alone
  calibration program). It installs ``sys.excepthook`` and ``threading.excepthook``, so
  every uncaught exception is logged with its traceback, and ``faulthandler``, so a crash
  in a driver leaves a traceback in the same file.
* Modules log with ``run_log.log`` (the ``"pyabr3"`` logger): the configuration and
  hardware at startup, each acquisition and each data file written (``pyabr_gui``), and
  each calibration run and calibration file written (``calibration_gui``, ``engine``).
* From the press of *Test Acquisition* or *Start Acquisition* until the last file is
  written, an exception stops the acquisition and is reported by
  ``PyABR.report_error``: in ``acquire`` (with the step at which it happened), in the
  presentation loop (``Presenter.run``, through ``signal_error``), and in the save in
  ``update_ABR``. Uncaught exceptions elsewhere reach it through
  ``run_log.add_exception_listener``.
* ``error_report.classify`` sorts an error into the kinds a user can correct (data folder
  or disk, hardware, protocol) and program errors, and ``error_report.user_message``
  writes the message, with the log file and the optional ``maintainer_email`` of the
  configuration. ``PyABR.show_error_once`` shows only the first message of an acquisition.

.. automodule:: pyabr3.run_log

.. automodule:: pyabr3.error_report
