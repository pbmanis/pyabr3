Analysis
========

Reading data: pyabr3.readers
----------------------------

``pyabr3.readers`` reads pyabr3 and ABR4 (MATLAB) data without Qt, pyqtgraph, matplotlib
or the acquisition hardware libraries, so analysis programs (ABRPlotting, abr_analyzer2)
can install pyabr3 and use it. ``find_runs`` lists the runs in a subject folder,
``read_pyabr3_series`` reads one pyabr3 click or interleaved plateau run, and
``read_high_series`` and ``merge_series`` combine an interleaved plateau run with its
``Interleaved_plateau_High`` runs when the data are analyzed (the files are not changed).

.. automodule:: pyabr3.readers

Sample rates
~~~~~~~~~~~~

ABR4 files do not store their sample rate. ``abr4_sample_freq`` gives it from the date of
the run:

* runs dated 1 January 2022 to 30 December 2025 (inclusive): **50 kHz**. These were
  acquired at half rate, after a change to the TDT DSP circuit, but saved as if at 100 kHz.
  This was found by the click timing survey in ABRPlotting
  (``data_quality_tests/click_timing.py``), which applies the same rule
  (``abrplotting.abr_reader.abr4_sample_freq``).
* all other runs: **100 kHz** (``acquire4.m`` interpolates the responses to 100 kHz).

The ``Run`` records from ``find_runs`` carry this rate as ``sample_rate`` for ABR4 runs.
The analysis in ``read_abr.py`` and the data viewer do not use the rule yet: ``read_abr.py``
chooses 50 or 100 kHz for clicks from the subject ID and reads tones at 100 kHz, and the
viewer's *Sample rate (Hz)* is 100 kHz unless it is changed.

pyabr3 files store their rate as ``record_frequency``. Files written from December 2024
until the acquisition was fixed (December 2026) store ``None``; they were recorded at
24414.0625 Hz, which ``read_abr_file`` assumes. This was checked on the data: the 60 Hz
mains harmonics in single traces give 24391 to 24433 Hz, and the record lengths are those
the acquisition allocates at that rate. The interleaved files of November 2024 store
97656.25 Hz, the rate they were recorded at.

.. automodule:: pyabr3.readers.runs

.. automodule:: pyabr3.readers.pyabr3_series

.. automodule:: pyabr3.readers.pyabr3_files

.. automodule:: pyabr3.readers.abr4

Reading datasets
----------------

.. automodule:: pyabr3.read_abr

Reading MATLAB (ABR4) datasets
------------------------------

.. automodule:: pyabr3.read_abr4

ABR analysis
------------

.. automodule:: pyabr3.analyze_abr

Waveform analysis
-----------------

.. automodule:: pyabr3.analyzer

Peak detection
--------------

.. automodule:: pyabr3.peakdetect

Filters
-------

.. automodule:: pyabr3.readers.filter_util

Threshold fitting
-----------------

.. automodule:: pyabr3.fit_thresholds

Plotting helpers
----------------

.. automodule:: pyabr3.plothelpers

Plotting ABRA output
--------------------

.. automodule:: pyabr3.plot_ABRA_csv

Plot ticks
----------

.. automodule:: pyabr3.talbotetalticks

Subject ages
------------

.. automodule:: pyabr3.readers.parse_ages
