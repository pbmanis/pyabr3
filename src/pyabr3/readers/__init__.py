"""
Readers for ABR data, for programs that analyze the data but do not acquire it.

Modules, and what they provide::

    pyabr3_files  data files written by pyabr3 (.p)         ABRFileReader, parse_protocol_list
    pyabr3_series one pyabr3 click or interleaved run       read_pyabr3_series,
                  and merging it with its High runs         read_high_series, merge_series
    abr4          text files written by MATLAB ABR4 (.txt)  ABR4Reader, read_pn_pair,
                  and their sample rate, from the date      abr4_sample_freq
    calibration   MATLAB calibration files (.cal)           get_calibration_data
    runs          the runs in a subject folder or run       find_runs, Run,
                  directory, or of a subject in a data path find_subject_runs
    abr_regexs, parse_ages, filter_util                     helpers used by the readers

Nothing here imports Qt, pyqtgraph, matplotlib or the acquisition hardware libraries
(tests/test_readers_import.py checks this). The analysis and plotting classes in pyabr3
(AnalyzeABR, READ_ABR4) subclass these readers.
"""

from pyabr3.readers import (
    abr4,
    abr_regexs,
    calibration,
    filter_util,
    parse_ages,
    pyabr3_files,
    pyabr3_series,
    runs,
)
from pyabr3.readers.abr4 import ABR4Reader, abr4_sample_freq, read_pn_pair
from pyabr3.readers.calibration import get_calibration_data, get_microphone_calibration
from pyabr3.readers.pyabr3_files import ABRFileReader, parse_protocol_list
from pyabr3.readers.pyabr3_series import (
    merge_series,
    read_high_series,
    read_pyabr3_series,
)
from pyabr3.readers.runs import Run, find_runs, find_subject_runs

__all__ = [
    "ABR4Reader",
    "ABRFileReader",
    "Run",
    "abr4",
    "abr4_sample_freq",
    "abr_regexs",
    "calibration",
    "filter_util",
    "find_runs",
    "find_subject_runs",
    "get_calibration_data",
    "get_microphone_calibration",
    "merge_series",
    "parse_ages",
    "parse_protocol_list",
    "pyabr3_files",
    "pyabr3_series",
    "read_high_series",
    "read_pn_pair",
    "read_pyabr3_series",
    "runs",
]
