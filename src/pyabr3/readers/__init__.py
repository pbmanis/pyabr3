"""
Readers for ABR data, for programs that analyze the data but do not acquire it.

    pyabr3_files  data files written by pyabr3 (.p)         ABRFileReader
    abr4          text files written by MATLAB ABR4 (.txt)  ABR4Reader, read_pn_pair
    calibration   MATLAB calibration files (.cal)           get_calibration_data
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
)
from pyabr3.readers.abr4 import ABR4Reader, read_pn_pair
from pyabr3.readers.calibration import get_calibration_data, get_microphone_calibration
from pyabr3.readers.pyabr3_files import ABRFileReader

__all__ = [
    "ABR4Reader",
    "ABRFileReader",
    "abr4",
    "abr_regexs",
    "calibration",
    "filter_util",
    "get_calibration_data",
    "get_microphone_calibration",
    "parse_ages",
    "pyabr3_files",
    "read_pn_pair",
]
