"""
Tests for the timing of free-field clicks and tone pips (wave_generator
WaveGenerator.stimulus_starts).

Bug: the starts were np.cumsum(ones(nstim) * interval) + delay, so stimulus k began at
delay + (k + 1) * interval. The analysis (pyabr3/readers/pyabr3_files.py) cuts the record
into interval segments from 1 ms before delay, so it averaged an empty segment 0 and lost
the last stimulus. The starts are now delay + k * interval, and are saved with each
stimulus as "stim_starts".

Run from the top directory of the repository:
    python -m pytest --confcutdir=tests tests/test_stimulus_timing.py
"""

import copy
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import pytest
from pyqtgraph import configfile

from pyabr3 import convert_nested_ordered_dict, read_calibration, wave_generator

CALFILE = Path(REPO, "calfiles", "frequency_MF1.cal")
SFOUT = 500000.0
CONFIG = {"click_reference_dbspl": 105.1}
GAP = 1e-3  # s; silences longer than this separate one stimulus from the next


def protocol(stimulustype="click", **stimuli):
    p = {
        "protocol": {"protocolname": "timing", "stimulustype": stimulustype},
        "stimuli": {
            "wave_duration": 0.2,
            "stimulus_duration": 1e-4 if stimulustype == "click" else 5e-3,
            "stimulus_risefall": 5e-4,
            "nstim": 6,
            "delay": 0.003,
            "interval": 25e-3,
            "nreps": 10,
            "alternate": True,
            "default_frequency": 4000.0,
            "default_spl": 80.0,
            "dblist": [80.0],
            "freqlist": [4000.0] if stimulustype == "tonepip" else [],
        },
    }
    p["stimuli"].update(stimuli)
    return p


@pytest.fixture
def caldata():
    return read_calibration.get_calibration_data(CALFILE)


def make(caldata, prot):
    wg = wave_generator.WaveGenerator(caldata=caldata)
    wg.setup(protocol=prot, frequency=SFOUT, config=copy.deepcopy(CONFIG))
    stimuli = prot["stimuli"]
    wg.make_waveforms(
        wavetype=prot["protocol"]["stimulustype"],
        dbspls=stimuli["dblist"],
        frequencies=stimuli["freqlist"] if prot["protocol"]["stimulustype"] == "tonepip" else None,
    )
    return wg


def onsets(sound: np.ndarray) -> np.ndarray:
    """Start time (s) of each stimulus in a waveform: the first sample that is not zero
    after a silence longer than GAP (tone pips cross zero within a pip)."""
    loud = np.flatnonzero(np.abs(sound) > 1e-9)
    first = np.concatenate(([True], np.diff(loud) > GAP * SFOUT))
    return loud[first] / SFOUT


@pytest.mark.parametrize("stimulustype", ["click", "tonepip"])
def test_first_stimulus_at_delay_and_one_every_interval(caldata, stimulustype):
    prot = protocol(stimulustype)
    wg = make(caldata, prot)
    stimuli = prot["stimuli"]
    expected = stimuli["delay"] + np.arange(stimuli["nstim"]) * stimuli["interval"]

    for entry in wg.wave_matrix.values():
        assert np.allclose(entry["stim_starts"], expected)
        # within a sample or two of the start: the click and the pip ramp begin near zero
        assert np.allclose(onsets(entry["sound"]), expected, atol=3 / SFOUT)


@pytest.mark.parametrize("stimulustype", ["click", "tonepip"])
def test_polarity_alternates_from_the_first_stimulus(caldata, stimulustype):
    # condensation and rarefaction must be paired from stimulus 0 for the averages to balance
    prot = protocol(stimulustype)
    wg = make(caldata, prot)
    sound = next(iter(wg.wave_matrix.values()))["sound"]
    n = int(round(prot["stimuli"]["stimulus_duration"] * SFOUT))
    shape = [sound[int(round(s * SFOUT)) : int(round(s * SFOUT)) + n] for s in onsets(sound)]

    for k in range(1, len(shape)):
        sign = -1.0 if k % 2 == 1 else 1.0
        assert np.allclose(shape[k], sign * shape[0])


def test_clickio_protocol_starts():
    # the protocol used for recordings: 40 clicks from 3 ms to 978 ms, inside the 1.2 s waveform
    prot = convert_nested_ordered_dict.convert_nested_ordered_dict(
        configfile.readConfigFile(Path(REPO, "protocols", "clickIO.cfg"))
    )
    wg = wave_generator.WaveGenerator(caldata=None)
    wg.setup(protocol=prot, frequency=SFOUT, config=copy.deepcopy(CONFIG))

    starts = wg.stimulus_starts()

    assert len(starts) == 40
    assert starts[0] == pytest.approx(0.003)
    assert starts[-1] == pytest.approx(0.003 + 39 * 0.025)
    assert starts[-1] + prot["stimuli"]["stimulus_duration"] <= prot["stimuli"]["wave_duration"]


@pytest.mark.parametrize("stimulustype", ["click", "tonepip"])
def test_last_stimulus_must_fit_in_the_waveform(caldata, stimulustype):
    # last start 0.003 + 5 * 0.025 = 0.128 s; a 0.125 s waveform cannot hold it
    prot = protocol(stimulustype, wave_duration=0.125)
    with pytest.raises(ValueError, match="does not fit"):
        make(caldata, prot)


def test_nstim_must_be_at_least_one(caldata):
    with pytest.raises(ValueError, match="nstim"):
        make(caldata, protocol("click", nstim=0))
