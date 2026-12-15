"""Tests for reading pyabr3 series (pyabr3.readers.pyabr3_series) and the protocol list
parser that replaced eval() (pyabr3.readers.pyabr3_files.parse_protocol_list).

The synthetic .p files hold constant traces, so the expected averages are exact; the
real-data tests use example subjects on the lab's data volume, and are skipped when it is
not mounted.
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

from pyabr3.readers import (
    find_runs,
    merge_series,
    parse_protocol_list,
    read_high_series,
    read_pyabr3_series,
)

DATA = Path("/Volumes/Pegasus_004/ManisLab_Data3/abr_data/Reggie_CBA_Age")
FS = 1e5
PERIOD = 0.002  # s, one response
NPTS = int(PERIOD * FS)
SUBJECT_DATA = {"Subject ID": "N999", "Age": "P30D", "Sex": "F", "Strain": "CBA", "Weight": "", "Genotype": "WT"}

# code that marks sys.modules if it is ever run
CODE = "__import__('sys').modules.setdefault('ran_protocol_code', 1)"


def _write_p(path: Path, data: np.ndarray, stimuli: dict, wave_matrix: dict | None = None) -> None:
    stimuli = {"delay": 1e-3, "interval": PERIOD, "stimulus_period": PERIOD} | stimuli
    d = {
        "calibration": None,
        "record_frequency": FS,
        "data": np.asarray(data, dtype=float),
        "protocol": {"stimuli": stimuli, "recording": {}, "protocol": {}},
        "subject_data": SUBJECT_DATA,
    }
    if wave_matrix is not None:  # the "stimuli" entry pyabr3 saves (its wave_matrix)
        d["stimuli"] = wave_matrix
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(d, fh)


def _click_run(folder: Path, dblist, nreps: int = 2, nstim: int = 3) -> None:
    """One click run: series index i is level dblist[i]; rep r holds db + (r - 1.5) * 2."""
    stimuli = {"dblist": dblist, "freqlist": [], "nreps": nreps, "nstim": nstim}
    for i, db in enumerate(parse_protocol_list(dblist)):
        for rep in range(1, nreps + 1):
            trace = np.full(NPTS * nstim + 50, db + (rep - 1.5) * 2.0)
            _write_p(folder / f"2024-11-13_click_{i:03d}_{rep:03d}.p", trace, stimuli)


def _interleaved_run(folder: Path, index: int, reps, nreps: int = 3, dblist="np.linspace(20.0, 40.0, 2)",
                     freqlist="[1000., 2000.]", offset: float = 0.0) -> None:
    """One interleaved run: response k (levels outermost) holds db + freq / 1e4 + offset + rep."""
    stimuli = {"dblist": dblist, "freqlist": freqlist, "nreps": nreps, "nstim": 1}
    pairs = [(db, fr) for db in (20.0, 40.0) for fr in (1000.0, 2000.0)]
    for rep in reps:
        trace = np.concatenate([np.full(NPTS, db + fr / 1e4 + offset + rep) for db, fr in pairs] + [np.zeros(50)])
        _write_p(folder / f"2025-03-19_interleaved_plateau_{index:03d}_{rep:03d}.p", trace, stimuli)


# parse_protocol_list


@pytest.mark.parametrize(
    "value, expected",
    [
        ("np.linspace(10.0, 90.0, 9)", [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]),
        ("np.arange(0, 10, 2.5)", [0.0, 2.5, 5.0, 7.5]),
        ("np.arange(3)", [0.0, 1.0, 2.0]),
        ("[2000., 4000.0, 8000.0, 12000.0, 16000.00, 32000, 48000]", [2000, 4000, 8000, 12000, 16000, 32000, 48000]),
        (" (1, 2) ", [1.0, 2.0]),
        ("[]", []),
        ([90, 70.0], [90.0, 70.0]),
        (np.array([1, 2]), [1.0, 2.0]),
    ],
)
def test_parse_protocol_list_accepts_lists_and_numpy_ranges(value, expected):
    assert parse_protocol_list(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        CODE,
        f"[{CODE}]",
        f"np.linspace(1, 2, {CODE})",
        f"np.arange({CODE})",
        "np.zeros(3)",
        "numpy.linspace(1, 2, 3)",
        "os.system('ls')",
        "np.linspace(1.0, 2.0, num=3)",
        "np.linspace(1, 2, True)",
        "np.arange(0, 1e9)",
        "np.linspace(1, 2, 1000000)",
        "5",
        "'abc'",
        "{'a': 1}",
        "[1, 'a']",
        "[[1, 2]]",
    ],
)
def test_parse_protocol_list_refuses_anything_else(value):
    with pytest.raises(ValueError):
        parse_protocol_list(value)
    assert "ran_protocol_code" not in sys.modules


def test_average_across_traces_does_not_run_protocol_code(tmp_path):
    folder = tmp_path / "Interleaved_plateau"
    _interleaved_run(folder, 0, [1, 2], freqlist=f"[{CODE}]")

    with pytest.raises(ValueError):
        read_pyabr3_series(folder, "2025-03-19", 0)
    assert "ran_protocol_code" not in sys.modules


# read_pyabr3_series


def test_click_series_levels_ascending_and_reps_averaged(tmp_path):
    folder = tmp_path / "Click"
    _click_run(folder, [90.0, 70.0, 50.0, 30.0])

    waves, tb, metadata = read_pyabr3_series(folder, "2024-11-13")

    assert waves.shape == (4, 1, NPTS)
    # each level's trace was the level in dB; the two reps average to it
    assert np.array_equal(waves[:, 0, :], np.repeat([[30.0], [50.0], [70.0], [90.0]], NPTS, axis=1))
    assert metadata["levels"] == [30.0, 50.0, 70.0, 90.0]
    assert metadata["frequencies"] == []
    assert metadata["stimulus"] == "click"
    assert metadata["sample_rate"] == 1e5
    assert metadata["record_frequency"] == FS
    assert metadata["subject_data"] == SUBJECT_DATA
    assert len(tb) == NPTS
    assert tb[1] - tb[0] == pytest.approx(1e-5)


def test_click_series_missing_first_rep(tmp_path):
    # bug: average_within_traces failed when repetition 1 of a level was missing
    folder = tmp_path / "Click"
    _click_run(folder, [30.0, 50.0], nreps=3)
    (folder / "2024-11-13_click_000_001.p").unlink()  # level 30: reps 2 and 3 remain

    waves, _, _ = read_pyabr3_series(folder, "2024-11-13")

    assert np.allclose(waves[0, 0], 30.0 + (2.5 - 1.5) * 2.0)
    assert np.allclose(waves[1, 0], 50.0 + (2.0 - 1.5) * 2.0)


def test_click_series_with_a_level_missing_every_rep(tmp_path):
    folder = tmp_path / "Click"
    _click_run(folder, [30.0, 50.0])
    for f in folder.glob("2024-11-13_click_001_*.p"):
        f.unlink()

    with pytest.raises(FileNotFoundError):
        read_pyabr3_series(folder, "2024-11-13")


# click timing: bug fixed in wave_generator.WaveGenerator.stimulus_starts (2026-12-15)

CLICK_DELAY = 3e-3  # s, as in clickIO.cfg
ONE_MS = int(1e-3 * FS)  # the click is 1 ms into each segment once the record is trimmed
PULSE = 20  # samples; wide enough that resampling to 100 kHz leaves the middle unchanged
CLICK_AT = ONE_MS + PULSE // 2  # middle of the click, in the averaged response
RESPONSE_AT = ONE_MS + ONE_MS // 2 + PULSE // 2  # middle of the response


def _click_timing_file(folder: Path, nstim: int, old_timing: bool, n_in_record: int, alternate: bool) -> dict:
    """One repetition of a click level: click k (polarity alternating if asked) is a pulse of
    +-1 at its start, followed 0.5 ms later by a response of 1 of either polarity. With the
    old timing click k starts at delay + (k + 1) * interval, and has no stim_starts saved.
    Only the first n_in_record clicks are written into the record. Returns the protocol."""
    starts = [CLICK_DELAY + (k + 1 if old_timing else k) * PERIOD for k in range(nstim)]
    trace = np.zeros(int((starts[n_in_record - 1] + PERIOD) * FS) + 10)
    for k, start in enumerate(starts[:n_in_record]):
        i = int(round(start * FS))
        trace[i : i + PULSE] = -1.0 if (alternate and k % 2 == 1) else 1.0
        trace[i + ONE_MS // 2 : i + ONE_MS // 2 + PULSE] = 1.0
    stimuli = {"dblist": [90.0], "freqlist": [], "nreps": 1, "nstim": nstim, "delay": CLICK_DELAY,
               "alternate": alternate}  # fmt: skip
    wave_matrix = None if old_timing else {("click", 90.0, 0): {"sound": {}, "stim_starts": starts}}
    _write_p(folder / "2024-11-13_click_000_001.p", trace, stimuli, wave_matrix)
    return {"stimuli": {"interval": PERIOD, "stimulus_period": PERIOD} | stimuli, "recording": {}}


@pytest.mark.parametrize("old_timing", [True, False])
def test_click_average_has_a_click_in_every_segment(tmp_path, old_timing):
    # bug: click k was recorded at delay + (k + 1) * interval, so the average included an
    # empty segment 0 (the click peak was (nstim - 1) / nstim of its size) and lost the last click
    from pyabr3.readers.pyabr3_files import ABRFileReader

    folder = tmp_path / "Click"
    protocol = _click_timing_file(folder, nstim=4, old_timing=old_timing, n_in_record=4, alternate=False)

    avg, tb, _ = ABRFileReader().average_within_traces(folder, 0, protocol, "2024-11-13")

    assert len(avg) == NPTS and len(tb) == NPTS
    assert avg[CLICK_AT] == pytest.approx(1.0)  # 0.75 with segment 0 empty
    assert avg[RESPONSE_AT] == pytest.approx(1.0)
    assert avg[ONE_MS // 2] == pytest.approx(0.0)


def test_click_average_old_timing_keeps_polarities_balanced(tmp_path):
    # files recorded before the fix: a record that holds only 3 of 4 clicks averages 2 of them,
    # so condensation and rarefaction are averaged equally
    from pyabr3.readers.pyabr3_files import ABRFileReader

    folder = tmp_path / "Click"
    protocol = _click_timing_file(folder, nstim=4, old_timing=True, n_in_record=3, alternate=True)

    avg, _, _ = ABRFileReader().average_within_traces(folder, 0, protocol, "2024-11-13")

    assert avg[CLICK_AT] == pytest.approx(0.0)  # +1 and -1: balanced (3 clicks would give 1/3)
    assert avg[RESPONSE_AT] == pytest.approx(1.0)


def test_stimulus_segments():
    from pyabr3.readers.pyabr3_files import stimulus_segments

    protocol = {"stimuli": {"nstim": 40, "alternate": True}}
    new = {("click", 90.0, 0): {"sound": {}, "stim_starts": [0.003]}}
    assert stimulus_segments(new, protocol, 47) == (0, 40)
    assert stimulus_segments(None, protocol, 47) == (1, 40)  # clickIO: the record holds all 40
    assert stimulus_segments({("click", 90.0, 0): {"sound": {}}}, protocol, 40) == (1, 38)  # 39 fit
    protocol["stimuli"]["alternate"] = False
    assert stimulus_segments(None, protocol, 40) == (1, 39)
    with pytest.raises(ValueError):
        stimulus_segments(None, protocol, 1)


def test_interleaved_series_shape_order_and_index(tmp_path):
    folder = tmp_path / "Interleaved_plateau"
    _interleaved_run(folder, 0, [2, 3])  # rep 1 missing, as in N019 series 000
    _interleaved_run(folder, 1, [1, 2, 3], offset=1000.0)

    for index, offset, mean_rep in ((0, 0.0, 2.5), (1, 1000.0, 2.0)):
        waves, _, metadata = read_pyabr3_series(folder, "2025-03-19", index)

        assert waves.shape == (2, 2, NPTS)
        assert metadata["levels"] == [20.0, 40.0]
        assert metadata["frequencies"] == [1000.0, 2000.0]
        assert metadata["series_index"] == index
        for i, db in enumerate((20.0, 40.0)):
            for j, fr in enumerate((1000.0, 2000.0)):
                # the resampling blends the samples next to each response boundary
                assert np.allclose(waves[i, j, 5:-5], db + fr / 1e4 + offset + mean_rep)


def test_series_from_a_find_runs_record(tmp_path):
    subject = tmp_path / "CBA_F_N999_p30_NT"
    _click_run(subject / "Click", [30.0, 50.0])
    _interleaved_run(subject / "Interleaved_plateau", 0, [1, 2])

    shapes = [read_pyabr3_series(r.folder, r.date, r.series_index)[0].shape for r in find_runs(subject)]

    assert shapes == [(2, 1, NPTS), (2, 2, NPTS)]


def test_series_index_must_fit_the_stimulus(tmp_path):
    _click_run(tmp_path / "Click", [30.0])
    _interleaved_run(tmp_path / "Interleaved_plateau", 0, [1])

    with pytest.raises(ValueError):
        read_pyabr3_series(tmp_path / "Click", "2024-11-13", 0)
    with pytest.raises(ValueError):
        read_pyabr3_series(tmp_path / "Interleaved_plateau", "2025-03-19")
    with pytest.raises(FileNotFoundError):
        read_pyabr3_series(tmp_path / "Interleaved_plateau", "2025-03-19", 4)
    with pytest.raises(FileNotFoundError):
        read_pyabr3_series(tmp_path / "Click", "2020-01-01")


@pytest.mark.skipif(not DATA.is_dir(), reason="the ABR data volume is not mounted")
@pytest.mark.parametrize(
    "folder, date, index, shape, levels",
    [
        ("CBA_M_N004_p29_NT/Click", "2024-11-15", None, (17, 1, 2500), list(np.arange(10.0, 91.0, 5.0))),
        ("CBA_F_N019_p269_NT/Interleaved_plateau", "2025-03-19", 0, (9, 7, 1500), list(np.linspace(10.0, 90.0, 9))),
        ("CBA_M_N017_p572_NT/Interleaved_plateau_High", "2024-12-10", 0, (4, 7, 1000), [60.0, 70.0, 80.0, 90.0]),
    ],
)
def test_example_series_on_the_data_volume(folder, date, index, shape, levels):
    waves, tb, metadata = read_pyabr3_series(DATA / folder, date, index)

    assert waves.shape == shape
    assert metadata["levels"] == levels
    assert metadata["sample_rate"] == 1e5
    assert len(tb) == shape[2]
    assert np.all(np.isfinite(waves))


# merging interleaved plateau runs with their Interleaved_plateau_High runs


def _ip_series(folder: Path, index: int, reps, levels, value, period: float = PERIOD, date="2025-03-19") -> None:
    """An interleaved run with frequencies 1000 and 2000 Hz; every response at a level holds value(db)."""
    freqs = [1000.0, 2000.0]
    npts = int(period * FS)
    stimuli = {"dblist": str(list(levels)), "freqlist": str(freqs), "nreps": max(reps), "nstim": 1,
               "stimulus_period": period}
    trace = np.concatenate([np.full(npts, value(db)) for db in levels for _ in freqs] + [np.zeros(50)])
    for rep in reps:
        _write_p(folder / f"{date}_interleaved_plateau_{index:03d}_{rep:03d}.p", trace, stimuli)


def test_reps_found_per_level(tmp_path):
    _click_run(tmp_path / "Click", [30.0, 50.0], nreps=3)
    (tmp_path / "Click" / "2024-11-13_click_001_002.p").unlink()  # level 50: 2 of 3
    _ip_series(tmp_path / "Interleaved_plateau", 0, [1, 2, 4], [20.0, 40.0], float)

    assert read_pyabr3_series(tmp_path / "Click", "2024-11-13")[2]["reps_found"] == [3, 2]
    assert read_pyabr3_series(tmp_path / "Interleaved_plateau", "2025-03-19", 0)[2]["reps_found"] == [3, 3]


def test_read_high_series_averages_all_high_series_weighted_by_reps(tmp_path):
    subject = tmp_path / "CBA_M_N999_p30_NT"
    _ip_series(subject / "Interleaved_plateau", 0, [1, 2], [20.0, 40.0, 60.0], float)
    _ip_series(subject / "Interleaved_plateau_High", 0, [1, 2, 3], [40.0, 60.0], lambda db: db + 3.0)
    _ip_series(subject / "Interleaved_plateau_High", 1, [1], [40.0, 60.0], lambda db: db - 9.0)
    _ip_series(subject / "Interleaved_plateau_High", 0, [1], [40.0, 60.0], lambda db: 0.0, date="2025-03-20")

    waves, _, metadata = read_high_series(subject / "Interleaved_plateau", "2025-03-19")

    assert metadata["levels"] == [40.0, 60.0]
    assert metadata["reps_found"] == [4, 4]
    assert [i for _, i in metadata["series"]] == [0, 1]
    assert np.allclose(waves[0, :, 5:-5], 40.0)  # (3 * 43 + 1 * 31) / 4
    assert read_high_series(subject / "Interleaved_plateau", "2025-03-18") is None


def _merge_case(tmp_path, high_period: float = PERIOD):
    """Main run at 20, 40, 60 dB (value db, 2 reps); High run at 40, 60, 80 dB (value db + 6, 4 reps)."""
    subject = tmp_path / "CBA_M_N999_p30_NT"
    _ip_series(subject / "Interleaved_plateau", 0, [1, 2], [20.0, 40.0, 60.0], float)
    _ip_series(subject / "Interleaved_plateau_High", 0, [1, 2, 3, 4], [40.0, 60.0, 80.0], lambda db: db + 6.0,
               period=high_period)
    main = read_pyabr3_series(subject / "Interleaved_plateau", "2025-03-19", 0)
    high = read_high_series(subject / "Interleaved_plateau", "2025-03-19")
    return subject, main, high


def test_merge_average_weights_by_reps(tmp_path):
    _, main, high = _merge_case(tmp_path)

    waves, tb, metadata = merge_series(main, high)

    assert metadata["levels"] == [20.0, 40.0, 60.0, 80.0]
    assert metadata["reps_found"] == [2, 6, 6, 4]
    assert metadata["high_merge"]["mode"] == "average"
    for i, expected in enumerate([20.0, 40.0 + 4.0, 60.0 + 4.0, 86.0]):  # overlap: (2 * db + 4 * (db + 6)) / 6
        assert np.allclose(waves[i, :, 5:-5], expected)
    assert len(tb) == waves.shape[2]


def test_merge_stitch_and_main(tmp_path):
    _, main, high = _merge_case(tmp_path)

    stitched, _, metadata = merge_series(main, high, mode="stitch", stitch_db=60.0)
    assert [float(np.median(stitched[i])) for i in range(4)] == [20.0, 40.0, 66.0, 86.0]
    assert metadata["reps_found"] == [2, 2, 4, 4]

    assert merge_series(main, high, mode="main") is main
    assert merge_series(main, None) is main


def test_merge_pads_the_shorter_window_with_nan(tmp_path):
    _, main, high = _merge_case(tmp_path, high_period=PERIOD / 2)
    npts = main[0].shape[2]

    averaged, tb, _ = merge_series(main, high)
    stitched, _, _ = merge_series(main, high, mode="stitch", stitch_db=60.0)

    assert averaged.shape[2] == npts and np.array_equal(tb, main[1])
    half = npts // 2
    assert np.allclose(averaged[1, :, half:-5], 40.0)  # past the High window: main alone
    assert np.all(np.isnan(averaged[3, :, half:]))  # 80 dB is only in the High run
    assert np.all(np.isnan(stitched[2, :, half:]))  # 60 dB from the High run


def test_merge_errors(tmp_path):
    _, main, high = _merge_case(tmp_path)
    with pytest.raises(ValueError):
        merge_series(main, high, mode="High")
    with pytest.raises(ValueError):
        merge_series(main, high, mode="stitch")
    other = (high[0], high[1], high[2] | {"frequencies": [500.0, 1000.0]})
    with pytest.raises(ValueError):
        merge_series(main, other)


# AnalyzeABR.read_and_average_abr_files uses the series reader and the merge


def test_read_and_average_uses_the_series_index_in_the_file_name(tmp_path):
    from pyabr3.analyze_abr import AnalyzeABR

    folder = tmp_path / "CBA_M_N999_p30_NT" / "Interleaved_plateau"
    _ip_series(folder, 0, [1, 2], [20.0, 40.0], float)
    _ip_series(folder, 1, [1, 2], [20.0, 40.0], lambda db: db + 100.0)

    waves, _, metadata = AnalyzeABR().read_and_average_abr_files(str(folder / "2025-03-19_interleaved_plateau_001_002.p"))

    assert np.allclose(waves[0, :, 5:-5], 120.0)
    assert metadata["stimuli"]["dblist"] == [20.0, 40.0]
    assert metadata["high_merge"] is None  # no High run


def test_read_and_average_merges_high_runs_with_a_per_subject_override(tmp_path):
    from pyabr3.analyze_abr import AnalyzeABR

    subject, _, _ = _merge_case(tmp_path)
    main_file = str(subject / "Interleaved_plateau" / "2025-03-19_interleaved_plateau_000_001.p")
    analyzer = AnalyzeABR()

    waves, _, metadata = analyzer.read_and_average_abr_files(main_file)
    assert metadata["stimuli"]["dblist"] == [20.0, 40.0, 60.0, 80.0]
    assert metadata["high_merge"]["mode"] == "average"
    assert np.allclose(waves[1, :, 5:-5], 44.0)

    analyzer.experiment = {"ABR_parameters": {subject.name: {"high_merge": "stitch", "stitch_db": 40.0}}}
    waves, _, metadata = analyzer.read_and_average_abr_files(main_file, high_merge="main")
    assert metadata["high_merge"]["mode"] == "stitch"  # the subject's entry overrides the argument
    assert np.allclose(waves[1, :, 5:-5], 46.0)

    # a file in the High folder is read on its own
    high_file = str(subject / "Interleaved_plateau_High" / "2025-03-19_interleaved_plateau_000_001.p")
    _, _, metadata = analyzer.read_and_average_abr_files(high_file)
    assert metadata["stimuli"]["dblist"] == [40.0, 60.0, 80.0] and metadata["high_merge"] is None


def test_read_and_average_applies_the_low_pass_to_interleaved_runs(tmp_path):
    # bug: only the high-pass filter was passed on for interleaved plateau runs
    from pyabr3.analyze_abr import AnalyzeABR

    folder = tmp_path / "CBA_M_N999_p30_NT" / "Interleaved_plateau"
    _ip_series(folder, 0, [1, 2], [20.0, 40.0], float)

    waves, _, _ = AnalyzeABR().read_and_average_abr_files(
        str(folder / "2025-03-19_interleaved_plateau_000_001.p"), low_pass_filter=3000.0
    )
    expected, _, _ = read_pyabr3_series(folder, "2025-03-19", 0, low_pass_filter=3000.0)
    unfiltered, _, _ = read_pyabr3_series(folder, "2025-03-19", 0)

    assert np.array_equal(waves, expected)
    assert not np.allclose(waves, unfiltered)


def test_read_abr_file_warns_for_a_delay_under_1_ms(tmp_path, capsys):
    """A protocol delay under 1 ms is reported before the read fails (the record cannot
    start 1 ms before the stimulus)."""
    from pyabr3.readers.pyabr3_files import ABRFileReader

    path = tmp_path / "2024-11-13_click_000_001.p"
    _write_p(path, np.zeros(NPTS * 3), {"delay": 0.5e-3})
    with pytest.raises(ValueError):
        ABRFileReader().read_abr_file(path)
    assert "under 1 ms" in capsys.readouterr().out
    _write_p(path, np.zeros(NPTS * 3), {"delay": 3e-3})
    ABRFileReader().read_abr_file(path)
    assert "under 1 ms" not in capsys.readouterr().out
