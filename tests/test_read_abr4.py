"""Tests for reading ABR4 click files with ``ABR4Reader.get_clicks`` (pyabr3.readers.abr4).

Ported from abr_analyzer2/tests/tools/test_read_abr4.py with its fixes (see the get_clicks
docstring).

The synthetic files mimic ABR4 output: one column per stimulus level, tab
separated, ``\\r`` line terminators, and a short final row so that the last
sample of some columns is read as NaN.
"""

from pathlib import Path

import numpy as np
import pytest

from pyabr3.readers import read_pn_pair
from pyabr3.readers.abr4 import ABR4Reader

LEVELS: list[float] = [20.0, 40.0, 60.0]
NPTS: int = 20
SAMPLE_FREQ: float = 100000.0
RUN: dict[str, str] = {
    "p": "20240101-1200-p.txt",
    "n": "20240101-1200-n.txt",
    "SPL": "20240101-1200-SPL.txt",
}


def _write_wave_file(path: Path, data: np.ndarray, short_last_row: bool) -> None:
    """Write a (npts x nlevels) array as an ABR4-style text file.

    Parameters
    ----------
    path : Path
        file to write
    data : np.ndarray
        waveform samples, one column per level
    short_last_row : bool
        if True, the final row holds only the first column, so the remaining
        columns read back as NaN in their last sample
    """
    rows: list[str] = ["\t".join(f"{v:.6f}" for v in row) for row in data[:-1]]
    if short_last_row:
        rows.append(f"{data[-1, 0]:.6f}")
    else:
        rows.append("\t".join(f"{v:.6f}" for v in data[-1]))
    path.write_text("\r".join(rows) + "\r", encoding="ascii")


def _patched(data: np.ndarray) -> np.ndarray:
    """Expected data after the reader replaces a NaN last sample with the one before it.

    Parameters
    ----------
    data : np.ndarray
        waveform samples as written, one column per level

    Returns
    -------
    np.ndarray
        copy of data where columns 1..n have their last sample set to the
        second-to-last sample (column 0 is complete in the short row)
    """
    fixed: np.ndarray = data.copy()
    fixed[-1, 1:] = fixed[-2, 1:]
    return fixed


def _read_clicks(
    tmp_path: Path, pos: np.ndarray, neg: np.ndarray, short_pos: bool, short_neg: bool
) -> np.ndarray:
    """Write synthetic p/n/SPL files and read them back with get_clicks.

    Parameters
    ----------
    tmp_path : Path
        directory for the files
    pos : np.ndarray
        positive-polarity samples (npts x nlevels)
    neg : np.ndarray
        negative-polarity samples (npts x nlevels)
    short_pos : bool
        truncate the last row of the positive file
    short_neg : bool
        truncate the last row of the negative file

    Returns
    -------
    np.ndarray
        waves as returned by get_clicks, shape (nlevels, 1, npts)
    """
    Path(tmp_path, RUN["SPL"]).write_text(
        "\r".join(f"{lv:.0f}" for lv in LEVELS) + "\r", encoding="ascii"
    )
    _write_wave_file(Path(tmp_path, RUN["p"]), pos, short_pos)
    _write_wave_file(Path(tmp_path, RUN["n"]), neg, short_neg)
    waves, _tb = ABR4Reader().get_clicks(
        Path(tmp_path), subject="", subdir="", run=RUN, sample_freq=SAMPLE_FREQ
    )
    return waves


def _assert_traces_present(waves: np.ndarray, expected: np.ndarray) -> None:
    """Check that every expected trace appears among the returned waves.

    The match ignores row order, because the mapping of rows to levels is a
    separate open question.

    Parameters
    ----------
    waves : np.ndarray
        output of get_clicks, shape (nlevels, 1, npts)
    expected : np.ndarray
        expected traces, shape (npts, nlevels)
    """
    rows: np.ndarray = waves[:, 0, :]
    for k in range(expected.shape[1]):
        assert any(np.allclose(row, expected[:, k]) for row in rows), (
            f"trace for column {k} ({LEVELS[k]} dB) not found in output"
        )


@pytest.fixture
def polarities() -> tuple[np.ndarray, np.ndarray]:
    """Random positive and negative polarity samples, (npts x nlevels) each."""
    rng: np.random.Generator = np.random.default_rng(0)
    return rng.standard_normal((NPTS, len(LEVELS))), rng.standard_normal((NPTS, len(LEVELS)))


def test_positive_file_short_last_row(tmp_path: Path, polarities: tuple) -> None:
    """A NaN last sample in the positive file is patched, not spread over the trace."""
    pos, neg = polarities
    waves: np.ndarray = _read_clicks(tmp_path, pos, neg, short_pos=True, short_neg=False)
    assert np.all(np.isfinite(waves))
    _assert_traces_present(waves, (_patched(pos) + neg) / 2.0)


def test_negative_file_short_last_row(tmp_path: Path, polarities: tuple) -> None:
    """A NaN last sample in the negative file is patched, not left as NaN."""
    pos, neg = polarities
    waves: np.ndarray = _read_clicks(tmp_path, pos, neg, short_pos=False, short_neg=True)
    assert np.all(np.isfinite(waves))
    _assert_traces_present(waves, (pos + _patched(neg)) / 2.0)


# ---- read_pn_pair


def _write_pair(
    tmp_path: Path, pos: np.ndarray, neg: np.ndarray, short_pos: bool, short_neg: bool
) -> tuple[Path, Path]:
    """Write synthetic p and n files (no SPL file) and return their paths.

    Parameters
    ----------
    tmp_path : Path
        directory for the files
    pos : np.ndarray
        positive-polarity samples (npts x nlevels)
    neg : np.ndarray
        negative-polarity samples (npts x nlevels)
    short_pos : bool
        truncate the last row of the positive file
    short_neg : bool
        truncate the last row of the negative file

    Returns
    -------
    tuple[Path, Path]
        the positive and negative files
    """
    pos_file: Path = Path(tmp_path, RUN["p"])
    neg_file: Path = Path(tmp_path, RUN["n"])
    _write_wave_file(pos_file, pos, short_pos)
    _write_wave_file(neg_file, neg, short_neg)
    return pos_file, neg_file


def test_read_pn_pair_keeps_file_column_order(tmp_path: Path, polarities: tuple) -> None:
    """Row k is the average of column k of the two files: the levels are not reordered."""
    pos, neg = polarities
    pair: np.ndarray = read_pn_pair(*_write_pair(tmp_path, pos, neg, False, False), LEVELS)
    assert pair.shape == (len(LEVELS), NPTS)
    expected: np.ndarray = ((pos + neg) / 2.0).T
    for k in range(len(LEVELS)):
        assert np.allclose(pair[k], expected[k], atol=1e-6), f"row {k} is not file column {k}"


@pytest.mark.parametrize(
    "short_pos, short_neg", [(True, False), (False, True), (True, True)], ids=["p", "n", "both"]
)
def test_read_pn_pair_replaces_nan_last_sample(
    tmp_path: Path, polarities: tuple, short_pos: bool, short_neg: bool
) -> None:
    """A NaN last sample in either file is replaced by the sample before it (bugs 1 and 2)."""
    pos, neg = polarities
    pair: np.ndarray = read_pn_pair(*_write_pair(tmp_path, pos, neg, short_pos, short_neg), LEVELS)
    assert np.all(np.isfinite(pair))
    expected_pos: np.ndarray = _patched(pos) if short_pos else pos
    expected_neg: np.ndarray = _patched(neg) if short_neg else neg
    assert np.allclose(pair, ((expected_pos + expected_neg) / 2.0).T, atol=1e-6)


def test_read_pn_pair_averages_the_polarities(tmp_path: Path) -> None:
    """Equal and opposite polarities average to zero, and equal ones to themselves (bug 3)."""
    wave: np.ndarray = np.random.default_rng(1).standard_normal((NPTS, len(LEVELS)))
    pair: np.ndarray = read_pn_pair(*_write_pair(tmp_path, wave, wave, False, False), LEVELS)
    assert np.allclose(pair, wave.T, atol=1e-6)
    pair = read_pn_pair(*_write_pair(tmp_path, wave, -wave, False, False), LEVELS)
    assert np.allclose(pair, 0.0, atol=1e-6)


def test_get_clicks_is_read_pn_pair_in_reverse_level_order(tmp_path: Path, polarities: tuple) -> None:
    """get_clicks returns read_pn_pair's rows, highest file column last."""
    pos, neg = polarities
    waves: np.ndarray = _read_clicks(tmp_path, pos, neg, short_pos=True, short_neg=True)
    pair: np.ndarray = read_pn_pair(Path(tmp_path, RUN["p"]), Path(tmp_path, RUN["n"]), LEVELS)
    assert np.array_equal(waves[:, 0, :], pair[::-1])


def test_get_clicks_fold_averages_the_halves(tmp_path: Path, polarities: tuple) -> None:
    """With fold, each response is the average of the two halves of read_pn_pair's row."""
    pos, neg = polarities
    _read_clicks(tmp_path, pos, neg, short_pos=False, short_neg=False)  # writes the files
    waves, _tb = ABR4Reader().get_clicks(
        Path(tmp_path), subject="", subdir="", run=RUN, sample_freq=SAMPLE_FREQ, fold=True
    )
    pair: np.ndarray = read_pn_pair(Path(tmp_path, RUN["p"]), Path(tmp_path, RUN["n"]), LEVELS)
    n2: int = NPTS // 2
    assert np.allclose(waves[:, 0, :], ((pair[:, :n2] + pair[:, n2:]) / 2.0)[::-1])


def test_get_clicks_time_base_is_one_sample_per_period(tmp_path: Path, polarities: tuple) -> None:
    """The time base starts at 0 and steps exactly 1/fs (no linspace stretch)."""
    pos, neg = polarities
    Path(tmp_path, RUN["SPL"]).write_text(
        "\r".join(f"{lv:.0f}" for lv in LEVELS) + "\r", encoding="ascii"
    )
    _write_wave_file(Path(tmp_path, RUN["p"]), pos, False)
    _write_wave_file(Path(tmp_path, RUN["n"]), neg, False)
    _waves, tb = ABR4Reader().get_clicks(
        Path(tmp_path), subject="", subdir="", run=RUN, sample_freq=SAMPLE_FREQ
    )
    assert tb[0] == 0.0
    assert np.allclose(np.diff(tb), 1.0 / SAMPLE_FREQ, rtol=0.0, atol=1e-15)
