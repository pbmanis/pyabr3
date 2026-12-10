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
