"""
Read and average one pyabr3 series (a click run, or one interleaved plateau run).

read_pyabr3_series takes the reading and averaging out of
pyabr3.analyze_abr.AnalyzeABR.read_and_average_abr_files, which now calls it. The averaging
itself is ABRFileReader.average_within_traces (clicks) and average_across_traces
(interleaved plateau), so the results are the same.

No filtering is done unless it is asked for; the filters are applied to the averaged
continuous trace, before it is cut into responses, as AnalyzeABR does.

read_high_series and merge_series combine an interleaved plateau run with the
Interleaved_plateau_High runs of the same date when the data are analyzed (the files are
not changed).

This module has no Qt, pyqtgraph or plotting imports.
"""

import datetime
import re
from pathlib import Path

import numpy as np

from pyabr3.readers.pyabr3_files import ABRFileReader, parse_protocol_list

SERIES_FILE = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2})_(?P<stimulus>click|interleaved_plateau)_(?P<index>\d{3})_\d{3}\.p$")


def read_pyabr3_series(
    folder: str | Path,
    date: str | datetime.date,
    series_index: int | None = None,
    high_pass_filter: float | None = None,
    low_pass_filter: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Read and average one pyabr3 series.

    Parameters
    ----------
    folder : str | Path
        the folder holding the series, e.g. .../CBA_F_N019_p269_NT/Interleaved_plateau
    date : str | datetime.date
        the date in the file names, e.g. "2025-03-19"
    series_index : int | None
        interleaved plateau: which run of that date (the index in the file names; required).
        clicks: must be None, since the index in a click file name is the stimulus level.
        A pyabr3 Run from find_runs has these as run.folder, run.date and run.series_index.
    high_pass_filter, low_pass_filter : float | None
        corner frequencies (Hz) of 4-pole bidirectional Butterworth filters; None (default)
        for no filtering

    Returns
    -------
    waves : np.ndarray
        averaged responses, shape (n_levels, n_freqs, n_samples), levels ascending. Clicks
        have one frequency.
    timebase : np.ndarray
        time of each sample (s), starting 1 ms before the stimulus
    metadata : dict
        "datatype", "stimulus", "folder", "date", "series_index",
        "levels" (dB SPL, ascending, the order of waves), "frequencies" (Hz; empty for clicks),
        "sample_rate" (Hz, of waves: the averages are resampled to 100 kHz),
        "record_frequency" (Hz, of the recording), "nreps" (repetitions in the protocol),
        "reps_found" (repetitions found for each level, in the order of "levels"),
        "protocol" and "subject_data" (from the first file)

    Raises
    ------
    FileNotFoundError
        if the folder has no file of the series
    ValueError
        if series_index does not fit the stimulus
    """
    folder = Path(folder)
    if isinstance(date, datetime.date):
        date = date.isoformat()
    files = sorted(
        f for f in folder.glob(f"{date}_*.p") if SERIES_FILE.match(f.name) is not None
    )
    stimuli = {SERIES_FILE.match(f.name)["stimulus"] for f in files}
    if len(stimuli) != 1:
        raise FileNotFoundError(f"expected one pyabr3 series dated {date} in {folder}, found {sorted(stimuli)}")
    stimulus = stimuli.pop()
    if stimulus == "click":
        if series_index is not None:
            raise ValueError("series_index must be None for clicks (the click index is the stimulus level)")
        index = 0
    else:
        if series_index is None:
            raise ValueError("series_index is required for interleaved plateau series")
        index = series_index
    first = [f for f in files if int(SERIES_FILE.match(f.name)["index"]) == index]
    if not first:
        raise FileNotFoundError(f"no files for series {date} index {index:03d} in {folder}")

    reader = ABRFileReader()
    d = reader.read_abr_file(first[0])
    protocol = d["protocol"]
    dblist = parse_protocol_list(protocol["stimuli"]["dblist"])
    frlist = parse_protocol_list(protocol["stimuli"]["freqlist"])

    if stimulus == "click":  # one series index per (level, frequency)
        responses = []
        for n in range(len(dblist) * max(1, len(frlist))):
            x, tb, sample_rate = reader.average_within_traces(
                folder, n, protocol, date, high_pass_filter=high_pass_filter, low_pass_filter=low_pass_filter
            )
            responses.append(x)
        waves = np.array(responses).reshape(len(dblist), max(1, len(frlist)), -1)
        counts = [sum(int(SERIES_FILE.match(f.name)["index"]) == n for f in files) for n in range(len(responses))]
        reps_found = np.reshape(counts, (len(dblist), -1))[:, 0]
    else:  # all levels and frequencies in each trace, levels outermost
        x, tb, sample_rate, _ = reader.average_across_traces(
            folder, index, protocol, date, high_pass_filter=high_pass_filter, low_pass_filter=low_pass_filter
        )
        waves = x.reshape(len(dblist), len(frlist), -1)
        reps_found = np.full(len(dblist), len(first))

    order = np.argsort(dblist, kind="stable")
    metadata = {
        "datatype": "pyabr3",
        "stimulus": stimulus,
        "folder": folder,
        "date": date,
        "series_index": series_index,
        "levels": [dblist[i] for i in order],
        "frequencies": frlist,
        "sample_rate": sample_rate,
        "record_frequency": d["record_frequency"],
        "nreps": protocol["stimuli"]["nreps"],
        "reps_found": [int(reps_found[i]) for i in order],
        "protocol": protocol,
        "subject_data": d.get("subject_data"),
    }
    return waves[order], tb, metadata


# Interleaved_plateau_High runs repeat (some of) the high levels of an interleaved plateau run,
# for example when the high levels of the main run had a problem, or to confirm them quickly.
# They are merged with the main run when the data are analyzed; nothing is merged on disk.

HIGH_MERGE_MODES = ("average", "stitch", "main")


def is_high_folder(folder: str | Path) -> bool:
    """True for an Interleaved_plateau_High folder (any capitalization)."""
    return Path(folder).name.lower().startswith("interleaved_plateau_high")


def read_high_series(
    main_folder: str | Path,
    date: str | datetime.date,
    high_pass_filter: float | None = None,
    low_pass_filter: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict] | None:
    """Read every Interleaved_plateau_High series of a date, in the folders next to main_folder,
    and average them, each level weighted by its repetitions found.

    Returns
    -------
    (waves, timebase, metadata) as read_pyabr3_series, or None if there is no such series.
    metadata["series"] lists the (folder, series index) pairs averaged, and "reps_found" is
    their total for each level.

    Raises
    ------
    ValueError
        if the series do not have the same levels, frequencies and length
    """
    main_folder = Path(main_folder)
    if isinstance(date, datetime.date):
        date = date.isoformat()
    series = []
    for folder in sorted(p for p in main_folder.parent.iterdir() if p.is_dir() and is_high_folder(p)):
        indices = sorted(
            {int(m["index"]) for f in folder.glob(f"{date}_interleaved_plateau_*.p") if (m := SERIES_FILE.match(f.name))}
        )
        series += [read_pyabr3_series(folder, date, i, high_pass_filter, low_pass_filter) for i in indices]
    if not series:
        return None
    first_waves, tb, first = series[0]
    for waves, _, metadata in series[1:]:
        if (
            waves.shape != first_waves.shape
            or metadata["levels"] != first["levels"]
            or metadata["frequencies"] != first["frequencies"]
        ):
            raise ValueError(f"the High series of {date} next to {main_folder} do not have the same stimuli")
    weights = np.array([metadata["reps_found"] for _, _, metadata in series], dtype=float)  # (series, levels)
    stacked = np.array([waves for waves, _, _ in series])  # (series, levels, freqs, samples)
    waves = np.einsum("sl,slfn->lfn", weights, stacked) / weights.sum(axis=0)[:, None, None]
    metadata = first | {
        "series_index": None,
        "series": [(metadata["folder"], metadata["series_index"]) for _, _, metadata in series],
        "reps_found": [int(n) for n in weights.sum(axis=0)],
    }
    return waves, tb, metadata


def merge_series(
    main: tuple[np.ndarray, np.ndarray, dict],
    high: tuple[np.ndarray, np.ndarray, dict] | None,
    mode: str = "average",
    stitch_db: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Merge an interleaved plateau run with its High run (read_high_series) for one plot.

    Parameters
    ----------
    main, high : (waves, timebase, metadata)
        from read_pyabr3_series and read_high_series; high may be None (main is returned)
    mode : str
        for the levels in both runs::

            "average"  each sample averaged, weighted by the repetitions found (the default)
            "stitch"   the main run below stitch_db, the High run at stitch_db and above
            "main"     the main run only; the High run is not used at all

        A level in only one run is taken from it (except in "main" mode).
    stitch_db : float | None
        the level (dB SPL) where "stitch" changes from the main run to the High run

    Returns
    -------
    (waves, timebase, metadata)
        levels ascending. When the runs have different response windows (stimulus_period),
        the longer is kept, and the samples a run does not have are NaN; in "average" mode
        the other run is used alone there. metadata is the main run's, with "levels" and
        "reps_found" for the merged levels, and "high_merge" describing the merge.

    Raises
    ------
    ValueError
        for an unknown mode, "stitch" without stitch_db, or runs with different frequencies
        or sample rates
    """
    if mode not in HIGH_MERGE_MODES:
        raise ValueError(f"mode must be one of {HIGH_MERGE_MODES}, not {mode!r}")
    if mode == "stitch" and stitch_db is None:
        raise ValueError('mode "stitch" needs stitch_db')
    if high is None or mode == "main":
        return main
    (main_waves, main_tb, main_md), (high_waves, high_tb, high_md) = main, high
    if main_md["frequencies"] != high_md["frequencies"] or main_md["sample_rate"] != high_md["sample_rate"]:
        raise ValueError("the main and High runs have different frequencies or sample rates")
    npts = max(main_waves.shape[2], high_waves.shape[2])
    tb = main_tb if len(main_tb) == npts else high_tb

    def by_level(waves: np.ndarray, metadata: dict) -> dict:
        """level -> (responses padded with NaN to npts, repetitions found)"""
        padded = np.full(waves.shape[:2] + (npts,), np.nan)
        padded[:, :, : waves.shape[2]] = waves
        return {round(db, 3): (padded[i], metadata["reps_found"][i]) for i, db in enumerate(metadata["levels"])}

    main_levels, high_levels = by_level(main_waves, main_md), by_level(high_waves, high_md)
    levels = sorted(set(main_levels) | set(high_levels))
    waves = np.full((len(levels), main_waves.shape[1], npts), np.nan)
    reps_found = []
    for k, db in enumerate(levels):
        if db not in high_levels or (mode == "stitch" and db < stitch_db and db in main_levels):
            waves[k], reps = main_levels[db]
        elif db not in main_levels or mode == "stitch":
            waves[k], reps = high_levels[db]
        else:  # average, weighted by repetitions, where each run has samples
            (m, m_reps), (h, h_reps) = main_levels[db], high_levels[db]
            m_w, h_w = np.where(np.isnan(m), 0.0, m_reps), np.where(np.isnan(h), 0.0, h_reps)
            with np.errstate(invalid="ignore"):
                waves[k] = (np.nan_to_num(m) * m_w + np.nan_to_num(h) * h_w) / (m_w + h_w)
            reps = m_reps + h_reps
        reps_found.append(int(reps))
    metadata = main_md | {
        "levels": [float(db) for db in levels],
        "reps_found": reps_found,
        "high_merge": {
            "mode": mode,
            "stitch_db": stitch_db,
            "series": high_md.get("series"),
            "levels": high_md["levels"],
            "reps_found": high_md["reps_found"],
        },
    }
    return waves, tb, metadata
