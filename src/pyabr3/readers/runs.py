"""
Find the ABR runs in one subject folder, for ABR4 (MATLAB) and pyabr3 data.

The layouts found on the lab's data volume (abr_data), all handled here::

    <subject>/                          ABR4 clicks and tones side by side (older data, e.g.
                                        Tessa_CBA/01-09-2018_ABR_P56_F_CBA)
    <subject>/Click/                    ABR4 clicks (e.g. Reggie_CBA_Age/CBA_F_N000_p18_NT),
                                        or pyabr3 clicks (.p)
    <subject>/Tone/ or Tones/           ABR4 tones (Tones/ is used in Reggie_NIHL)
    <subject>/Interleaved_plateau*/     pyabr3 interleaved plateau tones, in any capitalization,
                                        including Interleaved_plateau_High

Folders with other names are not searched (they hold other subjects, or other ears).

A run is identified by::

    ABR4                    the date and time in its file names, e.g. "20180109-1423"
    pyabr3 click            the date, e.g. "2024-11-13". The series index in the file names
                            (<date>_click_<index>_<rep>.p) is the stimulus level, so all the
                            indices of one date are one run.
    pyabr3 interleaved      the date and series index, e.g. "2025-03-19_001". Each index is a
                            separate run of the whole protocol (all levels and frequencies).

This module has no Qt, pyqtgraph or plotting imports. pyabr3.read_abr.find_files_for_subject
is built on find_runs.
"""

import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from pyabr3.readers import abr_regexs as REX
from pyabr3.readers.abr4 import abr4_sample_freq

CLICK_FOLDERS = ("click", "clicks")
TONE_FOLDERS = ("tone", "tones")
INTERLEAVED_FOLDER_PREFIX = "interleaved_plateau"


@dataclass(frozen=True)
class Run:
    """One ABR run (one stimulus protocol) in a subject folder."""

    stimulus: str  # "click", "tone" or "interleaved_plateau"
    datatype: str  # "ABR4" or "pyabr3"
    run_id: str  # see the module docstring; unique within a folder (N017 has 2024-12-10_000 in
    # both Interleaved_plateau and Interleaved_plateau_High)
    date: date
    series_index: int | None  # pyabr3 interleaved runs only
    subject: str | None  # subject ID from the subject folder name (e.g. "N019"), if it has one
    folder: Path  # the folder holding the run's files
    files: tuple[Path, ...]  # all of the run's files, sorted by name
    # ABR4: from the date (abr4_sample_freq), as it is not stored. pyabr3: None, since each
    # file stores its own rate (record_frequency)
    sample_rate: float | None = None


def is_run_folder(name: str) -> bool:
    """True if a subfolder with this name can hold runs (see the module docstring)."""
    name = name.lower()
    return name in CLICK_FOLDERS + TONE_FOLDERS or name.startswith(INTERLEAVED_FOLDER_PREFIX)


def find_runs(subject_folder: str | Path) -> list[Run]:
    """Find the runs in one subject folder.

    Parameters
    ----------
    subject_folder : str | Path
        the subject folder, e.g. .../Reggie_CBA_Age/CBA_F_N019_p269_NT

    Returns
    -------
    list[Run]
        one record per run, ordered by date, then stimulus, then run ID
    """
    subject_folder = Path(subject_folder)
    m_subject = REX.re_subject.match(subject_folder.name)
    subject = m_subject["subject"] if m_subject is not None else None
    folders = [subject_folder] + sorted(
        p for p in subject_folder.iterdir() if p.is_dir() and is_run_folder(p.name)
    )
    runs: list[Run] = []
    for folder in folders:
        runs.extend(_runs_in_folder(folder, subject))
    return sorted(runs, key=lambda r: (r.date, r.stimulus, r.run_id))


def _runs_in_folder(folder: Path, subject: str | None) -> list[Run]:
    """The runs whose files are directly in one folder."""
    files = sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith("."))
    abr4: dict[str, str] = {}  # datetime -> stimulus
    pyabr3: defaultdict[tuple[str, str, int | None], list[Path]] = defaultdict(list)
    for f in files:
        if (m := REX.re_click_file.match(f.name)) is not None:
            abr4.setdefault(m["datetime"], "click")
        elif (m := REX.re_tone_file.match(f.name)) is not None:
            abr4.setdefault(m["datetime"], "tone")
        elif (m := REX.re_pyabr3_click_file.match(f.name)) is not None:
            pyabr3[("click", m["datetime"], None)].append(f)
        elif (m := REX.re_pyabr3_interleaved_tone_file.match(f.name)) is not None:
            index = int(m["serial"].split("_")[0])
            pyabr3[("interleaved_plateau", m["datetime"], index)].append(f)

    runs: list[Run] = []
    for run_datetime, stimulus in abr4.items():
        # e.g. 20180109-1423-n-3000.000.txt, 20180109-1423--thr.txt and 20180109-1423.mat
        run_file = re.compile(rf"^{re.escape(run_datetime)}[-.]")
        runs.append(
            Run(
                stimulus=stimulus,
                datatype="ABR4",
                run_id=run_datetime,
                date=datetime.strptime(run_datetime[:8], "%Y%m%d").date(),
                series_index=None,
                subject=subject,
                folder=folder,
                files=tuple(f for f in files if run_file.match(f.name)),
                sample_rate=abr4_sample_freq(run_datetime),
            )
        )
    for (stimulus, run_date, index), run_files in pyabr3.items():
        runs.append(
            Run(
                stimulus=stimulus,
                datatype="pyabr3",
                run_id=run_date if index is None else f"{run_date}_{index:03d}",
                date=datetime.strptime(run_date, "%Y-%m-%d").date(),
                series_index=index,
                subject=subject,
                folder=folder,
                files=tuple(run_files),
            )
        )
    return runs
