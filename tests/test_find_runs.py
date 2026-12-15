"""Tests for finding the runs in a subject folder (pyabr3.readers.runs.find_runs).

The synthetic trees copy the layouts on the lab's data volume, with empty files (find_runs
only reads names). The real-data tests check the example subjects on that volume, and are
skipped when it is not mounted.
"""

from datetime import date
from pathlib import Path

import pytest

from pyabr3.readers import Run, abr4_sample_freq, find_runs, find_subject_runs

DATA = Path("/Volumes/Pegasus_004/ManisLab_Data3/abr_data")

ABR4_CLICK = ["20180109-1412-SPL.txt", "20180109-1412-n.txt", "20180109-1412-p.txt"]
ABR4_TONE = [
    "20180109-1423--thr.txt",
    "20180109-1423-SPL.txt",
    "20180109-1423-kHz.txt",
    "20180109-1423-n-3000.000.txt",
    "20180109-1423-p-3000.000.txt",
    "20180109-1423-n-10000.000.txt",
    "20180109-1423-p-10000.000.txt",
]


def _make(folder: Path, names: list[str]) -> None:
    """Create empty files in a folder (and the folder)."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).touch()


def _pyabr3_series(stimulus: str, run_date: str, index: int, reps: range) -> list[str]:
    return [f"{run_date}_{stimulus}_{index:03d}_{rep:03d}.p" for rep in reps]


def _summary(runs: list[Run]) -> list[tuple]:
    return [(r.datatype, r.stimulus, r.run_id, r.folder.name, len(r.files)) for r in runs]


def test_abr4_clicks_and_tones_at_the_subject_level(tmp_path):
    subject = tmp_path / "01-09-2018_ABR_P56_F_CBA"
    _make(subject, ABR4_CLICK + ABR4_TONE + [".DS_Store", "notes.txt"])

    runs = find_runs(subject)

    assert _summary(runs) == [
        ("ABR4", "click", "20180109-1412", subject.name, 3),
        ("ABR4", "tone", "20180109-1423", subject.name, 7),
    ]
    assert runs[0].files == tuple(sorted(subject / n for n in ABR4_CLICK))
    assert runs[0].date == date(2018, 1, 9)
    assert runs[0].series_index is None
    assert runs[0].subject is None  # Tessa's folder names have no subject ID


@pytest.mark.parametrize("tone_folder", ["Tone", "Tones"])
def test_abr4_clicks_and_tones_in_subfolders(tmp_path, tone_folder):
    subject = tmp_path / "CBA_F_N000_p18_NT"
    _make(subject / "Click", ["20230124-1145-SPL.txt", "20230124-1145-n.txt", "20230124-1145-p.txt", "20230124-1145.mat"])
    _make(
        subject / tone_folder,
        ["20230124-1207-SPL.txt", "20230124-1207-n-4000.0.txt", "20230124-1207-p-4000.0.txt", "20230124-1207-4000.0.mat"],
    )

    runs = find_runs(subject)

    assert _summary(runs) == [
        ("ABR4", "click", "20230124-1145", "Click", 4),
        ("ABR4", "tone", "20230124-1207", tone_folder, 4),
    ]
    assert {r.subject for r in runs} == {"N000"}


def test_pyabr3_clicks_are_one_run_per_date(tmp_path):
    # the series index of a click file is the stimulus level, so all indices are one run
    subject = tmp_path / "CBA_F_N003_p27_NT"
    files = [n for i in range(4) for n in _pyabr3_series("click", "2024-11-13", i, range(1, 3))]
    _make(subject / "Click", files)

    runs = find_runs(subject)

    assert _summary(runs) == [("pyabr3", "click", "2024-11-13", "Click", 8)]
    assert runs[0].series_index is None
    assert runs[0].date == date(2024, 11, 13)


@pytest.mark.parametrize(
    "folder", ["Interleaved_plateau", "interleaved_plateau", "Interleaved_plateau_High"]
)
def test_pyabr3_interleaved_runs_are_one_per_series_index(tmp_path, folder):
    subject = tmp_path / "CBA_F_N019_p269_NT"
    _make(
        subject / folder,
        _pyabr3_series("interleaved_plateau", "2025-03-19", 0, range(2, 5))  # first rep missing
        + _pyabr3_series("interleaved_plateau", "2025-03-19", 1, range(1, 3)),
    )

    runs = find_runs(subject)

    assert _summary(runs) == [
        ("pyabr3", "interleaved_plateau", "2025-03-19_000", folder, 3),
        ("pyabr3", "interleaved_plateau", "2025-03-19_001", folder, 2),
    ]
    assert [r.series_index for r in runs] == [0, 1]
    assert runs[0].files[0].name == "2025-03-19_interleaved_plateau_000_002.p"


def test_abr4_clicks_with_pyabr3_tones(tmp_path):
    subject = tmp_path / "CBA_F_N019_p269_NT"
    _make(subject / "Click", ["20250319-1222-SPL.txt", "20250319-1222-n.txt", "20250319-1222-p.txt"])
    _make(subject / "Interleaved_plateau", _pyabr3_series("interleaved_plateau", "2025-03-19", 0, range(1, 3)))

    assert _summary(find_runs(subject)) == [
        ("ABR4", "click", "20250319-1222", "Click", 3),
        ("pyabr3", "interleaved_plateau", "2025-03-19_000", "Interleaved_plateau", 2),
    ]


def test_other_folders_are_not_searched(tmp_path):
    subject = tmp_path / "CBA_F_N000_p18_NT"
    _make(subject / "L ear", ABR4_CLICK)
    _make(subject / "Old", _pyabr3_series("click", "2024-11-13", 0, range(1, 3)))
    _make(subject / ".hidden", ABR4_CLICK)

    assert find_runs(subject) == []


# The example subjects on the data volume: (subject folder, expected runs)
REAL_SUBJECTS = {
    "Tessa_CBA/01-09-2018_ABR_P56_F_CBA": [
        ("ABR4", "click", "20180109-1412", "01-09-2018_ABR_P56_F_CBA", 3),
        ("ABR4", "tone", "20180109-1423", "01-09-2018_ABR_P56_F_CBA", 9),
    ],
    "Reggie_CBA_Age/CBA_F_N000_p18_NT": [
        ("ABR4", "click", "20230124-1145", "Click", 4),
        ("ABR4", "tone", "20230124-1207", "Tone", 15),
        ("ABR4", "tone", "20230124-1238", "Tone", 15),
    ],
    "Reggie_CBA_Age/CBA_M_N004_p29_NT": [  # N003 is excluded from the analysis
        ("pyabr3", "click", "2024-11-15", "Click", 340),
        ("pyabr3", "interleaved_plateau", "2024-11-15_000", "Interleaved_plateau", 512),
    ],
    "Reggie_CBA_Age/CBA_F_N019_p269_NT": [
        ("ABR4", "click", "20250319-1222", "Click", 4),
        ("pyabr3", "interleaved_plateau", "2025-03-19_000", "Interleaved_plateau", 511),
        ("pyabr3", "interleaved_plateau", "2025-03-19_001", "Interleaved_plateau", 512),
        ("pyabr3", "interleaved_plateau", "2025-03-19_002", "Interleaved_plateau", 24),
    ],
    "Reggie_NIHL/Glyt2EGFPxNF107_F_WJ10_p58_NE2wks115": [
        ("ABR4", "click", "20241008-1014", "Click", 4),
        ("ABR4", "tone", "20241008-1040", "Tones", 11),
    ],
}


@pytest.mark.skipif(not DATA.is_dir(), reason="the ABR data volume is not mounted")
@pytest.mark.parametrize("subject", sorted(REAL_SUBJECTS))
def test_example_subjects_on_the_data_volume(subject):
    assert _summary(find_runs(DATA / subject)) == REAL_SUBJECTS[subject]


# find_files_for_subject (pyabr3.read_abr) is a wrapper over find_runs, in the old format


def test_find_files_for_subject_subject_level_tones_do_not_raise(tmp_path):
    # bug 1: subject-level ABR4 tones were added to a "Tone" key the dict did not have
    from pyabr3.read_abr import find_files_for_subject

    subject = tmp_path / "CBA_F_N000_p18_NT"
    _make(subject, ABR4_CLICK + ABR4_TONE)

    subj_data = find_files_for_subject(subject)

    assert sorted(subj_data) == ["Click", "Interleaved_plateau", "Tones"]
    # one entry per -n file at the subject level, as before; the subject comes from the folder
    assert [d["filename"].name for d in subj_data["Click"]] == ["20180109-1412-n.txt"]
    assert sorted(d["filename"].name for d in subj_data["Tones"]) == [
        "20180109-1423-n-10000.000.txt",
        "20180109-1423-n-3000.000.txt",
    ]
    assert {d["subject"] for d in subj_data["Tones"]} == {"N000"}


def test_find_files_for_subject_searches_the_tone_folder(tmp_path):
    # bug 2: only a folder named "Tones" was searched
    from pyabr3.read_abr import find_files_for_subject

    subject = tmp_path / "CBA_F_N000_p18_NT"
    _make(subject / "Tone", ["20230124-1207-SPL.txt", "20230124-1207-n-4000.0.txt", "20230124-1207-p-4000.0.txt"])
    _make(subject / "Interleaved_plateau", _pyabr3_series("interleaved_plateau", "2025-03-19", 0, range(1, 3))
          + _pyabr3_series("interleaved_plateau", "2025-03-19", 1, range(1, 3)))

    subj_data = find_files_for_subject(subject, subj_data={"Click": []})

    assert subj_data["Tones"] == [
        {"datetime": "20230124-1207", "subject": "N000", "name": subject.name,
         "filename": subject / "Tone", "datatype": "ABR4"}
    ]
    # the series of one date are one entry, as before
    assert subj_data["Interleaved_plateau"] == [
        {"datetime": "2025-03-19", "subject": "N000", "name": subject.name,
         "filename": subject / "Interleaved_plateau", "datatype": "pyabr3"}
    ]


# the sample rate of ABR4 runs, from their dates (abr4_sample_freq)


@pytest.mark.parametrize(
    "run, rate",
    [
        ("20211231-2359", 100000.0),
        ("20220101-0000", 50000.0),
        ("20230124-1145", 50000.0),
        ("20251230-1700", 50000.0),
        ("20251231-0900", 100000.0),
        (date(2018, 1, 9), 100000.0),
        (date(2024, 6, 1), 50000.0),
    ],
)
def test_abr4_sample_freq_from_the_date(run, rate):
    assert abr4_sample_freq(run) == rate


def test_runs_carry_the_abr4_sample_rate(tmp_path):
    subject = tmp_path / "CBA_F_N019_p269_NT"
    _make(subject / "Click", ["20250319-1222-SPL.txt", "20250319-1222-n.txt", "20250319-1222-p.txt"])
    _make(subject / "Tone", ["20180109-1423-SPL.txt", "20180109-1423-n-4000.0.txt"])
    _make(subject / "Interleaved_plateau", _pyabr3_series("interleaved_plateau", "2025-03-19", 0, range(1, 3)))

    rates = {(r.datatype, r.run_id): r.sample_rate for r in find_runs(subject)}

    assert rates == {
        ("ABR4", "20180109-1423"): 100000.0,
        ("ABR4", "20250319-1222"): 50000.0,
        ("pyabr3", "2025-03-19_000"): None,  # pyabr3 files store their own rate
    }


@pytest.mark.skipif(not DATA.is_dir(), reason="the ABR data volume is not mounted")
def test_abr4_sample_rates_of_example_subjects():
    tessa = find_runs(DATA / "Tessa_CBA/01-09-2018_ABR_P56_F_CBA")
    reggie = find_runs(DATA / "Reggie_CBA_Age/CBA_F_N000_p18_NT")
    assert {r.sample_rate for r in tessa} == {100000.0}
    assert {r.sample_rate for r in reggie} == {50000.0}


# the layout written since 11/2026: <datapath>/<date>-<Subject ID>_<NNN>/<protocol>/


def _new_layout(datapath: Path) -> None:
    n030 = "CBA_F_N030_p60_NT"
    clicks = [n for i in range(2) for n in _pyabr3_series("click", "2026-12-10", i, range(1, 3))]
    tones = [n for i in range(3) for n in _pyabr3_series("tonepip", "2026-12-10", i, range(1, 3))]
    _make(datapath / f"2026-12-10-{n030}_000" / "clickIO", clicks)
    _make(datapath / f"2026-12-10-{n030}_000" / "tonepip", tones)
    _make(datapath / f"2026-12-10-{n030}_000" / "interleaved_plateau",
          _pyabr3_series("interleaved_plateau", "2026-12-10", 0, range(1, 4)))
    _make(datapath / f"2026-12-10-{n030}_000" / ".hidden", clicks)
    _make(datapath / f"2026-12-10-{n030}_001" / "interleaved_plateau",  # a repeat of the protocol
          _pyabr3_series("interleaved_plateau", "2026-12-10", 0, range(1, 3)))
    _make(datapath / f"2026-12-11-{n030}_000" / "interleaved_plateau_high",
          _pyabr3_series("interleaved_plateau", "2026-12-11", 0, range(1, 2)))
    _make(datapath / f"2026-12-10-{n030}_2_000" / "clickIO", clicks)  # another subject, same prefix
    _make(datapath / "2026-12-10-p572_000" / "clickIO", clicks)
    _make(datapath / f"{n030}_notes", ["notes.txt"])


def test_find_runs_in_a_run_directory(tmp_path):
    _new_layout(tmp_path)

    runs = find_runs(tmp_path / "2026-12-10-CBA_F_N030_p60_NT_000")

    assert _summary(runs) == [
        ("pyabr3", "click", "2026-12-10", "clickIO", 4),
        ("pyabr3", "interleaved_plateau", "2026-12-10_000", "interleaved_plateau", 3),
        ("pyabr3", "tonepip", "2026-12-10", "tonepip", 6),
    ]
    assert {r.subject for r in runs} == {"N030"}  # the subject part of the Subject ID
    assert {r.sample_rate for r in runs} == {None}  # pyabr3 files store their rate


def test_a_subject_id_without_the_usual_parts_is_kept_whole(tmp_path):
    _new_layout(tmp_path)

    assert {r.subject for r in find_runs(tmp_path / "2026-12-10-p572_000")} == {"p572"}


def test_find_subject_runs_collects_every_run_directory_of_the_subject(tmp_path):
    _new_layout(tmp_path)

    runs = find_subject_runs(tmp_path, "CBA_F_N030_p60_NT")

    assert [(r.run_id, r.folder.parent.name, r.folder.name, len(r.files)) for r in runs] == [
        ("2026-12-10", "2026-12-10-CBA_F_N030_p60_NT_000", "clickIO", 4),
        ("2026-12-10_000", "2026-12-10-CBA_F_N030_p60_NT_000", "interleaved_plateau", 3),
        ("2026-12-10_000", "2026-12-10-CBA_F_N030_p60_NT_001", "interleaved_plateau", 2),
        ("2026-12-10", "2026-12-10-CBA_F_N030_p60_NT_000", "tonepip", 6),
        ("2026-12-11_000", "2026-12-11-CBA_F_N030_p60_NT_000", "interleaved_plateau_high", 1),
    ]
    assert find_subject_runs(tmp_path, "N030") == []  # the whole Subject ID must match


def test_find_files_for_subject_on_a_run_directory(tmp_path):
    from pyabr3.read_abr import find_files_for_subject

    _new_layout(tmp_path)

    subj_data = find_files_for_subject(tmp_path / "2026-12-10-CBA_F_N030_p60_NT_000")

    # tonepip runs are not in this format (as before); the others are found in protocol folders
    assert [d["filename"].name for d in subj_data["Click"]] == ["clickIO"]
    assert [d["filename"].name for d in subj_data["Interleaved_plateau"]] == ["interleaved_plateau"]
    assert subj_data["Tones"] == []
