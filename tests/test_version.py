"""Tests for pyabr3.version: the version is set only in pyproject.toml (YYYY.M.D.patch) and
shown with the short git hash."""

import re
import tomllib
from pathlib import Path

import pyabr3
from pyabr3.version import get_version, get_version_string

PYPROJECT: Path = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_version_is_the_one_in_pyproject():
    """The installed version is pyproject.toml's, and __version__ is the same."""
    with open(PYPROJECT, "rb") as fh:
        version: str = tomllib.load(fh)["project"]["version"]
    assert get_version() == version == pyabr3.__version__


def test_version_is_a_date_and_patch():
    """The version is YYYY.M.D.patch, with a real month and day."""
    match = re.fullmatch(r"(\d{4})\.(\d{1,2})\.(\d{1,2})\.(\d+)", get_version())
    assert match is not None
    assert 1 <= int(match[2]) <= 12 and 1 <= int(match[3]) <= 31


def test_version_string_has_the_git_hash():
    """The version string is the version and the short hash (or "no git")."""
    assert re.fullmatch(
        r"\d{4}\.\d{1,2}\.\d{1,2}\.\d+ \(([0-9a-f]{7}|no git)\)", get_version_string()
    )
