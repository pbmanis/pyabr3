"""Version information for pyabr3.

The version number (YYYY.M.D.patch) is held only in pyproject.toml, and is read here from
the installed package metadata. The short git hash of the current commit is read directly
from the repository's .git directory (no git command is run).
"""

import importlib.metadata
from pathlib import Path


def get_version() -> str:
    """Return the installed package's version.

    Returns
    -------
    str
        the version, e.g. "2026.12.15.0", or "unknown" if pyabr3 is not installed (or its
        metadata was not bundled with a frozen application)
    """
    try:
        return importlib.metadata.version("pyabr3")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def get_version_string() -> str:
    """Return the package version followed by the short git hash, for window titles, the
    run log and command-line banners.

    Returns
    -------
    str
        Version string such as "2026.12.15.0 (cac41bb)". The hash is replaced by "no git" if
        the package is not running from a git repository.
    """
    git_hash: str = "no git"
    # this file is at <repo>/src/pyabr3/version.py
    git_dir: Path = Path(__file__).resolve().parents[2] / ".git"
    head_file: Path = git_dir / "HEAD"
    if head_file.is_file():
        head: str = head_file.read_text().strip()
        if not head.startswith("ref:"):  # detached HEAD holds the hash itself
            git_hash = head[:7]
        else:
            ref: str = head.split(maxsplit=1)[1]
            ref_file: Path = git_dir / ref
            if ref_file.is_file():
                git_hash = ref_file.read_text().strip()[:7]
            elif (git_dir / "packed-refs").is_file():
                line: str
                for line in (git_dir / "packed-refs").read_text().splitlines():
                    if line.endswith(" " + ref):
                        git_hash = line[:7]
                        break
    return f"{get_version()} ({git_hash})"
