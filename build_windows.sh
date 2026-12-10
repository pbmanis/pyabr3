#!/usr/bin/env bash
# Build dist/windows/PyABR3/PyABR3.exe with PyInstaller.
#
# Run in Git Bash on the Windows acquisition computer, which needs uv, NI-DAQmx and the
# TDT drivers: ./build_windows.sh
#
# config/ and protocols/ are copied next to the program, so they can be edited on the
# rig, and the program runs from that folder. abr_data/ is created there for the data.
# A console window is kept, because the program reports its status with print.
#
# --paths . is needed because this directory contains an __init__.py, which otherwise
# makes PyInstaller search for nidaq/ from a higher level. --paths src is where the
# pyabr3 package is (src layout).
# --paths tdtpy is needed because tdtpy is installed in editable mode through an import
# hook that PyInstaller cannot see; without it, tdt is copied as files, not analyzed.
set -euo pipefail
cd "$(dirname "$0")"

case "$(uname -s)" in
    MINGW* | MSYS* | CYGWIN*) ;;
    *)
        echo "build_windows.sh must be run in Git Bash on Windows" >&2
        exit 1
        ;;
esac

# Before building: the lock file must be present (it pins numpy 2 and the local tdtpy),
# and tdt must be pyabr3's patched tdtpy in ./tdtpy. TDT's own "tdt" package on PyPI
# also installs a "tdt" module, and would hide or replace the patched one.
if [ ! -f uv.lock ]; then
    echo "uv.lock is missing: copy or commit it from the development computer" >&2
    exit 1
fi
uv run --locked python - <<'EOF'
import importlib.metadata, pathlib, sys
import tdt
problems = []
if not getattr(tdt, "PYABR3_PATCHED", False):
    problems.append(f"tdt is not pyabr3's patched tdtpy: {tdt.__file__}")
if not pathlib.Path(tdt.__file__).resolve().is_relative_to(pathlib.Path("tdtpy").resolve()):
    problems.append(f"tdt is not loaded from ./tdtpy: {tdt.__file__}")
try:
    importlib.metadata.distribution("tdt")
    problems.append("TDT's PyPI package 'tdt' is installed; remove it (uv pip uninstall tdt)")
except importlib.metadata.PackageNotFoundError:
    pass
if problems:
    sys.exit("\n".join(problems))
print(f"tdt {tdt.__version__} from {tdt.__file__}")
EOF

# The list of library routines the program uses, for "PyABR3.exe --selfcheck"
# (outside build/windows, which --clean removes).
mkdir -p build
uv run --locked python -m pyabr3.selfcheck --write-manifest build/selfcheck_manifest.json

uv run --locked --group build pyinstaller \
    --noconfirm \
    --clean \
    --console \
    --name PyABR3 \
    --icon icons/pyabr3.ico \
    --distpath dist/windows \
    --workpath build/windows \
    --paths . \
    --paths src \
    --paths tdtpy \
    --collect-all nidaqmx \
    --collect-all tdt \
    --copy-metadata tdtpy \
    --hidden-import pythoncom \
    --hidden-import pywintypes \
    --hidden-import win32com.client \
    --add-data nidaq:nidaq \
    --add-data tdt_circuits/mic_record.rcx:tdt_circuits \
    --add-data build/selfcheck_manifest.json:. \
    main.py

app_dir=dist/windows/PyABR3
cp -R config protocols "$app_dir"/
mkdir -p "$app_dir"/abr_data

# Check the built program: every module and library routine must be found in it.
# This needs no hardware, so it also runs on a computer without the rig.
if ! "$app_dir"/PyABR3.exe --selfcheck; then
    echo "Build self-check FAILED: see the report above" >&2
    exit 1
fi
echo "Built $app_dir/PyABR3.exe"
