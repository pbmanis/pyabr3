"""
The resource folders are found from pyabr3's location, not the working directory
(see src/pyabr3/paths.py).
"""

import subprocess
import sys

from pyabr3 import paths


def test_resource_folders_exist():
    for folder in [paths.CONFIG_DIR, paths.PROTOCOLS_DIR, paths.CALFILES_DIR, paths.TDT_CIRCUITS_DIR]:
        assert folder.is_dir(), folder
    assert (paths.CONFIG_DIR / "abrs_test.cfg").is_file()
    assert list(paths.PROTOCOLS_DIR.glob("*.cfg"))


def test_protocols_are_read_from_another_folder(tmp_path):
    # a new interpreter started in an empty folder
    code = (
        "from pyabr3 import protocol_reader\n"
        "from pyabr3.paths import PROTOCOLS_DIR\n"
        "name = sorted(p.name for p in PROTOCOLS_DIR.glob('*.cfg'))[0]\n"
        "protocol_reader.ProtocolReader(ptreedata=None).read_protocol(protocolname=name)\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")
