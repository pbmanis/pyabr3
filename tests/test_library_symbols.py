"""
Check that every library routine pyabr3 calls exists in the installed libraries,
and that the rig libraries (nidaqmx and pyabr3's patched tdtpy) work without hardware.

The same check runs in a Windows build: build_windows.sh runs "PyABR3.exe --selfcheck"
(see src/selfcheck.py).
"""

import ast
import platform
import threading
from pathlib import Path

import numpy as np
import pytest

from src import selfcheck

on_windows = platform.system() == "Windows"
windows_only = pytest.mark.skipif(not on_windows, reason="rig libraries are Windows only")


@pytest.fixture(scope="module")
def collected():
    return selfcheck.collect_from_source()


def test_every_library_reference_resolves(collected):
    modules, references = collected
    report = selfcheck.check(modules, references)
    assert report.failures == []
    assert len(references) > 100  # the scan found the program's references


def test_scan_finds_the_hardware_calls(collected):
    _, references = collected
    if on_windows:
        assert "tdt:DSPProject" in references
        assert "tdt:util.connect_pa5" in references
        assert any(r.startswith("nidaqmx.constants:AcquisitionType") for r in references)


def test_check_finds_a_routine_removed_from_numpy():
    # np.nbytes was removed in numpy 2.0; it broke tdtpy's DSPBuffer
    report = selfcheck.check([], ["numpy:nbytes", "numpy:dtype"])
    assert len(report.failures) == 1
    assert "numpy:nbytes" in report.failures[0]


def test_check_finds_a_missing_module():
    report = selfcheck.check(["no_such_module_pyabr3"], [])
    assert len(report.failures) == 1


def test_class_that_hides_its_submodule_resolves():
    # "from pyqtgraph.Point import Point": pyqtgraph.Point is both a module and the class
    assert selfcheck._resolve("pyqtgraph.Point:Point") is __import__("pyqtgraph").Point


def test_fallback_imports_are_not_required(tmp_path):
    source = tmp_path / "fallback.py"
    source.write_text(
        "try:\n"
        "    import cElementTree\n"
        "except ImportError:\n"
        "    cElementTree = None\n"
        "try:\n"
        "    import tdt_required\n"
        "except Exception as err:\n"
        "    raise ImportError('needed') from err\n"
    )
    refs, _ = selfcheck._references_in_file(source, "fallback")
    assert "tdt_required:" in refs  # the handler re-raises, so it is required
    assert not any(r.startswith("cElementTree") for r in refs)


def test_manifest_round_trip(tmp_path, collected):
    path = tmp_path / selfcheck.MANIFEST_NAME
    selfcheck.write_manifest(path)
    data = __import__("json").loads(path.read_text())
    assert (data["modules"], data["references"]) == collected


# ---------------------------------------------------------------------------
# The rig libraries, without hardware
# ---------------------------------------------------------------------------


@windows_only
def test_the_patched_tdtpy_is_in_use():
    import tdt

    assert getattr(tdt, "PYABR3_PATCHED", False), tdt.__file__
    repo = Path(selfcheck.__file__).resolve().parent.parent
    assert Path(tdt.__file__).resolve().is_relative_to(repo / "tdtpy")
    assert tdt.__version__.endswith("+pyabr3")


@windows_only
def test_tdtpy_has_no_numpy2_removals():
    """Every np.<name> in the patched tdtpy exists in the installed numpy."""
    import tdt

    names = set()
    for path in Path(tdt.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8", errors="replace"))):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "np"
            ):
                names.add(node.attr)
    missing = sorted(n for n in names if not hasattr(np, n))
    assert missing == []


@windows_only
def test_nidaqmx_imports_without_hardware():
    import nidaqmx
    from nidaqmx.constants import AcquisitionType, Edge, VoltageUnits

    assert AcquisitionType.FINITE and Edge.RISING and VoltageUnits.VOLTS
    assert hasattr(nidaqmx.task, "Task")


class FakeRPcoX:
    """Stands in for TDT's RPco.X ActiveX control, holding one buffer in memory."""

    def __init__(self, data, compression):
        self.data = data  # (channels, samples)
        self.compression = compression

    def GetTagSize(self, tag):
        return self.data.shape[1] // self.compression

    def SetTagVal(self, tag, value):
        return True

    def ReadTagVEX(self, tag, offset, length, src_type, dest_type, channels):
        return self.data[:, offset : offset + length].astype(np.float64)


class FakeCircuit:
    """The parts of tdt.DSPCircuit that DSPBuffer uses."""

    def __init__(self, data, compression, index):
        from tdt.constants import RCX_BUFFER

        self.fs = 24414.0
        self.tags = {name: (None, None) for name in ("mic_n", "mic_i", "mic_sf")}
        self.tags["mic"] = (None, RCX_BUFFER)
        self.values = {"mic_n": data.shape[1] // compression, "mic_i": index, "mic_sf": 1.0}
        self._iface = FakeRPcoX(data, compression)
        self._zbus = None

    def get_tag(self, tag):
        return self.values[tag]

    def set_tag(self, tag, value):
        self.values[tag] = value


@windows_only
@pytest.mark.parametrize("src_type, compression", [("float32", 1), ("int16", 2), ("int8", 4)])
def test_dsp_buffer_without_hardware(src_type, compression):
    """DSPBuffer setup ran np.nbytes, which numpy 2 removed (fixed in tdtpy/tdt/dsp_buffer.py)."""
    from tdt.dsp_buffer import ReadableDSPBuffer

    data = np.arange(400, dtype=float).reshape(1, 400)
    index = 100 // compression  # the circuit's index counts slots, not samples
    circuit = FakeCircuit(data, compression, index)
    buffer = ReadableDSPBuffer(circuit, "mic", threading.Lock(), src_type=src_type)
    assert buffer.compression == compression
    assert buffer.size_max == 400
    out = buffer.read()
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, data[:, :100])
