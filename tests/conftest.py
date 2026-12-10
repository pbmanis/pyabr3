"""
Shared test setup.

The development computer has the NI-DAQmx and TDT drivers installed (so nidaqmx and
tdt import), but no NI card, RP2.1 or PA5 attached. pystim3 decides at import time
that it is on the rig when nidaqmx imports, and then fails to find output hardware.

The autouse fixture below makes pystim3 take its sound-card path, as it does on
macOS, so the GUI tests run on any computer. Tests that exercise the rig code with
faked devices mark themselves with @pytest.mark.rig, which skips this fixture.
"""

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "rig: test fakes the rig hardware itself")


@pytest.fixture(autouse=True)
def no_rig_hardware(request, monkeypatch):
    if request.node.get_closest_marker("rig"):
        return
    try:
        from pyabr3 import pystim3
    except ImportError:
        return
    if pystim3.nidaq_available:
        monkeypatch.setattr(pystim3, "nidaq_available", False)
