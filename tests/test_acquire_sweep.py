"""
Tests for PyStim._acquire_sweep and the circuit check, with a fake RP2.1 circuit and
buffer on a simulated clock: the latched data_ready flag (iCompare of the buffer index
against compare_count, into a JK flip-flop that the start trigger resets).

There is no fallback: a circuit without the tags, or a flag that the start trigger does
not clear, is a CircuitError.

Run from the top directory of the repository:
    python -m pytest --confcutdir=tests tests/test_acquire_sweep.py
"""

import os
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import pyqtgraph as pg
import pytest

from pyabr3 import pystim3

N = 1024
RATE = 1e5  # A/D rate, so a sweep takes about 10 ms


class FakeCircuit:
    """data_ready is high once a sweep has been recorded. A trigger named in reset_by
    clears it (the circuit's reset); stuck means that nothing clears it."""

    def __init__(
        self, reset_by=("B",), stuck=False, never=False, clear_delay=0.0, tags=("data_ready", "compare_count")
    ):
        self.tags = {t: 0 for t in tags}
        self.reset_by = reset_by
        self.stuck = stuck
        self.never = never
        self.clear_delay = clear_delay  # s from the reset trigger to the flag clearing
        self.clear_at = None
        self.t_sweep = None  # start of the sweep being recorded
        self.flag = False  # the latched flag, as left by the previous sweep
        self.triggers = []
        self.set_calls = []

    def elapsed(self):
        return None if self.t_sweep is None else time.time() - self.t_sweep

    def get_tag(self, name):
        if name not in self.tags:
            raise KeyError(name)
        if name == "data_ready":
            if self.clear_at is not None and time.time() >= self.clear_at:
                self.flag = False
                self.clear_at = None
            elapsed = self.elapsed()
            if elapsed is not None and elapsed >= N / RATE and not self.never:
                self.flag = True
            return 1 if self.flag else 0
        return self.tags[name]

    def set_tag(self, name, value):
        if name not in self.tags:
            raise KeyError(name)
        self.tags[name] = value
        self.set_calls.append((name, value))

    def trigger(self, name):
        self.triggers.append(name)
        if name in self.reset_by and not self.stuck:
            if self.clear_delay > 0.0:
                self.clear_at = time.time() + self.clear_delay
            else:
                self.flag = False
        if name == "B":  # the start trigger: the sweep begins
            self.t_sweep = time.time()


class FakeBuffer:
    def __init__(self, circuit, channels=1, compression=1):
        self.circuit = circuit
        self.channels = channels
        self.compression = compression
        self.calls = []
        self.rng = np.random.default_rng(1)
        self.next_data = None  # what the next read gives, if not noise
        self.last = None  # what the last read gave

    def reset_read(self, index):
        self.calls.append(("reset_read", index))

    @property
    def write_index(self):
        elapsed = self.circuit.elapsed()
        return 0 if elapsed is None else min(N, int(elapsed * RATE))

    def _read(self, offset, length):
        self.calls.append(("_read", offset, length))
        data = self.next_data if self.next_data is not None else self.rng.standard_normal(N)
        self.next_data = None
        self.last = data
        return data[np.newaxis, offset : offset + length]


def make_ps(circuit, channels=1, compression=1, reset_trigger=None):
    ps = pystim3.PyStim.__new__(pystim3.PyStim)
    ps.Stimulus = pystim3.Stimulus_Parameters()
    ps.Stimulus.RP21_in_sampleFreq = RATE
    ps.Stimulus.RP21_ResetTrigger = reset_trigger
    ps.acquisition_points = N
    ps.RP21_circuit = circuit
    ps.databuffer = FakeBuffer(circuit, channels, compression)
    return ps


def test_data_ready_ends_the_sweep_and_the_data_are_read_from_the_start():
    circuit = FakeCircuit()
    ps = make_ps(circuit)
    data = ps._acquire_sweep()
    np.testing.assert_array_equal(data, ps.databuffer.last)
    assert circuit.set_calls == [("compare_count", N - 1)]  # the last index of the buffer
    assert circuit.triggers == [ps.Stimulus.RP21_TriggerSource]
    assert ps.databuffer.calls == [("reset_read", 0), ("_read", 0, N)]


def test_a_following_sweep_works_after_the_flag_was_set_by_the_last_one():
    circuit = FakeCircuit()
    ps = make_ps(circuit)
    assert ps._acquire_sweep() is not None  # leaves data_ready set
    assert circuit.flag
    assert ps._acquire_sweep() is not None  # the start trigger clears it, so it can be waited for


def test_compare_count_is_in_raw_index_units():
    circuit = FakeCircuit()
    ps = make_ps(circuit, channels=2, compression=1)  # two channels interleaved: two raw per sample
    ps._acquire_sweep()
    assert circuit.set_calls == [("compare_count", 2 * N - 1)]


def test_compare_count_is_set_before_the_trigger():
    order = []
    circuit = FakeCircuit()
    set_tag, trigger = circuit.set_tag, circuit.trigger
    circuit.set_tag = lambda name, value: (order.append("set"), set_tag(name, value))[1]
    circuit.trigger = lambda name: (order.append("trigger"), trigger(name))[1]
    make_ps(circuit)._acquire_sweep()
    assert order == ["set", "trigger"]


def test_a_flag_that_the_start_trigger_does_not_clear_is_an_error():
    circuit = FakeCircuit(stuck=True)
    circuit.flag = True  # left set by the last sweep, as on the rig
    ps = make_ps(circuit)
    with pytest.raises(pystim3.CircuitError, match="stayed set after the start trigger") as e:
        ps._acquire_sweep()
    assert "before the trigger: True" in str(e.value)
    assert ps.databuffer.calls == [("reset_read", 0)]  # nothing was read


def test_an_error_names_what_was_seen_when_the_flag_was_clear_before_the_trigger():
    circuit = FakeCircuit()
    circuit.trigger = lambda name: circuit.triggers.append(name) or setattr(circuit, "flag", True)  # the trigger sets it
    ps = make_ps(circuit)
    with pytest.raises(pystim3.CircuitError, match="before the trigger: False"):
        ps._acquire_sweep()


def test_a_reset_trigger_is_fired_first_and_checked():
    circuit = FakeCircuit(reset_by=("A",))  # the start trigger does not reset; trigger A does
    circuit.flag = True
    ps = make_ps(circuit, reset_trigger="A")
    data = ps._acquire_sweep()
    assert data is not None and len(data) == N
    assert circuit.triggers == ["A", "B"]


def test_a_reset_trigger_that_does_not_clear_the_flag_is_an_error(monkeypatch):
    monkeypatch.setattr(pystim3, "DATA_READY_RESET_S", 0.01)
    circuit = FakeCircuit(stuck=True)
    circuit.flag = True
    ps = make_ps(circuit, reset_trigger="A")
    with pytest.raises(pystim3.CircuitError, match="after the reset trigger 'A'"):
        ps._acquire_sweep()
    assert circuit.triggers == ["A"]  # the sweep was not started


def test_no_reset_trigger_by_default():
    assert pystim3.Stimulus_Parameters().RP21_ResetTrigger is None
    assert pystim3.Stimulus_Parameters().RP21_TriggerSource == "B"


def test_a_sweep_that_never_completes_returns_none(capsys):
    circuit = FakeCircuit(never=True)
    ps = make_ps(circuit)
    assert ps._acquire_sweep() is None  # a failed sweep: the trial is repeated
    assert "data_ready did not come" in capsys.readouterr().out


def test_circuit_error_is_an_ioerror():
    assert issubclass(pystim3.CircuitError, IOError)


# --- the circuit is checked when it is loaded ---------------------------------------------


class FakeProject:
    def __init__(self, tags):
        self.circuit = SimpleNamespace(tags={t: (1, "F") for t in tags}, convert=lambda *a: None)

    def load_circuit(self, path, name):
        return self.circuit


def setup_ps(tags, tmp_path):
    ps = pystim3.PyStim.__new__(pystim3.PyStim)
    ps.State = pystim3.Stimulus_Status()
    ps.Stimulus = pystim3.Stimulus_Parameters()
    ps.RP21_proj = FakeProject(tags)
    rcx = tmp_path / "abrs_v3.rcx"
    rcx.write_bytes(b"")
    return ps, rcx


def test_circuit_with_all_tags_is_accepted(tmp_path):
    ps, rcx = setup_ps(pystim3.CIRCUIT_TAGS, tmp_path)
    assert ps.setup_RP21(str(rcx), acquisition_mode="abr") is True


def test_circuit_without_the_tags_is_an_error_that_names_them(tmp_path):
    ps, rcx = setup_ps(("sampled_wave", "sampled_wave_n"), tmp_path)
    with pytest.raises(pystim3.CircuitError, match="data_ready, compare_count"):
        ps.setup_RP21(str(rcx), acquisition_mode="abr")


def test_calibration_circuit_is_not_checked_for_the_abr_tags(tmp_path):
    ps, rcx = setup_ps((), tmp_path)
    assert ps.setup_RP21(str(rcx), acquisition_mode="calibrate") is True


# --- what happens to the acquisition when there is a circuit error ------------------------


def test_a_circuit_error_stops_the_presenter_and_reports_it():
    import threading

    from pyabr3 import presenter_thread

    class Failing:
        def play_sound(self, *args, **kwargs):
            raise pystim3.CircuitError("the circuit is wrong")

    wave = {("click", 80.0, 0): {"sound": np.zeros(10), "attenuation": [10.0]}}
    protocol = {"stimuli": {"nreps": 3, "stimulus_period": 0.0}}
    presenter = presenter_thread.Presenter()
    messages = []
    presenter.signal_hardware_error.connect(messages.append)
    presenter.setWaveforms(wave=wave, protocol=protocol, sound_presentation_class=Failing())
    app = pg.mkQApp("test")  # the signal is delivered to this thread, through its event loop
    thread = threading.Thread(target=presenter.run)
    thread.start()
    deadline = time.time() + 5.0
    while not messages and time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)
    presenter._quit = True  # end the loop
    thread.join(timeout=5.0)
    assert messages == ["the circuit is wrong"]
    assert presenter._running is False
    assert not thread.is_alive()  # the loop did not die from the exception, and has now been told to quit


def test_the_window_stops_and_shows_the_circuit_error(monkeypatch):
    from pyabr3 import pyabr_gui

    events = []
    monkeypatch.setattr(pyabr_gui.MBox, "MessageBox", lambda message, title="", **kwargs: events.append(("box", message, title)))
    app = SimpleNamespace(stop=lambda: events.append(("stop",)))
    app.show_error_once = lambda title, text: pyabr_gui.PyABR.show_error_once(app, title, text)
    pyabr_gui.PyABR.hardware_error(app, "the circuit is wrong")
    assert events == [("stop",), ("box", "the circuit is wrong", "Hardware")]


# --- a slow reset, and compare_count before the circuit starts ----------------------------


def test_a_flag_that_clears_a_little_after_the_trigger_is_waited_for(capsys):
    circuit = FakeCircuit(clear_delay=0.003)  # the sweep takes 10 ms: half of it is allowed
    circuit.flag = True
    ps = make_ps(circuit)
    data = ps._acquire_sweep()
    assert data is not None and len(data) == N
    assert "data_ready cleared" in capsys.readouterr().out


def test_the_wait_for_the_flag_to_clear_is_limited_to_half_the_sweep():
    circuit = FakeCircuit(clear_delay=0.5)  # far too slow
    circuit.flag = True
    ps = make_ps(circuit)
    t0 = time.time()
    with pytest.raises(pystim3.CircuitError, match="stayed set"):
        ps._acquire_sweep()
    assert time.time() - t0 < 0.1  # 0.5 * 10 ms, not the whole 0.1 s allowed for long sweeps


def test_compare_count_in_raw_units_for_the_buffer():
    ps = make_ps(FakeCircuit(), channels=1, compression=1)
    assert ps._compare_count() == N - 1
    ps = make_ps(FakeCircuit(), channels=2, compression=1)
    assert ps._compare_count() == 2 * N - 1
    ps = make_ps(FakeCircuit(), channels=1, compression=2)
    assert ps._compare_count() == N // 2 - 1


class FakeTask:
    def __init__(self, name):
        self.ao_channels = SimpleNamespace(add_ao_voltage_chan=lambda *a, **k: None)
        self.timing = SimpleNamespace(cfg_samp_clk_timing=lambda **k: None)
        self.triggers = SimpleNamespace(start_trigger=SimpleNamespace(cfg_dig_edge_start_trig=lambda **k: None))

    def write(self, data):
        pass

    def start(self):
        pass

    def is_task_done(self):
        return True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class RigCircuit(FakeCircuit):
    """A circuit that also records the order of what load_and_arm does to it."""

    def __init__(self):
        super().__init__(tags=("data_ready", "compare_count", "sampled_wave_n"))
        self.events = []
        self.buffer = None

    def set_tag(self, name, value):
        self.events.append(("set", name, value))
        super().set_tag(name, value)

    def cset_tag(self, *args):
        self.events.append(("cset", args[0]))

    def get_buffer(self, name, mode):
        return self.buffer

    def start(self, *args):
        self.events.append(("start",))

    def stop(self):
        self.events.append(("stop",))


def test_compare_count_is_set_before_the_circuit_starts(monkeypatch):
    circuit = RigCircuit()
    ps = make_ps(circuit)
    circuit.buffer = ps.databuffer
    ps.State = pystim3.Stimulus_Status()
    ps.State.hardware = ["NIDAQ", "RP21"]
    ps.State.NI_devicename = "Dev1"
    ps.waveout = np.zeros(100)
    monkeypatch.setattr(pystim3, "nidaqmx", SimpleNamespace(task=SimpleNamespace(Task=FakeTask)), raising=False)
    monkeypatch.setattr(pystim3, "AcquisitionType", SimpleNamespace(FINITE=1), raising=False)
    monkeypatch.setattr(pystim3, "Edge", SimpleNamespace(RISING=1), raising=False)
    monkeypatch.setattr(pystim3, "VoltageUnits", SimpleNamespace(VOLTS=1), raising=False)
    ps.load_and_arm()
    names = [e for e in circuit.events if e[0] in ("start", "stop") or e[:2] == ("set", "compare_count")]
    assert names[0] == ("set", "compare_count", N - 1)  # before the circuit starts
    assert names[1] == ("start",)
    assert ps.ch1 is not None and len(ps.ch1) == N


# --- the sanity line, and rejecting sweeps that cannot be right ---------------------------


def test_sanity_line_is_printed_for_each_sweep(capsys):
    ps = make_ps(FakeCircuit())
    assert ps._acquire_sweep() is not None
    out = capsys.readouterr().out
    assert "sanity: std=" in out
    assert "trailing zeros=0" in out
    assert "same as previous sweep=False" in out


def test_a_sweep_identical_to_the_previous_one_is_rejected_with_a_message(capsys):
    circuit = FakeCircuit()
    ps = make_ps(circuit)
    first = ps._acquire_sweep()
    assert first is not None
    ps.databuffer.next_data = first.copy()  # the buffer was not overwritten
    assert ps._acquire_sweep() is None
    out = capsys.readouterr().out
    assert "same as previous sweep=True" in out
    assert "BAD SWEEP (the trial will be repeated)" in out
    assert "identical to the previous sweep" in out
    assert ps._acquire_sweep() is not None  # the repeat gets new data


def test_a_sweep_that_ends_in_zeros_is_rejected_with_a_message(capsys):
    ps = make_ps(FakeCircuit())
    partial = np.random.default_rng(2).standard_normal(N)
    partial[-100:] = 0.0  # the buffer was not filled to the end
    ps.databuffer.next_data = partial
    assert ps._acquire_sweep() is None
    out = capsys.readouterr().out
    assert "trailing zeros=100" in out
    assert "BAD SWEEP (the trial will be repeated)" in out
    assert "100 exact zeros" in out


def test_a_few_zeros_at_the_end_are_allowed():
    ps = make_ps(FakeCircuit())
    data = np.random.default_rng(3).standard_normal(N)
    data[-pystim3.MAX_TRAILING_ZEROS :] = 0.0
    ps.databuffer.next_data = data
    assert ps._acquire_sweep() is not None


def test_a_dead_input_is_rejected(capsys):
    ps = make_ps(FakeCircuit())
    ps.databuffer.next_data = np.zeros(N)
    assert ps._acquire_sweep() is None
    assert f"trailing zeros={N:d}" in capsys.readouterr().out


def test_other_bad_sweeps_also_say_that_the_trial_is_repeated(capsys):
    ps = make_ps(FakeCircuit(never=True))
    assert ps._acquire_sweep() is None
    assert "BAD SWEEP (the trial will be repeated)" in capsys.readouterr().out


# --- the repeat is announced, and counted ---------------------------------------------------


class SometimesBad:
    """A sound class whose first sweeps are bad (None)."""

    def __init__(self, n_bad):
        self.n_bad = n_bad
        self.plays = 0

    def play_sound(self, *args, **kwargs):
        self.plays += 1

    def retrieveRP21_inputs(self):
        if self.plays <= self.n_bad:
            return None
        return (np.zeros(4), np.zeros(4))


def presenter_with(sound):
    from pyabr3 import presenter_thread

    wave = {("click", 80.0, 0): {"sound": np.zeros(10), "attenuation": [10.0]}}
    protocol = {"stimuli": {"nreps": 2, "stimulus_period": 0.0}}
    presenter = presenter_thread.Presenter()
    presenter.setWaveforms(wave=wave, protocol=protocol, sound_presentation_class=sound)
    return presenter


def test_a_repeated_trial_is_announced_and_counted(capsys):
    sound = SometimesBad(n_bad=2)
    presenter = presenter_with(sound)
    presenter.next_stimulus()
    out = capsys.readouterr().out
    assert sound.plays == 3  # two bad sweeps, then a good one
    assert out.count("REPEATING THE TRIAL") == 2
    assert "attempt 1 of 4" in out and "attempt 2 of 4" in out
    assert "2 repeat(s) so far in this run" in out
    assert presenter.n_repeats == 2
    assert presenter.repetition_counter == 1  # the trial counts once
    assert "TRIAL SKIPPED" not in out


def test_no_message_and_no_count_when_no_repeat_is_needed(capsys):
    presenter = presenter_with(SometimesBad(n_bad=0))
    presenter.next_stimulus()
    assert "REPEATING" not in capsys.readouterr().out
    assert presenter.n_repeats == 0


def test_a_trial_that_keeps_failing_is_skipped_with_a_message(capsys):
    sound = SometimesBad(n_bad=100)
    presenter = presenter_with(sound)
    presenter.next_stimulus()
    out = capsys.readouterr().out
    assert sound.plays == 4  # the first attempt and MAX_RETRIES repeats
    assert out.count("REPEATING THE TRIAL") == 3
    assert "TRIAL SKIPPED" in out


def test_the_repeat_count_starts_again_with_each_run():
    presenter = presenter_with(SometimesBad(n_bad=1))
    presenter.next_stimulus()
    assert presenter.n_repeats == 1
    presenter.setWaveforms(wave=presenter.wave_matrix, protocol=presenter.protocol,
                           sound_presentation_class=presenter.sound_class)
    assert presenter.n_repeats == 0


# --- update_ABR no longer adjusts the length of a sweep -------------------------------------


def update_abr_app(summed_length, expected):
    from pyabr3 import pyabr_gui

    events = []
    app = SimpleNamespace(
        TrialCounter=2,
        summed_buffer=np.zeros(summed_length),
        PS=SimpleNamespace(acquisition_points=expected),
        stop=lambda: events.append("stop"),
        events=events,
    )
    app.sweep_length_error = lambda got, want: pyabr_gui.PyABR.sweep_length_error(app, got, want)
    app.show_error_once = lambda title, text: pyabr_gui.PyABR.show_error_once(app, title, text)
    return app


def test_a_sweep_of_the_wrong_length_stops_the_acquisition_with_a_message(monkeypatch):
    from pyabr3 import pyabr_gui

    messages = []
    monkeypatch.setattr(pyabr_gui.MBox, "MessageBox", lambda message, title="", **kwargs: messages.append(message))
    app = update_abr_app(summed_length=100, expected=100)
    for length in (90, 110):  # short and long: neither is padded or cut
        app.events.clear()
        app._error_shown = False  # each as a new acquisition (one message is shown per acquisition)
        result = pyabr_gui.PyABR.update_ABR(app, np.array([np.ones(length), np.ones(length)]), 0, 1)
        assert result is False
        assert app.events == ["stop"]
    assert f"A sweep has 110 samples, but 100 were expected" in messages[-1]
    assert np.all(app.summed_buffer == 0)  # nothing was added to the average


def test_an_empty_sweep_is_an_error_too(monkeypatch):
    from pyabr3 import pyabr_gui

    messages = []
    monkeypatch.setattr(pyabr_gui.MBox, "MessageBox", lambda message, title="", **kwargs: messages.append(message))
    app = update_abr_app(summed_length=100, expected=100)
    assert pyabr_gui.PyABR.update_ABR(app, np.array([np.zeros(0), np.zeros(0)]), 0, 1) is False
    assert app.events == ["stop"]
    assert "0 samples, but 100 were expected" in messages[0]


def test_a_saved_sweep_stores_the_input_rate_of_the_hardware(tmp_path):
    # bug: record_frequency was saved from PS.trueFreq, which is never set, so it was None
    from pyabr3 import pyabr_gui

    plot = SimpleNamespace(clear=lambda: None, setXRange=lambda *a: None, plot=lambda *a, **k: None)
    app = SimpleNamespace(
        TrialCounter=1,
        raw_clear_N=0,
        plot_ABR_Raw=plot,
        plot_ABR_Average=plot,
        PS=SimpleNamespace(acquisition_points=100, getHardware=lambda: (["RP21"], 24414.0625, 500000.0)),
        acq_mode="abr",
        ptreedata=SimpleNamespace(children=lambda: []),
        get_subject_id=lambda: "N999",
        wave_matrix={},
        caldata=None,
        protocol={"protocol": {"stimulustype": "click"}},
        get_condition_tags=lambda wave_counter: None,
        run_directory=tmp_path,
        basefn="2026-12-10",
    )

    assert pyabr_gui.PyABR.update_ABR(app, np.array([np.ones(100), np.ones(100)]), 0, 1) is True

    with open(tmp_path / "2026-12-10_click_000_001.p", "rb") as fh:
        saved = pickle.load(fh)
    assert saved["record_frequency"] == 24414.0625


# --- the buffer in the circuit must be able to hold the sweep -----------------------------


def ps_with_buffer(n, fs, **buffer_attributes):
    ps = pystim3.PyStim.__new__(pystim3.PyStim)
    ps.Stimulus = pystim3.Stimulus_Parameters()
    ps.Stimulus.RP21_in_sampleFreq = fs
    ps.acquisition_points = n
    ps.databuffer = SimpleNamespace(**buffer_attributes)
    return ps


def test_a_buffer_that_is_too_small_for_the_sweep_is_an_error_that_gives_the_sizes():
    # the rig: a 1.2 s waveform is 29696 samples, but the SerStore holds 26624 (1.0905 s)
    ps = ps_with_buffer(29696, 24414.0625, size_max=26624, size=29696)
    with pytest.raises(pystim3.CircuitError) as e:
        ps._check_buffer_size()
    message = str(e.value)
    assert "29696 samples (1.2163 s)" in message
    assert "holds only 26624 samples (1.0905 s)" in message
    assert "wave_duration 1.090 s or less" in message


@pytest.mark.parametrize("size_max", [29696, 32768])
def test_a_buffer_that_is_large_enough_is_accepted(size_max):
    ps_with_buffer(29696, 24414.0625, size_max=size_max, size=29696)._check_buffer_size()


def test_a_size_tag_that_reads_back_differently_is_an_error():
    ps = ps_with_buffer(29696, 24414.0625, size_max=32768, size=26624)
    with pytest.raises(pystim3.CircuitError, match="reads back as 26624, but 29696 was set"):
        ps._check_buffer_size()


def test_a_buffer_without_size_information_is_not_checked():
    ps_with_buffer(29696, 24414.0625)._check_buffer_size()


def test_the_circuit_is_not_started_if_the_buffer_is_too_small(monkeypatch):
    circuit = RigCircuit()
    ps = make_ps(circuit)
    circuit.buffer = ps.databuffer
    ps.databuffer.size_max = N - 1024
    ps.databuffer.size = N
    ps.State = pystim3.Stimulus_Status()
    ps.State.hardware = ["NIDAQ", "RP21"]
    ps.State.NI_devicename = "Dev1"
    ps.waveout = np.zeros(100)
    monkeypatch.setattr(pystim3, "nidaqmx", SimpleNamespace(task=SimpleNamespace(Task=FakeTask)), raising=False)
    monkeypatch.setattr(pystim3, "AcquisitionType", SimpleNamespace(FINITE=1), raising=False)
    monkeypatch.setattr(pystim3, "Edge", SimpleNamespace(RISING=1), raising=False)
    monkeypatch.setattr(pystim3, "VoltageUnits", SimpleNamespace(VOLTS=1), raising=False)
    with pytest.raises(pystim3.CircuitError, match="holds only"):
        ps.load_and_arm()
    assert ("start",) not in circuit.events


# --- Start Acquisition saves its data -----------------------------------------------------


def test_start_acquisition_makes_the_run_directory_and_saves(tmp_path, monkeypatch):
    # bug: acquire() replaced its mode ("collect") with the protocol's presentation mode, so
    # no run directory or file date was set, and every save failed: no data were saved
    import atexit
    import datetime

    from pyabr3 import pyabr_gui

    from pyabr3 import run_log

    pg.mkQApp("test")
    messages = []
    monkeypatch.setattr(pyabr_gui.MBox, "MessageBox", lambda message, title="", **kwargs: messages.append(message))
    log_file = run_log.start_logging([tmp_path.parent / f"{tmp_path.name}_logs"])
    prog = pyabr_gui.PyABR("test")
    atexit.unregister(prog.quit)
    prog.get_data_paths = lambda: {"scratch": str(tmp_path)}
    prog.ptreedata.child("Data Path").setLimits(["scratch"])
    prog.ptreedata.child("Data Path").setValue("scratch")
    prog.ptreedata.child("Subject Data", "Subject ID").setValue("N999")
    prog.threadpool.start = lambda fn: None  # the presenter is not started: nothing is played

    prog.acquire(mode="collect")
    prog.TrialTimer.stop()

    today = datetime.date.today().isoformat()
    protocol = Path(prog.current_protocol).stem
    assert messages == []
    assert prog.run_directory == tmp_path / f"{today}-N999_000" / protocol
    assert prog.run_directory.is_dir()
    prog.PS.acquisition_points = 100
    assert prog.update_ABR(np.array([np.ones(100), np.ones(100)]), 0, 1) is True
    stimulus = prog.protocol["protocol"]["stimulustype"]
    saved = prog.run_directory / f"{today}_{stimulus}_000_001.p"
    with open(saved, "rb") as fh:
        assert pickle.load(fh)["subject_data"]["Subject ID"] == "N999"

    # Test Acquisition saves nothing and makes no directory
    before = sorted(tmp_path.rglob("*"))
    prog.acquire(mode="test")
    prog.TrialTimer.stop()
    prog.update_ABR(np.array([np.ones(100), np.ones(100)]), 0, 1)
    assert sorted(tmp_path.rglob("*")) == before

    # the run log says what was started, where the data went, and what was written
    prog.stop()
    run_log.stop_logging()
    text = log_file.read_text()
    assert f"found {prog.hardware!r}" in text  # the hardware found at startup
    assert f"Start Acquisition: protocol {prog.current_protocol!s}" in text
    assert f"Subject ID 'N999', data path 'scratch' = {tmp_path!s}; saving in {prog.run_directory!s}" in text
    assert f"Saved {saved!s} (" in text
    assert "nothing will be saved" in text
    assert "Stop pressed (test acquisition: nothing saved)" in text
    prog.win.close()
