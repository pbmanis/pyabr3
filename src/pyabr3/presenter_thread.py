
import time
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from pyqtgraph import reload as reload
from pyqtgraph.Qt.QtCore import QObject, pyqtSignal, pyqtSlot

from pyabr3 import convert_nested_ordered_dict as convert_nested_ordered_dict
from pyabr3 import protocol_reader as protocol_reader
from pyabr3 import pystim3 as pystim3
from pyabr3 import run_log
from pyabr3 import sound as sound  # for waveform generation


THREAD_PERIOD = 20  # thread period, in msec
MAX_RETRIES = 3  # repeats of a trial when the sweep is not read properly

MAX_CLICK = 105.1  # SPL for maximum click

class Presenter(QObject):  # (QtCore.QRunnable):
    """
    Presenter thread class
    Inherits from QObject to handle the presentation thread setup and signals.

    Sent signals are:

        finished
            No data
        error
            tuple (exctype, value, traceback.format_exc() )
        result
            object data returned from processing, anything
        mode_status
            status of the flags
        data_ready: a signal with the result data from the A/D converter
        progress:
            a signal with the current stimulus information.


    received signals/slots:
        setWaveforms
        Pause
        Resume
        Stop


    """

    # define the signals.

    signal_finished = pyqtSignal()  # protocol is ALL done
    signal_error = pyqtSignal(tuple)  # protocol has errored
    signal_hardware_error = pyqtSignal(str)  # the circuit is not set up as needed: message
    signal_data_ready = pyqtSignal(
        np.ndarray, int, int
    )  #  returns 2 channels in the array, then the wave number and trial counter
    signal_repetitions_done = pyqtSignal()
    signal_paused = pyqtSignal()  # status of running: paused or not
    signal_stop = pyqtSignal()  # stop protocol entirely

    signal_progress = pyqtSignal(
        str, int, int, int, int, float, float
    )  # update display of progress. Pass name, wave count, nwaves, rep count, nreps, db and fr
    signal_mode_status = pyqtSignal(str)  # notify changes in mode

    def __init__(self, parameters=None):  # fn, *args, **kwargs):

        super(Presenter, self).__init__()

        # Flags
        self._finished = False
        self._error = False
        self._paused = False
        self._running = False
        self._quit = False

        self._waveloaded = False
        self.wavedata = None
        self.wavetype = None
        self.protocol = None
        self.chdata = None
        self.parameters = parameters
        self.wave_counter = 0
        self.repetition_counter = 0
        self.n_repeats = 0  # trials repeated because of a bad sweep, in this run

    @pyqtSlot()
    def run(self):
        """
        Initialize the runner function with passed args, kwargs.

        Within this function, we present successive stimuli.
        When the stimulus list is exhausted, we set the
        _finished signal and flag and return

        Calling the slot "setWaveforms" sets up and starts the acquisiton sequence.

        Bug: after the last stimulus the loop went on to the "Running" branch, so Mode
        alternated between Finished and Running. It now waits while finished.

        Bug: only CircuitError was caught, so any other exception ended this loop silently
        (the traceback went only to the console): presentation and saving stopped with no
        message, and signal_error was never sent. Now any exception is logged with its
        traceback (pyabr3/run_log.py), the run is stopped, and signal_error sends
        (exc_type, exc_value, exc_traceback, "acquisition") to the GUI, which tells the user
        (PyABR.thread_error, error_report.py). 2026-12-10.

        """
        self._running = True
        self.wave_counter = 0
        while True:  # while running, keep processing
            time.sleep(float(THREAD_PERIOD / 1000.0))  # Short delay to prevent excessive CPU usage
            # State management:
            if self._quit:  # this is the only way to exit the thread.
                return  # the final return (ends the thread)
            if not self._running:
                # always notify our state
                self.signal_mode_status.emit("Waiting to start")
                continue
            if self._finished:
                self.signal_mode_status.emit("Finished")
                continue
            if self._paused:
                self.signal_mode_status.emit("Paused")
                continue
            if not self._waveloaded:
                self.signal_mode_status.emit("No wave loaded")
            # running
            if self._running and not self._paused:
                self.signal_mode_status.emit("Running")
                try:
                    self.next_stimulus()
                except pystim3.CircuitError as e:
                    # a hardware setup problem: repeating the trial cannot fix it, so stop
                    print(f"Presenter: circuit error: {e!s}")
                    run_log.log.error(f"Presenter: circuit error: {e!s}")
                    self._running = False
                    self.signal_hardware_error.emit(str(e))
                    continue
                except Exception as e:  # anything else: stop, and tell the GUI (see the docstring)
                    run_log.log.error(
                        f"Presenter: error at wave {self.wave_counter}, repetition {self.repetition_counter}",
                        exc_info=True,
                    )
                    self._running = False
                    self.signal_error.emit((type(e), e, e.__traceback__, "acquisition"))
                    continue
                time.sleep(self.protocol["stimuli"]["stimulus_period"])

    def retrieve_data(self) -> bool:
        """
        Get the sweep from the hardware and send it to the main program.

        Bug: empty or short sweeps were passed on to update_ABR, whose return value is
        lost (queued signal), so they could not be repeated. A bad sweep (None from
        pystim3.retrieveRP21_inputs) is now not emitted; we return False so the caller
        can repeat the trial.

        Return
        ------
            True if good data were emitted, False if the trial must be repeated.
        """
        res = self.sound_class.retrieveRP21_inputs()
        if res is None:
            print("Presenter: bad sweep from RP2.1, not sent")
            return False
        self.chdata = np.array(res)
        self.signal_data_ready.emit(self.chdata, self.wave_counter, self.repetition_counter)
        return True

    def next_stimulus(self):
        """
        Play the next stimulus in the sequence and collect data.
        for nreps. When done, return the acquired data.

        This is done for each entry in the wave_matrix (wave_counter),
        and each entry is repeated n_repetition times.
        Each repetition is returned via a signal to the main program.

        """
        # print(
        #     f"next stim, wave count: {self.wave_counter:d}/{self.n_waves} "
        #     + f"repetition count: {self.repetition_counter:d}/{self.n_repetitions:d}"
        # )
        # print("    self._running: ", self._running)
        if not self._running or self.wavetype is None or not self._waveloaded:
            print("Presentation runner is missing something")
            return None, None

        if self.repetition_counter >= self.n_repetitions:
            self.wave_counter += 1
            self.repetition_counter = 0  # reset reps
            if self.wave_counter < self.n_waves:
                self.signal_repetitions_done.emit()
        if self.wave_counter >= self.n_waves:
            self.signal_finished.emit()
            self._finished = True
            return
        self.repetition_counter += 1
        if len(self.wavekeys[0]) > 2:
            sec_key = self.wavekeys[self.wave_counter][2]
        else:
            sec_key = 0.0
        self.signal_progress.emit(
            self.wavetype,
            self.wave_counter,
            self.n_waves,
            self.repetition_counter,
            self.n_repetitions,
            self.wavekeys[self.wave_counter][1],
            sec_key,
        )
        for attempt in range(MAX_RETRIES + 1):
            if self._present_once():
                return
            where = f"wave {self.wave_counter:d}, rep {self.repetition_counter:d}"
            if attempt < MAX_RETRIES:
                self.n_repeats += 1
                print(
                    f"Presenter: {where}: bad sweep (attempt {attempt + 1:d} of "
                    f"{MAX_RETRIES + 1:d}); REPEATING THE TRIAL "
                    f"({self.n_repeats:d} repeat(s) so far in this run)"
                )
            else:
                print(f"Presenter: {where}: bad sweep (attempt {attempt + 1:d} of {MAX_RETRIES + 1:d})")
        print("Presenter: too many bad sweeps; TRIAL SKIPPED")
        self.signal_mode_status.emit("Trial skipped: no data from RP2.1")

    def _present_once(self) -> bool:
        """
        Present the current stimulus once and retrieve the response.

        Bug: a sweep that was not read properly was still counted as a trial, so
        fewer good trials were acquired than specified. next_stimulus now repeats the
        presentation (up to MAX_RETRIES) until this returns True, and the data are
        only emitted for good sweeps (see retrieve_data, and pystim3._acquire_sweep).

        Return
        ------
            True if good data were acquired and emitted, False if the trial must be repeated.
        """
        if self.wavetype in ["click", "tonepip"]:
            """
            present clicks and tone pips. Here, we use multiple waveforms in the array
            wave_matrix, and use the attenuation setting to adjust the attenuators.
            This is the "old way" of doing things - one intensity and frequency at
            a time.
            """
            if self.wave_counter >= self.n_waves:
                self.retrieve_data()
                self.signal_finished.emit()
                self._finished = True
                self._running = False
                return True
            entry = self.wave_matrix[self.wavekeys[self.wave_counter]]
            wave = entry["sound"]
            attn = entry["attenuation"][0]

            if "sound_right" in entry:  # the binaural modes
                # left wave and attenuation on ao0/PA5, right wave and attenuation on ao1/PA5_2
                self.sound_class.play_sound(
                    wave,
                    entry["sound_right"],
                    attns=entry["attenuation"],
                    two_channel=True,
                )
            else:
                self.sound_class.play_sound(
                    wave,
                    wave,
                    attns=[attn, attn],  # set both attenuators
                )
            return self.retrieve_data()

        else:  # all other stimuli.
            """
            Present a single waveform that contains many stimulus frequencies
            and levels in one sweep, but many times. 
            All presentation is done with a single attenuation that is 
            calculated to provide the best dynamic range of the DAC output
            given the range of individual frequency levels that need to be
            accomodated. 
            Note that the db value that appears in the wave key is the
            same as the attenuation value.
            """

            attn = np.min([w[1] for w in self.wave_matrix.keys()])
            wave = self.wave_matrix[self.wavekeys[0]]["sound"]
            # print("wave keys: ", self.wavekeys)
            # attn = self.wavekeys[self.wave_counter][1]  # ]["attenuation"][0]
            self.sound_class.play_sound(
                wave, wave,attns=[attn, attn]
            )
            return self.retrieve_data()

    @pyqtSlot()
    def setWaveforms(self, wave: dict, protocol: dict, sound_presentation_class: object):
        """setWaveforms get the waveforms and protocol, and start the acquisition
        by setting self._running to True

        Parameters
        ----------
        wave : dict
            the wave matrix data
        protocol : dict
            the protocol dictionary that describes how the acquistion and
            stimulation should proceed
        sound_presentation_class : python function
            The class that will be called to present the sound through
            the hardware. Typically, this will be an object of type
            PyStim from pystim.py
        """
        # get the data we need and trigger the stimulus/acquisition.
        self._running = False
        self._finished = False  # the run loop is reused between acquisitions
        self.sound_class = sound_presentation_class
        self.wave_matrix = wave
        self.protocol = protocol
        self.wavekeys = list(self.wave_matrix.keys())
        self.wave_counter = 0  # reset counter of the waveforms
        self.repetition_counter = 0
        self.n_repeats = 0
        self.wavetype = self.wavekeys[0][0]  # get the first key of the first waveform.
        self.n_waves = len(self.wavekeys)
        self.n_repetitions = self.protocol["stimuli"]["nreps"]
        self._waveloaded = True
        self._running = True

    @pyqtSlot()
    def pause(self):
        # pause the thread
        if self._running:
            self._paused = True  # set True to cause the thread to skip
        # the stimulus presentations.

    @pyqtSlot()
    def resume(self):
        # resume stimulation
        if self._running and self._paused:
            self._paused = False

    @pyqtSlot()
    def stop(self):
        # stops stimulation, and
        self._running = False  # stops running
        self._paused = False  # also kills ability to resume.

    @pyqtSlot()
    def finished(self):
        self._finished = True
        self.signal_finished.emit()  # send a signal

    @pyqtSlot()
    def end_thread(self):
        """
        Stop the thread from running.
        This is needed at the end of the program to terminate cleanly.
        """
        self._paused = False  # resume if paused
        self._running = False  # set running False
        self.signal_finished.emit()  # send a signal

    @pyqtSlot()
    def quit(self):
        self._running = False
        self._quit = True
        self.signal_finished.emit()  # send a signal