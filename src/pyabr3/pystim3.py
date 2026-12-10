"""
pystim3: a Python Class for interacting with various bits of hardware to produce sounds and
record signals.

The audio output hardware can be one of:
1. A National Instruments DAC card
2. system sound card
3. RP2.1 from Tucker Davis
4. RZ5D from Tucker Davis


If the NI DAC is available, TDT system 3 hardware is assumed as well for the
attenuators (PA5) and an RP2.1. or RZ5D. We don't use the RP2.1 for sound generation.
The RZ5D is limited by a 48 kHz maximum output rate, and thus to less than stimului 
with components at a maximum of 24 kHz. It is not suitable for the higher frequency sounds 
tht might be required for some small animal (mouse) ABRs.

Hardware on the Manis Lab Rig 5 (ABR) system includes:
RP2.1 (vintage)
RZ5D
NI6371 (high speed 4 channel 16-bit dac)
2 x PA5 attenuators

If the system sound card is used, stimuli are generated. This is used only for testing.

12/2024:
Switch to use tdtpy for TDT system control. This resulted in some significant
changes in approach.

12/17/2008-2024 Paul B. Manis, Ph.D.
UNC Chapel Hill
Department of Otolaryngology/Head and Neck Surgery
Supported by NIH Grants DC000425, DC004551 and DC015093 to PBM.
Tessa J. Ropp, Ph.D. also contributed to the development of this code.

Refactored and modified version, includes access to RZ5D to help synchronize acquisition.
August, 2017 and later.

The Python requirements are listed in the requirements.txt file in the root directory of the repository.
Other requirements include:
nidaqmx for Python (https://nidaqmx-python.readthedocs.io/en/latest/)
pyaudio (https://people.csail.mit.edu/hubert/pyaudio/, or more recent versions; only for testing
when other hardware is not available).
TDT rco/rcx/rpx files for the TDT system. These are/were created with RPvdsEx, and should
reside in the tdt_circuits directory of the repository (not named "tdt", which would shadow the
tdtpy package). The .rco files are compiled versions of the
rcx files, and are used by the RP2.1 and RZ5D systems to control the hardware.

"""

"""
Old:
    (TDT manual system 3): 
    Sweep Control
    To use the sweep control circuit constructs the following names are required:
    zSwPeriod: The period of the sweep duration. This is set in OpenWorkbench
    and can not be modified during block acquisition.
    If it is necessary to change this value during the experiment, an
    *asynchronous next sweep control circuit* construct should be used
     See Asynchronous Next Sweep Control, page 324 for more information.
    317
    OpenEx User's Guide
    318
    zSwCount: The maximum number of sweeps before the signal is terminated.
    If this requires manual or external control, the value should be set to -1 through the OpenWorkbench protocol.

"""

import ctypes
from dataclasses import dataclass, field
from pyqtgraph.Qt.QtCore import QMutex
from pathlib import Path
import platform
import struct
import time
import numpy as np

SWEEP_POLL_S = 0.005  # polling interval (s) while waiting for the RP2.1 sweep to fill
DATA_READY_SETTLE_S = 0.002  # wait (s) after data_ready for the last samples to be stored
DATA_READY_RESET_S = 0.05  # time (s) allowed for the reset trigger to clear data_ready
DATA_READY_CLEAR_S = 0.1  # time (s) allowed for the start trigger to clear data_ready
MAX_TRAILING_ZEROS = 16  # a sweep ending in more exact zeros than this was not filled
CIRCUIT_TAGS = ("sampled_wave", "sampled_wave_n", "data_ready", "compare_count")  # the abr circuit needs


RECORD_BLOCK = 1024  # a record is a whole number of blocks of this many samples


def recording_points(duration: float, sample_rate: float, block_size: int = RECORD_BLOCK) -> int:
    """Samples recorded for a waveform of this duration (s): duration * sample_rate, rounded
    up to a whole multiple of block_size. For example 1.2 s at 24414.0625 Hz is 29297
    samples, so 29696 (29 blocks)."""
    points = waveform_samples(duration, sample_rate)
    return int(np.ceil(points / block_size)) * block_size


def waveform_samples(duration: float, sample_rate: float) -> int:
    """The number of samples in a waveform of this duration (s), rounded up. A tolerance of a
    millionth of a sample keeps a duration that is exactly a whole number of samples (such as
    the longest that fits in a buffer) from being rounded up by floating point error."""
    return int(np.ceil(duration * sample_rate - 1e-6))


def longest_recording(capacity: int, sample_rate: float, block_size: int = RECORD_BLOCK) -> float:
    """The longest waveform (s) whose record fits in a buffer of capacity samples: the
    largest whole number of blocks that fits, divided by the sample rate. A buffer of
    26624 samples holds 1.0905 s at 24414.0625 Hz; one of 256000 holds 10.486 s."""
    return (capacity // block_size) * block_size / sample_rate


def buffer_too_small_message(needed: int, capacity: int, sample_rate: float, duration=None) -> str:
    """The message for a record that does not fit in the buffer of the circuit, with the
    calculation, so that the user can see what to change."""
    longest = longest_recording(capacity, sample_rate)
    sweep = (
        f"a waveform of {duration:.3f} s at {sample_rate:.4f} Hz is "
        f"{waveform_samples(duration, sample_rate):d} samples, rounded up to a multiple of "
        f"{RECORD_BLOCK:d}: "
        if duration is not None
        else ""
    )
    return (
        f"The recording does not fit in the buffer of the RP2.1 circuit: {sweep}the sweep "
        f"needs {needed:d} samples ({needed / sample_rate:.4f} s), but the buffer "
        f"'sampled_wave' holds only {capacity:d} samples ({capacity / sample_rate:.4f} s). "
        "The size of the buffer is set when the circuit is designed (the Size of the SerStore "
        "in RPvdsEx), not by the program. Either make the protocol's wave_duration "
        f"{np.floor(longest * 1000.0) / 1000.0:.3f} s or less (at this sample rate), or make "
        f"the SerStore at least {needed:d} samples (words) in the circuit, if the RP2.1 memory "
        "allows. See the Recording section of the manual."
    )


class CircuitError(IOError):
    """The RP2.1 circuit does not behave as the acquisition needs (missing tags, or the
    sweep-done flag is not reset by the start trigger). It is a hardware setup problem,
    not a bad sweep that a repeat would fix."""

# Check for the system we are running on, and what hardware/software is available.
opsys = platform.system()
nidaq_available = False
if opsys in ["nt", "Windows"]:
    try:
        print("Attempting import of nidaqmx")
        import nidaq.nidaq as nidaq
        import nidaqmx
        from nidaqmx.constants import AcquisitionType, Edge, VoltageUnits

        nidaq_available = True
        print("    nidaq, nidaqmx and nidaqmx.constants were imported ok.")
        print("\nAttempting import of tdtpy")
        import tdt

        print(f"    tdtpy {tdt.__version__} was imported ok from {tdt.__file__}")

    except Exception as err:
        # Bug: a bare "except:" replaced the real error with a generic message, so a
        # failure on the rig (e.g. a numpy 2 incompatibility in tdtpy) could not be found.
        # Fix: report the original exception and chain it.
        raise ImportError(
            f"Some required imports failed ({type(err).__name__}: {err}) - check the "
            "system and the installation of the required packages"
        ) from err

# The system sound card is used when the NI card is not available, and on Windows
# when the configuration asks for "soundcard" (config/abrs_test.cfg); see find_hardware.
import pyaudio


#  RZ5D State flags when using Synapse
RZ5D_Idle = 0
RZ5D_Preview = 2
RZ5D_Standby = 1
RZ5D_Run = 3

# default input and output rates for the sound card and NI card
def_soundcard_outputrate = 44100
def_soundcard_inrate = 44100
def_NI_outputrate = 500000


# define empty list function for dataclasses
def defemptylist():
    return []


@dataclass
class Stimulus_Status:
    """
    Create data structure for the status of the stimulus generator
    """

    controller: object = None
    running: bool = False
    stimulus_count: int = 0
    done: bool = False
    index: int = 0
    debugFlag: bool = False
    NI_devicename: str = ""
    NIDAQ_task: object = None
    RP21_proj: object = None
    required_hardware: list = field(default_factory=defemptylist)
    hardware: list = field(default_factory=defemptylist)
    max_repetitions: int = 10


class Stimulus_Parameters:
    """
    Data structure for the stimulus parameters,
    populated with some default values
    The defaults need to be checked, as the hardware
    setup should have instantiated them at their correct values.
    """

    NI_out_sampleFreq: float = def_NI_outputrate
    RP21_out_sampleFreq: float = 0.0
    RP21_in_sampleFreq: float = 0.0
    RP21_TriggerSource: str = "B"
    # A trigger that resets data_ready, fired before the start trigger, for a circuit whose
    # start trigger does not reset it. None: the start trigger alone is expected to reset it.
    RP21_ResetTrigger: str | None = None
    RZ5D_in_sampleFreq: float = 24410.0
    RZ5D_out_sampleFreq: float = 24410.0
    soundcard_out_sampleFreq: float = def_soundcard_outputrate
    soundcard_in_sampleFreq: float = def_soundcard_inrate
    atten_left: float = 120.0
    atten_right: float = 120.0


class PyStim:
    """PyStim class: a class to control the stimulus generation and data acquisition"""

    def __init__(
        self,
        required_hardware=["Soundcard"],
        ni_devicename: str = "Dev1",
        controller=None,
        acquisition_mode: str = "abr",
    ):
        """
        During initialization, we identify what hardware is available.

        Parameters
        ----------
        required_hardware : list : (Default: ['Soundcard'])
            A list of the names of devices we expect to be able to use
            For example: ['PA5', 'NIDAQ', 'RZ5D'] for an attenuator, an NI
            card (for DAC output) and the TDT RZ5D DSP unit. other combinations
            are possible (but not all have been tested or are useful)
        nidevicename : str (Default: 'dev1')
            The device name for the NI device we will use. Get this from
            the NIDAQmx system configuration utility that is provided by National Instruments.
        controller : object
            The parent class that provides the controls.
        acquisition_mode: str
            Either 'abr' or 'calibration'
        """

        self.State = Stimulus_Status()  # create instance of each data structure (class)
        self.State.required_hardware = required_hardware  # save the caller data
        self.State.NI_devicename = ni_devicename
        self.State.controller = controller
        self.Stimulus = Stimulus_Parameters()  # create an instance of the stimulus

        self.PA5 = None  # attenuator for the left (free-field) path: ao0
        self.PA5_2 = None  # attenuator for the right path: ao1 (binaural modes only)
        self.find_hardware(
            acquisition_mode=acquisition_mode
        )  # look for the required hardware and make sure we can talk to it.
        self.trueFreq = None
        self.ch1 = None  # These will be arrays to receive the a/d sampled data
        self.ch2 = None
        self.audio = None  # pyaudio object  - get later
        self.State.NIDAQ_task = None  # nidaq task object - get later
        self.stim_mutex = QMutex()

    def find_hardware(self, acquisition_mode="abr", verbose: bool = False):
        """
        Find the required hardware on the system.
        For non-windows systems, this just finds the system soundcard for testing
        Otherwise it looks for the requested hardware.
        Populates the available hardware in the list self.State.hardware.

        Parameters
        ----------
        None

        """
        if (
            opsys in ["Darwin", "Linux"] or nidaq_available is False
        ):  # If we are not on a Windows system, just set up soundcard
            print(f"Found operation system: {opsys}; We only support the sound card")
            self.setup_soundcard()
            self.State.hardware.append("Soundcard")
            #  TODO: check for other sound card sample rates, and use the maximum rate
            # or a specified rate from the configuration file.
        elif opsys == "Windows":
            # Bug: on a Windows computer with NI-DAQmx installed, a configuration asking
            # for the sound card (config/abrs_test.cfg: ["soundcard"]) found no output
            # hardware, so "python main.py test" failed ("No Valid OUTPUT hardware found").
            # Fix: honor "soundcard" here; pyaudio is now always imported (top of file).
            if any(h.lower() == "soundcard" for h in self.State.required_hardware):
                self.setup_soundcard()
                self.State.hardware.append("Soundcard")
            if "NIDAQ" in self.State.required_hardware:  #  and self.setup_nidaq():
                self.State.hardware.append("NIDAQ")
                # self.setup_nidaq()



            if "RP21" in self.State.required_hardware:
                assert acquisition_mode in ["abr", "calibrate"]
                print("looking for RP21")

                if acquisition_mode == "abr":
                    try:
                        self.RP21_proj = tdt.DSPProject(interface="USB")
                    except:
                        raise ValueError("Unable to connect to device")
                    if self.setup_RP21(
                        # "c:\\TDT\\OpenEx\\MyProjects\\Tetrode\\RCOCircuits\\tone_search.rcx"
                        "c:\\users\\experimenters\\desktop\\pyabr3\\tdt_circuits\\abrs_v3.rcx",
                        acquisition_mode="abr",
                    ):
                        self.State.hardware.append("RP21")
                    else:
                        print("RP21 expected, but was not found")
                        raise NotImplementedError("RP21 expected, but was not found")
                # elif acquisition_mode == "calibrate":
                #     if self.setup_RP21(
                #         "c:\\Users\\experimenters\\Desktop\\pyabr3\\tdt_circuits\\mic_record.rcx",
                #         acquisition_mode="calibrate"):
                #         self.State.hardware.append("RP21")
                #     else:
                #         print("RP21 expected, but was not found")
                #         raise NotImplementedError("RP21 expected, but was not found")

                else:
                    raise ValueError(
                        f"RP21 acquisition mode must be 'abr' or 'calibrate'; got: '{acquisition_mode:s}'"
                    )
            if "PA5" in self.State.required_hardware and self.setup_PA5():
                self.State.hardware.append("PA5")
            # a second attenuator, for the right path, is requested only for binaural modes
            if "PA5_2" in self.State.required_hardware:
                if self.setup_PA5(devnum=2):
                    self.State.hardware.append("PA5_2")

            if "RZ5D" in self.State.required_hardware:
                self.setup_RZ5D()  # raises NotImplementedError: RZ5D is not supported
        else:
            raise NotImplementedError("Unknown operating system: {opsys}")

        print("Hardware found: ", self.State.hardware)

    def getHardware(self):
        """getHardware: get some information about the hardware setup

        Returns
        -------
        tuple
            The hardware state data
            the current output and input sample rates

        Raises
        ------
        ValueError
            if not valid hardware is in the State list of hardware.
        """
        # print("Hardware: self.state.hardware: ", self.State.hardware)
        if "NIDAQ" in self.State.hardware:
            sfout = self.Stimulus.NI_out_sampleFreq
        elif "RP21" in self.State.hardware:
            sfout = self.Stimulus.RP21_out_sampleFreq
        elif "Soundcard" in self.State.hardware:
            sfout = self.Stimulus.soundcard_out_sampleFreq
        else:
            raise ValueError("pystim3.getHardware: No Valid OUTPUT hardware found")
        if "RP21" in self.State.hardware:
            sfin = self.Stimulus.RP21_in_sampleFreq
        elif "Soundcard" in self.State.hardware:
            sfin = self.Stimulus.soundcard_in_sampleFreq
        else:
            raise ValueError("pystim3.getHardware: No Valid INTPUT hardware found")
        return (self.State.hardware, sfin, sfout)

    def reset_hardware(self):
        """
        Reset the hardware to initial state
        """
        # RZ5D/SynapseAPI support is disabled: see setup_RZ5D.
        # if "RZ5D" in self.State.hardware:
        #     if self.RZ5D is not None:
        #         self.RZ5D.setModeStr("Idle")
        if "PA5" in self.State.hardware:
            if self.PA5 is not None:
                self.PA5.SetAtten(120.0)
        if "PA5_2" in self.State.hardware:
            if self.PA5_2 is not None:
                self.PA5_2.SetAtten(120.0)
        if "RP21" in self.State.hardware:
            if self.RP21_circuit is not None:
                self.RP21_circuit.stop()
        # if "NIDAQ" in self.State.hardware:  # not needed - using inside context manager
        #     if self.State.NIDAQ_task is not None:
        #         self.State.NIDAQ_task.close()
        # if "pyaudio" in self.State.hardware:  # not needed - using context manager
        #     if self.audio is not None:
        #         self.audio.terminate()

    def setup_soundcard(self):
        if self.State.debugFlag:
            print(
                "pystim:setup_soundcard: Your OS or available hardware only supports a standard sound card"
            )
        self.State.hardware.append("pyaudio")

    def setup_nidaq(self):
        # get the drivers and the activeX control (win32com)
        self.NIDevice = nidaqmx.system.System.local()
        self.NIDevicename = self.NIDevice.devices.device_names
        self.Stimulus.NI_out_sampleFreq = def_NI_outputrate  # output frequency, in Hz
        return True

    def show_nidaq(self):
        """
        Report some information regardign the nidaq setup
        """
        print("pystim:show_nidaq found the follwing nidaq devices:")
        print(f"    {self.NIDevice.devices.device_names:s}")
        # print ("devices: %s" % nidaq.NIDAQ.listDevices())
        print("    ", self.NIDevice)
        print(
            f"\nAnalog Output Channels: {self.NIDevice.devices[self.NIDevicename].ao_physical_chans.channel_names}"
        )

    def setup_PA5(self, devnum=1):
        """
        Set up the ActiveX connection to one TDT PA5 attenuator

        Parameters
        ----------
        devnum : int (default = 1)
            The device number to connect to for the attenuator.
            1 is the left (free-field) path, self.PA5; 2 is the right path, self.PA5_2.
        """
        if devnum not in (1, 2):
            raise ValueError(f"pystim3.setup_PA5: devnum must be 1 or 2, not {devnum!r}")
        try:
            pa5 = tdt.util.connect_pa5(interface="USB", device_id=devnum)
        except Exception as e:
            if devnum == 1:
                raise
            raise IOError(f"A second PA5 (USB device 2) is needed for binaural modes: {e!s}")
        pa5.SetAtten(120.0)  # set all attenuators to maximum attenuation
        if devnum == 1:
            self.PA5 = pa5
        else:
            self.PA5_2 = pa5
        return True

    def setup_RP21(self, rcofile: str = "", acquisition_mode="abr"):
        """
        Make an ActiveX connection to theTDT RP2.1 Real-Time Processor through tdtpy
        and load the RCX file.

        Parameters
        ----------
        rcofile : str (default : '')
            The RCX file to connect to. Must be the full path.
        acquisition_mode : str (default : 'abr')
            The acquisition mode to use. Either 'abr' or 'calibrate'
        """
        if self.State.debugFlag:
            print("Setting up RP21")
        self.RP21_rcxfile = rcofile
        if not Path(self.RP21_rcxfile).is_file():
            raise FileNotFoundError(
                f"The required RP2.1 RCX file was not found \n    (Looking for {self.RP21_rcxfile})"
            )

        self.RP21_circuit = self.RP21_proj.load_circuit(self.RP21_rcxfile, "RP2")
        if acquisition_mode == "abr":
            missing = [tag for tag in CIRCUIT_TAGS if tag not in self.RP21_circuit.tags]
            if len(missing) > 0:
                raise CircuitError(
                    f"The circuit {self.RP21_rcxfile!s} does not have the tag(s) "
                    f"{', '.join(missing)}, which the ABR acquisition needs (the latched "
                    f"sweep-done flag is in abrs_v3.rcx)."
                )
            self.samp_cof_flag = 2  # set for 24 kHz
        elif acquisition_mode == "calibrate":
            self.samp_cof_flag = 5
        else:
            raise ValueError(
                f"Acquistion mode must be either 'abr' or 'calibrate', got '{acquisition_mode:s}'"
            )
        self.samp_flist = [
            6103.5256125,
            12210.703125,
            24414.0625,
            48828.125,
            97656.25,
            195312.5,
        ]
        if self.samp_cof_flag > 5 or self.samp_cof_flag < 0:
            raise ValueError("RP2.1 sample rate flag is out of bounds: [0, 5]", self.samp_cof_flag)
        self.RP21_circuit.convert(self.samp_flist[self.samp_cof_flag], "fs", "nPer")

        # set the input and output sample frequencies to the same value
        self.Stimulus.RP21_out_sampleFreq = self.samp_flist[self.samp_cof_flag]
        self.Stimulus.RP21_in_sampleFreq = self.samp_flist[self.samp_cof_flag]
        print("RP2.1 set up, in samp freq = ", self.Stimulus.RP21_in_sampleFreq)
        return True

    def show_RP21(self):
        """
        TODO: maybe report RP2.1 info: cof rate, loaded circuit, sample freqs
        """
        pass

    def setup_RZ5D(self):
        """The RZ5D (through TDT's SynapseAPI) is not supported.

        Bug: this called tdt.SynapseAPI(), which belongs to TDT's "tdt" package on PyPI,
        not to tdtpy (also imported as "tdt"), so it always failed with AttributeError,
        reported as "RZ5D not found". Both packages cannot be installed together.
        Fix: the RZ5D code is commented out, kept in case the RZ5D is used later. The
        RZ5D's DAC is too slow for the stimuli, which is why the NI card is used.
        Also changed: the calls in find_hardware, reset_hardware and cleanup in this file.
        """
        raise NotImplementedError("pystim3: the RZ5D (SynapseAPI) is not supported")

    # RZ5D/SynapseAPI support, disabled (see setup_RZ5D). To restore, install TDT's
    # SynapseAPI under a name that does not clash with tdtpy's "tdt".
    #
    # def setup_RZ5D(self):
    #     try:
    #         self.RZ5D = tdt.SynapseAPI()
    #         if self.RZ5D.getModeStr() != "Idle":
    #             self.RZ5D.setModeStr("Idle")
    #         return True
    #     except:
    #         raise IOError("pystim.setup_RZ5D: RZ5D requested, but not found")
    #
    # def get_RZ5D_Params(self):
    #     self.RZ5DParams = {}  # keep a local copy of the parameters
    #     self.RZ5DParams["device_name"] = self.RZ5D.getGizmoNames()
    #     self.RZ5DParams["device status"] = self.RZ5D.getModeStr()
    #
    # def show_RZ5D(self):
    #     print("Device Status: {0:d}".format(self.RZ5DParams["device_status"]))
    #
    # def get_RZ5D_Mode(self):
    #     return self.RZ5D.getModeStr()
    #
    # def RZ5D_close(self):
    #     if self.RZ5D.getModeStr() != "Idle":
    #         self.RZ5D.setModeStr("Idle")

    def cleanup_NIDAQ_RP21(self):
        self.stim_mutex.lock()
        try:
            if "PA5" in self.State.hardware:
                self.setAttens()  # attenuators down (there is noise otherwise)
        except:
            pass

        if "RP21" in self.State.hardware:
            self.RP21_circuit.stop()  # self.RP21.Halt()

        self.stim_mutex.unlock()

    # internal debug flag to control printing of intermediate messages
    def debugOn(self):
        self.State.debugFlag = True

    def debugOff(self):
        self.State.debugFlag = False

    def setAttens(self, atten_left=120.0, atten_right=120.0):
        """Set the attenuators of the left (PA5, ao0) and right (PA5_2, ao1) paths.
        The right one is set only when a second PA5 is in use (binaural modes), so with
        one attenuator atten_right is ignored, as it always was.
        """
        if "PA5" in self.State.hardware:
            self.PA5.SetAtten(atten_left)
        if "PA5_2" in self.State.hardware:
            self.PA5_2.SetAtten(atten_right)

    def _compute_out_sampling_info(
        self, nstim_wave: int, postduration: float, out_sampleFreq: float
    ):
        self.stim_dur = postduration + nstim_wave / float(out_sampleFreq)
        self.t_stim = np.linspace(0, nstim_wave / out_sampleFreq, nstim_wave)
        self.stimulus_points = int(self.stim_dur / float(out_sampleFreq))


    def _update_output_points(self, out_sampleFreq:float):
        self.stim_dur = self.rec_dur
        self.stimulus_points = int(self.stim_dur/float(out_sampleFreq))
        self.t_stim = np.linspace(0, self.stimulus_points / out_sampleFreq, self.stimulus_points)


    def _compute_in_sampling_info(self, in_sampleFreq: float, out_sampleFreq: float, block_size: int=1024):
        # dur = postduration + n_wave / float(self.Stimulus.RP21_out_sampleFreq)
        
        if self.stim_dur is None:
            raise ValueError("Stimulus duration must be st before computing acquisition points")
        # a whole number of blocks (of 1024 points)
        self.acquisition_points = recording_points(self.stim_dur, in_sampleFreq, block_size)
        self.rec_dur = self.acquisition_points/in_sampleFreq
        self.t_record = np.linspace(
            0,
            self.rec_dur,
            self.acquisition_points,
        )
        self._update_output_points(out_sampleFreq = out_sampleFreq)

    def play_sound(
        self,
        wavel,
        waver=None,
        postduration=0.000,
        attns=[20.0, 20.0],
        two_channel: bool = False,
    ):
        """
        play_sound sends the sound out to an audio device.
        In the absence of NI card, and TDT system, we (try to) use the system audio device (sound card, etc)
        The waveform is played in both channels on sound cards, possibly on both channels
        for other devices if there are 2 channels.

        Parameters
        ----------
        wavel : numpy array of floats
            Left channel waveform
        waver : numpy of floats
            Right channel waveform
        postduration : float (default: 0.35)
            Time after end of stimulus, in seconds
        attns : 2x1 list (default: [20., 20.])
            Attenuator settings to use for this stimulus
        storedata : bool (default: True)
            flag to force storage of data at end of run
        two_channel : bool (default: False)
            If True, wavel goes to ao0 (left path, PA5 attns[0]) and waver to ao1 (right
            path, PA5_2 attns[1]), on one clock and trigger. If False, only wavel is
            output, on ao0, as always (waver is ignored; the free-field callers pass
            the same wave for both).

        """
        if two_channel:
            if waver is None or len(waver) != len(wavel):
                raise ValueError("pystim3.play_sound: two_channel needs left and right waves of the same length")
            if "PA5" in self.State.hardware and "PA5_2" not in self.State.hardware:
                raise ValueError("pystim3.play_sound: two_channel output needs the second PA5 (PA5_2)")

        # if we are just using pyaudio (linux, MacOS), set it up now
        if "pyaudio" in self.State.hardware:
            self.play_audio(wavel, postduration)

        # set up waveforms for output on NIDAQ or RP21
        self.stim_dur = None
        self.rec_dur = None
        if "NIDAQ" in self.State.hardware:
            # print("***** NIDAQ ******")
            if self.State.NIDAQ_task is not None:
                raise ValueError("NIDAQ task has not been released")
            self._compute_out_sampling_info(
                nstim_wave=len(wavel),
                postduration=postduration,
                out_sampleFreq=self.Stimulus.NI_out_sampleFreq,
            )

            # print("dur, postdur: ", dur, postduration, len(self.waveout), ndata, self.Stimulus.NI_out_sampleFreq)
        else:
            self.t_stim = np.linspace(
                0, len(wavel) / self.Stimulus.RP21_out_sampleFreq, len(wavel)
            )

        if "RP21" in self.State.hardware:
            # print("***** RP21 ****** ")
            # get input sampling, and adjust the output array as well
            self._compute_in_sampling_info(in_sampleFreq=self.Stimulus.RP21_in_sampleFreq,
                                           out_sampleFreq=self.Stimulus.NI_out_sampleFreq)

        # if "RZ5D" in self.State.hardware:
        #     nstim_wave = len(wavel)
        #     rec_dur = postduration + nstim_wave / float(self.Stimulus.RZ5D_out_sampleFreq)
        #     self.waveout = wavel
        #     self.stimulus_points = int(rec_dur / float(self.Stimulus.RZ5D_out_sampleFreq))
        #     self.acquisition_points = int(np.ceil((rec_dur) * self.Stimulus.RZ5D_in_sampleFreq))
        #     self.t_record = np.linspace(
        #         0,
        #         float(self.acquisition_points) / self.Stimulus.RZ5D_in_sampleFreq,
        #         self.acquisition_points,
        #     )

        if self.stim_dur is None:
            raise ValueError("IO output devices not recognized? ", self.State.hardware)
        if self.rec_dur is None:
            return ValueError("IO input devices not recognized", self.State.hardware)
        # print("stim_dur, rec_dur: ", self.stim_dur, self.rec_dur)

        if "PA5" in self.State.hardware:
            self.setAttens(atten_left=attns[0], atten_right=attns[1])

        # the following call not only sets up the NIDAQ, but also starts the RP2.1
        # to trigger stimulation AND acquistion. When this returns, the
        # sampled data is in self.ch1 and self.ch2, along with a timebase.

        self.acquire_with_devices(
            wavel, waver if two_channel else None, timeout=self.rec_dur * 1.5, re_armable=False
        )

        if "PA5" in self.State.hardware:
            self.setAttens()  # attenuators down (there is noise otherwise)
        self.ch1 = self.ch1.squeeze()

    def stop_nidaq(self, task_handle=None):
        """
        Only stop the DAC, not the RZ5D
        This is used when reloading a new stimulus.
        """
        self.stim_mutex.lock()
        if task_handle is None:
            task_handle = self.State.NIDAQ_task
        if task_handle is not None:
            task_handle.stop()
            task_handle.close()  # release resources
            self.State.NIDAQ_task = None  # need to destroy value
            self.State.running = False
        self.stim_mutex.unlock()

    def acquire_with_devices(
        self,
        wavel,
        waver=None,
        repetitions: int = 1,
        timeout: float = 1200.0,
        re_armable: bool = False,
    ):
        """
        Set up and initialize the NIDAQ card for output,
        then let it run and keep up with each task completion
        so it can be retriggered on the next trigger pulse.
        Configured so that if we are currently running, the run is immediately stopped
        so we can setup right away.
        """

        self.repetitions = repetitions
        self.State.stimulus_count = 0
        if waver is None:  # one channel, ao0 (free-field)
            (self.waveout, clipl) = self.clip(wavel, 10.0)  # clip the wave if it's >10V
        else:  # two channels: row 0 is ao0 (left), row 1 is ao1 (right)
            (left, clipl) = self.clip(wavel, 10.0)
            (right, clipr) = self.clip(waver, 10.0)
            self.waveout = np.vstack([left, right])
        self.start_time = time.time()
        self.timeout = timeout
        self.load_and_arm(re_arm=re_armable)

    def load_and_arm(self, re_arm: bool = False):
        """
        if NIDAQ: Initial setup of NI card for AO.
        Creates a task for the card, sets parameters, clock rate,
        and does setup if needed.
        A callback is registered so that when the task is done, the
        board is either released or re-armed for the next trigger.
        The callback is used so that the task does not block the GUI.
        """

        self.re_arm = re_arm
        this_starttime = time.time()
        self.ch1 = None
        if "NIDAQ" not in self.State.hardware:
            raise ValueError("Only use NIDAQ for output at this time")

        """ Should try:

        with (nidaqmx.task.Task(NIDACOUT) as self.State.NIDAQ_task,
            tdt.DSPProject(interface="USB") as self.RP21_proj,
            tdt.PA5(interface="USB") as self.PA5): 
        etc with setup calls.
            setup calls for EACH device should be in a subroutine.
            
            
        """
        with nidaqmx.task.Task("NI_DAC_out") as self.State.NIDAQ_task:
            # ao0 only, or ao0 and ao1 on the same task (one clock, one start trigger)
            channels = "ao0:1" if self.waveout.ndim == 2 else "ao0"
            channel_name = f"/{self.State.NI_devicename:s}/{channels:s}"
            self.State.NIDAQ_task.ao_channels.add_ao_voltage_chan(  # can only do this once...
                channel_name, min_val=-10.0, max_val=10.0, units=VoltageUnits.VOLTS
            )
            self.State.NIDAQ_task.timing.cfg_samp_clk_timing(
                rate=self.Stimulus.NI_out_sampleFreq,
                source="",
                sample_mode=AcquisitionType.FINITE,
                samps_per_chan=self.waveout.shape[-1],
            )
            self.State.NIDAQ_task.triggers.start_trigger.cfg_dig_edge_start_trig(
                trigger_source="/Dev1/PFI0",
                trigger_edge=Edge.RISING,
            )
            self.State.NIDAQ_task.write(self.waveout)
            self.State.NIDAQ_task.start()
            # now we can configure the RP21
            if "RP21" in self.State.hardware:
                self.RP21_circuit.cset_tag("record_del_n", 2, "ms", "n")
                # print("new # acquisition points: ", self.acquisition_points)
                self.RP21_circuit.set_tag("sampled_wave_n", self.acquisition_points)
                recdur = self.acquisition_points / self.Stimulus.RP21_in_sampleFreq + (
                    0.002 / self.Stimulus.RP21_in_sampleFreq
                )
                self.RP21_circuit.cset_tag("record_dur_n", recdur, "s", "n")
                self.RP21_circuit.cset_tag("play_dur_n", 1, "ms", "n")
                self.databuffer = self.RP21_circuit.get_buffer("sampled_wave", "r")
                self._check_buffer_size()
                # before the circuit starts, so that the default (0) does not match the idle
                # buffer index (0) and set data_ready at once
                self.RP21_circuit.set_tag("compare_count", self._compare_count())

                self.RP21_circuit.start(0.25)  # start, but wait a bit...
                self.ch1 = self._acquire_sweep()  # None if the sweep was not captured

            # now wait for the stimulus to be completed
            while not self.State.NIDAQ_task.is_task_done():
                now_time = time.time()
                if (now_time - this_starttime) > 3.0:
                    print("****** arming nidaq/task execution FAILED")
                    break
                else:
                    time.sleep(0.02)

        if "RP21" in self.State.hardware:
            self.RP21_circuit.stop()

        self.State.NIDAQ_task = None

        return True

    def _check_buffer_size(self):
        """Check that the buffer in the circuit can hold a sweep.

        Bug: the SerStore of the circuit holds 26624 samples (1.0905 s at 24.4 kHz), but a
        1.2 s waveform needs 29696. The index still counted to the end of the sweep, so
        data_ready came, but the samples after 26624 were not stored (the data from
        1090.55 ms repeated the start of the buffer). The size the circuit can hold
        (buffer.size_max, from the compiled circuit) is now checked against
        acquisition_points when the circuit is armed (load_and_arm): CircuitError. The cure
        is a larger SerStore in the circuit (RPvds), or a shorter wave_duration in the
        protocol.
        """
        buf = self.databuffer
        n = int(self.acquisition_points)
        fs = float(self.Stimulus.RP21_in_sampleFreq)
        size_max = getattr(buf, "size_max", None)
        if size_max is not None and size_max < n:
            raise CircuitError(buffer_too_small_message(n, int(size_max), fs))
        size = getattr(buf, "size", None)
        if size is not None and size != n:
            raise CircuitError(
                f"The buffer size tag (sampled_wave_n) reads back as {size:d}, but {n:d} was set"
            )

    def buffer_capacity(self) -> int:
        """The number of samples (per channel) that the buffer 'sampled_wave' of the circuit
        can hold: its size as compiled into the circuit (SerStore Size, in RPvdsEx), which is
        the limit whatever the sampled_wave_n tag is set to. Read from the circuit."""
        return int(self.RP21_circuit.get_buffer("sampled_wave", "r").size_max)

    def check_recording_fits(self, duration: float):
        """Check, before an acquisition starts, that a record of a waveform of this duration (s),
        at the sample rate of the RP2.1, fits in the buffer of the circuit.

        The record is duration * sample rate samples rounded up to a whole multiple of 1024
        (recording_points), and must not be more than buffer_capacity. If it is, CircuitError
        gives the sizes and what to change (the duration, or the size of the SerStore in the
        circuit). Does nothing without the RP2.1. load_and_arm checks again when it arms the
        circuit (_check_buffer_size).
        """
        if "RP21" not in self.State.hardware:
            return
        fs = float(self.Stimulus.RP21_in_sampleFreq)
        needed = recording_points(duration, fs)
        capacity = self.buffer_capacity()
        if needed > capacity:
            raise CircuitError(buffer_too_small_message(needed, capacity, fs, duration))

    def _compare_count(self) -> int:
        """The value of compare_count at which data_ready is set: the last index of the buffer,
        in raw index units (samples * channels / compression), which works with an EQ or a
        GE test in the circuit."""
        buf = self.databuffer
        n = int(self.acquisition_points)
        return int(round(n * getattr(buf, "channels", 1) / getattr(buf, "compression", 1))) - 1

    def _wait_for_data_ready_to_clear(self, t0: float, n: int) -> float | None:
        """After the start trigger, wait for a data_ready that is still set to clear, for up to
        DATA_READY_CLEAR_S (or half of the sweep, if that is shorter). Returns the time it took
        in ms, or None if it did not clear."""
        window = min(DATA_READY_CLEAR_S, 0.5 * n / float(self.Stimulus.RP21_in_sampleFreq))
        while (time.time() - t0) < window:
            if not self.RP21_circuit.get_tag("data_ready"):
                return (time.time() - t0) * 1000.0
            time.sleep(0.001)
        return None

    def _reset_data_ready(self):
        """Fire the reset trigger (Stimulus.RP21_ResetTrigger), if there is one, and check that
        data_ready has cleared. For a circuit whose start trigger does not reset the flag."""
        reset = self.Stimulus.RP21_ResetTrigger
        if reset is None:
            return
        self.RP21_circuit.trigger(reset)
        t0 = time.time()
        while self.RP21_circuit.get_tag("data_ready"):
            if (time.time() - t0) > DATA_READY_RESET_S:
                raise CircuitError(
                    f"data_ready is still set {DATA_READY_RESET_S * 1000:.0f} ms after the "
                    f"reset trigger {reset!r}"
                )
            time.sleep(0.001)

    def _acquire_sweep(self) -> np.ndarray | None:
        """
        Trigger the RP2.1 and read exactly one sweep of acquisition_points samples.

        Bug: load_and_arm used databuffer.acquire(trigger, "running", False), which ends
        as soon as "running" reads 0 (possibly before the circuit has latched it, giving
        no data), polls only every 0.1 s, and was followed by a second read(None) that
        returned only the samples not yet consumed, so sweeps were empty or of varying
        length. Now we wait (with a timeout) until acquisition_points samples are
        pending, and read exactly that many. Returns None for a bad sweep; the caller
        chain is retrieveRP21_inputs -> Presenter.retrieve_data/next_stimulus
        (presenter_thread.py), which repeats the trial.

        Bug (second version): waiting on the buffer index could miss the end of the sweep,
        because the index wraps. The circuit now has a latched "data_ready" flag (the
        iCompare of the buffer index against "compare_count" into a JK flip-flop, reset by
        the start trigger), and the sweep is complete when it is set. There is no
        fallback: setup_RP21 refuses a circuit without the tags (CircuitError), and a flag
        that the start trigger did not clear raises CircuitError here, with what is needed
        to find the cause. Stimulus.RP21_ResetTrigger can name an extra trigger, fired first.

        Diagnostics for each sweep are printed (data_ready before and after the trigger,
        poll count, time to completion).
        """
        n = int(self.acquisition_points)
        buf = self.databuffer
        timeout = n / float(self.Stimulus.RP21_in_sampleFreq) * 1.5 + 0.5
        circuit = self.RP21_circuit
        # data_ready is set when the buffer index reaches compare_count (also set in
        # load_and_arm, before the circuit starts)
        circuit.set_tag("compare_count", self._compare_count())
        buf.reset_read(0)
        self._reset_data_ready()
        ready_before = bool(circuit.get_tag("data_ready"))
        t0 = time.time()
        circuit.trigger(self.Stimulus.RP21_TriggerSource)  # must also reset data_ready
        ready_after = bool(circuit.get_tag("data_ready"))
        if ready_after:  # a sweep takes many ms, so it cannot be complete yet
            cleared_ms = self._wait_for_data_ready_to_clear(t0, n)
            if cleared_ms is None:
                raise CircuitError(
                    "data_ready stayed set after the start trigger "
                    f"(before the trigger: {ready_before}; compare_count: "
                    f"{circuit.get_tag('compare_count')}; buffer index: {buf.write_index}). "
                    "The circuit must clear it on the start trigger, or "
                    "Stimulus.RP21_ResetTrigger must name a trigger that does."
                )
            print(f"data_ready cleared {cleared_ms:.1f} ms after the start trigger")
        done = False
        n_polls = 0
        while (time.time() - t0) < timeout:
            n_polls += 1
            if circuit.get_tag("data_ready"):
                done = True
                break
            time.sleep(SWEEP_POLL_S)
        print(
            f"sweep: data_ready before/after trigger {ready_before}/{ready_after}, "
            f"polls={n_polls:d}, t={time.time() - t0:.3f} s, "
            f"write_index={buf.write_index}, done={done}"
        )
        if not done:
            print("****** BAD SWEEP (the trial will be repeated): data_ready did not come")
            return None
        # the flag is set as the last index is reached: let the last samples be stored, then
        # read the n samples from the start of the buffer, without the wrap counting
        time.sleep(DATA_READY_SETTLE_S)
        data = np.asarray(buf._read(0, n)).squeeze()
        if data.ndim != 1 or data.shape[0] != n:
            print(
                f"****** BAD SWEEP (the trial will be repeated): shape {data.shape}, "
                f"expected ({n:d},)"
            )
            return None
        return self._check_sweep(data)

    _previous_sweep: np.ndarray | None = None  # the last sweep read, for the sanity check

    def _check_sweep(self, data: np.ndarray) -> np.ndarray | None:
        """Print a line of statistics of a sweep, and reject one that cannot be right.

        A sweep is rejected (None, so the trial is repeated) if it ends in more than
        MAX_TRAILING_ZEROS exact zeros (the buffer was not filled to the end, or the input
        is dead), or is identical to the previous sweep (the buffer was not overwritten).
        Noise from the amplifier makes neither possible in a good sweep.
        """
        nonzero = np.flatnonzero(data)
        trailing_zeros = len(data) if len(nonzero) == 0 else len(data) - 1 - int(nonzero[-1])
        previous = self._previous_sweep
        same_as_previous = previous is not None and np.array_equal(previous, data)
        self._previous_sweep = data.copy()
        print(
            f"sanity: std={np.std(data):.3e} V, min={np.min(data):.3e}, max={np.max(data):.3e}, "
            f"trailing zeros={trailing_zeros:d}, same as previous sweep={same_as_previous}"
        )
        if trailing_zeros > MAX_TRAILING_ZEROS:
            print(
                f"****** BAD SWEEP (the trial will be repeated): it ends in {trailing_zeros:d} "
                f"exact zeros (more than {MAX_TRAILING_ZEROS:d}): the buffer was not filled, "
                "or the input is dead"
            )
            return None
        if same_as_previous:
            print(
                "****** BAD SWEEP (the trial will be repeated): identical to the previous "
                "sweep, so the buffer was not overwritten"
            )
            return None
        return data

    def retrieveRP21_inputs(self) -> tuple | None:
        """
        Return (ch1, ch2) for the sweep just acquired, or None if the sweep
        is missing or not acquisition_points long (the trial must be repeated).
        """
        if self.ch1 is None or self.ch1.shape[0] != self.acquisition_points:
            return None
        self.ch2 = np.zeros_like(self.ch1)
        return (self.ch1, self.ch2)

    def HwOff(self):  # turn the hardware off.

        if "Soundcard" in self.State.hardware:
            try:
                self.stream.stop_stream()
                self.stream.close()
                self.audio.terminate()
            except:
                pass  # possible we never created teh stream...

        if "NIDAQ" in self.State.hardware:
            if self.State.NIDAQ_task is not None:
                # Bug: "self.Stat" (typo) raised AttributeError here on the rig.
                # Fix: self.State.
                self.State.NIDAQ_task.register_done_event(None)
                self.stop_nidaq(task_handle=self.State.NIDAQ_task)

        if "RP21" in self.State.hardware:
            self.RP21_circuit.stop()
            # self.RP21.Halt()

        # RZ5D/SynapseAPI support is disabled: see setup_RZ5D.
        # if "RZ5D" in self.State.hardware:
        #     self.RZ5D_close()

    # clip data to max value (+/-) to avoid problems with daqs
    def clip(self, data, maxval):
        if self.State.debugFlag:
            print(
                "pysounds.clip: max(data) = %f, %f and maxval = %f" % (max(data), min(data), maxval)
            )
        clip = 0
        u = np.where(data >= maxval)
        ul = list(np.transpose(u).flat)
        if len(ul) > 0:
            data[ul] = maxval
            clip = 1  # set a flag in case we want to know
            if self.State.debugFlag:
                print("pysounds.clip: clipping %d positive points" % (len(ul)))
        minval = -maxval
        v = np.where(data <= minval)
        vl = list(np.transpose(v).flat)
        if len(vl) > 0:
            data[vl] = minval
            clip = 1
            if self.State.debugFlag:
                print("pysounds.clip: clipping %d negative points" % (len(vl)))
        if self.State.debugFlag:
            print(
                "pysounds.clip: clipped max(data) = %f, %f and maxval = %f"
                % (np.max(data), np.min(data), maxval)
            )
        return (data, clip)

    def play_audio(self, postduration: float, wavel: np.ndarray):
        dur = len(wavel) / float(self.Stimulus.soundcard_out_sampleFreq)
        self.acquisition_points = int(
            np.ceil((dur + postduration) * self.Stimulus.soundcard_out_sampleFreq)
        )
        with pyaudio.PyAudio() as self.audio:
            chunk = 1024
            FORMAT = pyaudio.paFloat32
            # CHANNELS = 2
            CHANNELS = 1
            if self.State.debugFlag:
                print(
                    f"pystim.play_sound: samplefreq: {self.Stimulus.soundcard_out_sampleFreq:.1f} Hz"
                )
            self.stream = self.audio.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=int(self.Stimulus.soundcard_out_sampleFreq),
                output=True,
                input=True,
                frames_per_buffer=chunk,
            )
            wave = np.zeros(2 * len(wavel))
            if len(wavel) != len(waver):
                print(
                    f"pystim.play_sound: L,R output waves are not the same length: L = {len(wavel):d}, R = {len(waver):d}"
                )
                return
            (waver, clipr) = self.clip(waver, 20.0)
            (wavel, clipl) = self.clip(wavel, 20.0)
            wave[0::2] = waver
            wave[1::2] = wavel  # order chosen so matches etymotic earphones on my macbookpro.
            postdur = int(float(postduration * self.Stimulus.soundcard_in_sampleFreq))

            write_array(self.stream, wave)
            self.stream.stop_stream()
            self.stream.close()
            self.audio.terminate()
        return


"""
the following was taken from #http://hlzr.net/docs/pyaudio.html
it is used for reading and writing to the system audio device

"""


def write_array(stream, data):
    """
    Outputs a numpy array to the audio port, using PyAudio.
    """
    # Make Buffer
    buffer_size = struct.calcsize("@f") * len(data)
    output_buffer = ctypes.create_string_buffer(buffer_size)

    # Fill Up Buffer
    # struct needs @fffff, one f for each float
    dataformat = "@" + "f" * len(data)
    struct.pack_into(dataformat, output_buffer, 0, *data)

    # Shove contents of buffer out audio port
    stream.write(output_buffer)


def read_array(stream, size, channels=1):
    input_str_buffer = np.zeros((size, 1))  # stream.read(size)
    input_float_buffer = struct.unpack("@" + "f" * size * channels, input_str_buffer)
    return np.array(input_float_buffer)


if __name__ == "__main__":

    p = PyStim(required_hardware=["PA5", "NIDAQ", "RP21"], ni_devicename="dev1")

    ni_sample_frequency = 500000
    t = np.arange(0, 2.0, 1.0 / ni_sample_frequency)
    w = 10 * np.cos(2 * np.pi * 1000.0 * t)
    # import matplotlib.pyplot as mpl
    # mpl.plot(t, w)
    # mpl.show()

    p.play_sound(w)

    # p.stop_nidaq()
