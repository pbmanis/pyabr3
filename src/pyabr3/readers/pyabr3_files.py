"""
Reading and averaging of the data files written by pyabr3 (<date>_<stimulus>_<wave>_<repetition>.p).

ABRFileReader has the reading parts of pyabr3.analyze_abr.AnalyzeABR, which subclasses it
and adds the analysis and plotting. This module has no Qt, pyqtgraph or hardware imports,
so it can be used by analysis programs that only read data.
"""

import ast
import math
import pathlib
import pickle
import platform
import re
from pathlib import Path
from typing import Union

import numpy as np

from pyabr3.readers import _cprint as CP
from pyabr3.readers import filter_util as filter_util
from pyabr3.readers import parse_ages as PA

# Check the operating system and set the appropriate path type
if platform.system() == "Windows":
    pathlib.PosixPath = pathlib.WindowsPath
else:
    pathlib.WindowsPath = pathlib.PosixPath


MAX_PROTOCOL_LIST = 1000  # more values than any stimulus list; guards against a huge np.arange


def parse_protocol_list(value: str | list | tuple | np.ndarray) -> list[float]:
    """Parse a stimulus list from a pyabr3 protocol (dblist, freqlist) without eval().

    pyabr3 stores these as text, e.g. "np.linspace(10.0, 90.0, 9)" or
    "[2000., 4000.0, 8000.0]". Accepted: a literal list or tuple of numbers, or
    np.linspace(...) / np.arange(...) with literal numeric arguments. Anything else is
    refused. Taken from parse_pyabr3_list in ABRPlotting (data_quality_tests/click_timing.py).

    Parameters
    ----------
    value : str | list | tuple | np.ndarray
        the protocol entry; a value that is already a sequence is converted to floats

    Returns
    -------
    list[float]
        the values

    Raises
    ------
    ValueError
        if the text is not one of the accepted forms, or gives more than MAX_PROTOCOL_LIST values
    """
    if not isinstance(value, str):
        return [float(v) for v in value]
    try:
        call = re.fullmatch(r"\s*np\.(linspace|arange)\((.*)\)\s*", value)
        if call is not None:
            args = ast.literal_eval(f"({call.group(2)},)")
            if not all(isinstance(a, (int, float)) and not isinstance(a, bool) for a in args):
                raise ValueError("arguments must be numbers")
            if call.group(1) == "linspace":
                count = args[2] if len(args) > 2 else 50
            else:  # arange(stop), arange(start, stop) or arange(start, stop, step)
                start, stop, step = (0, args[0], 1) if len(args) == 1 else (args + (1,))[:3]
                count = math.ceil((stop - start) / step)
            if count > MAX_PROTOCOL_LIST:
                raise ValueError(f"{count} values")
            values = getattr(np, call.group(1))(*args)
        else:
            values = ast.literal_eval(value)
            if not isinstance(values, (list, tuple)):
                raise ValueError("not a list")
        return [float(v) for v in values]
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError, ZeroDivisionError) as err:
        raise ValueError(f"not an accepted protocol list: {value!r} ({err})") from None


def has_stim_starts(stimuli) -> bool:
    """True if a file's "stimuli" (the wave_matrix of the acquisition) saved the stimulus
    start times, as files recorded from 2026-12-15 do (wave_generator.stimulus_starts)."""
    return isinstance(stimuli, dict) and any(
        isinstance(entry, dict) and "stim_starts" in entry for entry in stimuli.values()
    )


def stimulus_segments(stimuli, protocol: dict, n_segments: int) -> tuple[int, int]:
    """Return (first, count): the interval-long segments of a click or tone pip record
    that hold a stimulus, once read_abr_file has trimmed it to start 1 ms before delay.

    stimuli is the "stimuli" entry of a file of the run (None if it has none), and
    n_segments the number of whole segments in the record.

    Files with stim_starts have stimulus k in segment k: (0, nstim). Files without it were
    recorded with stimulus k at delay + (k + 1) * interval (bug fixed in
    wave_generator.WaveGenerator.stimulus_starts), so segment 0 is empty and stimulus k is
    in segment k + 1. For these the segments are 1..nstim, those that fit in the record,
    and with alternating polarity an odd count drops its last segment, so condensation and
    rarefaction are averaged equally. Used by average_within_traces and
    pyabr3/viewer/abr_files.py.
    """
    nstim = int(protocol["stimuli"]["nstim"])
    if has_stim_starts(stimuli):
        first, count = 0, min(nstim, n_segments)
    else:
        first, count = 1, min(nstim, n_segments - 1)
        if protocol["stimuli"].get("alternate", False) and count % 2 == 1:
            count -= 1
    if count < 1:
        raise ValueError(f"The record holds no complete stimulus segment ({n_segments} segments)")
    return first, count


class ABRFileReader:
    def __init__(self):
        self.caldata = None
        self.gain = 1e4
        self.FILT = filter_util.Utility()
        self.frequencies = []
        self.hide_treatment = False
        self.experiment = (
            None  # this is the experiment dict from the project configuration directory.
        )

        # 24414.0625

    def set_hide_treatment(self, hide_treatment: bool):
        self.hide_treatment = hide_treatment

    def read_abr_file(self, fn):
        """Read one pyabr3 .p file.

        Files written from 12/2024 until the acquisition was fixed (pyabr_gui.update_ABR,
        2026-12-10) store record_frequency None; they were recorded at 24414.0625 Hz, the
        RP2.1 rate pystim3 sets for ABRs, and that is assumed here. Checked on the data
        (2026-12-10): the 60 Hz mains harmonics in single traces give 24391-24433 Hz
        (N017, N019, XD8; good to about 0.1%, against files that store 97656.25 Hz), and the
        record lengths (8192, 16384, 21504, 24576) are what the acquisition allocates at that
        rate. The interleaved files of 11/2024 store 97656.25 Hz, the rate they were recorded at.

        Bug: a protocol delay under 1 ms makes the trim (delay - 1 ms) negative, and reading
        stopped with numpy's "negative dimensions are not allowed". Fix: a warning first names
        the file and the delay (2026-12-15); no current data have such a delay, and the trim is
        unchanged.
        """
        with open(fn, "rb") as fh:
            d = pickle.load(fh)
            self.caldata = d["calibration"]
            # Trim the data array to remove the delay to the stimulus.
            # to be consistent with the old ABR4 program, we leave
            # the first 1 msec prior to the stimulus in the data array
            delay = float(d["protocol"]["stimuli"]["delay"])
            # print("read_abr_file, d = ", d.keys())
            # print(d['record_frequency'], "Hz, delay: ", delay, "msec")
            if d['record_frequency'] is None:
                d['record_frequency'] = 24414.0625  # default to 24.4 kHz
            if delay < 1e-3:
                CP.cprint(
                    "r",
                    f"{fn!s}: protocol delay {delay * 1e3:.3f} ms is under 1 ms; the record "
                    "cannot start 1 ms before the stimulus and cannot be read",
                )
            i_delay = int((delay - 1e-3) * d["record_frequency"])
            d["data"] = d["data"][i_delay:]
            d["data"] = np.append(d["data"], np.zeros(i_delay))
        return d

    def convert_attn_to_db(self, attn, fr):
        """convert_attn_to_db converts the attenuation value at a particular
        frquency to dB SPL, based on the calibration file data

        Parameters
        ----------
        attn : float
            attenuator setting (in dB)
        fr : float
            the frequency of the stimulus (in Hz)
        """
        if self.caldata is None:
            raise ValueError(
                f"Calibration data not loaded; must load from a data file or a calibration file"
            )

        dBSPL = 0.0
        if fr in self.caldata["freqs"]:  # matches a measurement frequency
            ifr = np.where(self.caldata["freqs"] == fr)
            dBSPL = self.caldata["maxdb"][ifr]
            # print("fixed")
        else:
            # interpolate linearly between the two closest frequencies
            # first, we MUST sort the caldata and frequencies so that the freqs are in ascending
            # order, otherwise numpy gives the wrong result.
            ifr = np.argsort(self.caldata["freqs"])
            freqs = self.caldata["freqs"][ifr]
            maxdb = self.caldata["maxdb"][ifr]
            # for i, frx in enumerate(freqs):
            #     print(f"{frx:8.1f}  {maxdb[i]:8.3f}")
            dBSPL = np.interp([fr], freqs, maxdb)
        #     print("interpolated", dBSPL)
        # print(f"dBSPL = {dBSPL:8.3f} for freq={float(fr):9.2f} with {float(attn):5.1f} dB attenuation")
        dBSPL_corrected = dBSPL[0] - attn
        return dBSPL_corrected

    def average_within_traces(
        self, fd, i, protocol, date, high_pass_filter: Union[float, None] = None, low_pass_filter: Union[float, None] = None,
    ):
        # _i_ is the index into the acquisition series. There is one file for each repetition of each condition.
        # the series might span a range of frequencies and intensities; these are
        # in the protocol:stimulus dictionary (dblist, freqlist)
        # we average response across traces for each intensity and frequency
        # this function specifically works when each trace has one stimulus condition (db, freq), and is
        # repeated nreps times.
        # The returned data is the average of the responses across the nreps for this (the "ith") stimulus condition
        """
        Bug: the first file read started the sum only if it was repetition 1, so a series
        missing repetition 1 failed (data and tb undefined), as did one missing every
        repetition. Fix: the sum starts with the first file found (as in
        average_across_traces), and FileNotFoundError is raised when no repetition is found
        (2026-12-10; tests/test_pyabr3_series.py).

        Bug: the record was cut into nstim segments from the start, but clicks were recorded
        one interval late (wave_generator.WaveGenerator.stimulus_starts), so segment 0 held no
        click and the last click was dropped. The segments averaged now come from
        stimulus_segments, which skips segment 0 in files recorded before the fix and keeps
        the alternating polarities balanced (2026-12-15; tests/test_pyabr3_series.py).

        Bug: the time base was np.linspace(0, n/fs, n), whose step is n/(n-1) x 1/fs (about 3 us
        too long by 25 ms). Fix: np.arange(n) / fs, exactly one sample per 1/fs (2026-12-15).
        """
        stim_type = str(Path(fd).stem)
        # print("Stim type: ", stim_type)
        # print("avg within traces:: pyabr3 Protocol: ", protocol)
        if stim_type.lower().startswith("tone"):
            name = "tonepip"
        elif stim_type.lower().startswith("interleaved"):
            name = "interleaved_plateau"
        elif stim_type.lower().startswith("click"):
            name = "click"
        nreps = protocol["stimuli"]["nreps"]
        rec = protocol["recording"]
        interstim_interval = protocol["stimuli"]["interval"]
        missing_reps = []
        ndata = 0
        for n in range(nreps):  # loop over the repetitions for this specific stimulus
            fn = f"{date}_{name}_{i:03d}_{n+1:03d}.p"
            if not Path(fd, fn).is_file():
                missing_reps.append(n)
                continue
            d = self.read_abr_file(Path(fd, fn))
            sample_rate = d["record_frequency"]
            if ndata == 0:
                data = d["data"]
                tb = np.arange(len(data)) / sample_rate
                stimuli = d.get("stimuli")  # stim_starts tells the stimulus timing
            else:
                data += d["data"]
            ndata += 1
        if ndata == 0:
            raise FileNotFoundError(f"No repetitions of {name} {i:03d} dated {date} in {fd}")

        if len(missing_reps) > 0:
            CP.cprint("r", f"Missing {len(missing_reps)} reps for {name} {i}", "red")
        data = data / (nreps - len(missing_reps))
        if high_pass_filter is not None:
            data = self.FILT.SignalFilter_HPFButter(
                data, high_pass_filter, sample_rate, NPole=4, bidir=True
            )
        if low_pass_filter is not None:
            data = self.FILT.SignalFilter_LPFButter(
                data, low_pass_filter, sample_rate, NPole=4, bidir=True
            )
        # tile the traces.
        # first interpolate to 100 kHz
        # If you don't do this, the blocks will precess in time against
        # the stimulus, which is timed on a 500 kHz clock.
        # It is an issue because the TDT uses an odd frequency clock...

        trdur = len(data) / sample_rate
        newrate = 1e5
        tb100 = np.arange(0, trdur, 1.0 / newrate)

        one_response = int(interstim_interval * newrate)  # interstimulus interval

        abr = np.interp(tb100, tb, data)
        # read_abr_file pads the end with the zeros of the trimmed delay; they hold no data
        recorded = trdur - (float(protocol["stimuli"]["delay"]) - 1e-3)
        first, count = stimulus_segments(stimuli, protocol, int(recorded * newrate) // one_response)
        sub_array = np.split(abr[first * one_response : (first + count) * one_response], count)
        sub_array = np.mean(sub_array, axis=0)
        tb100 = tb100[:one_response]
        return sub_array, tb100, newrate

    def average_across_traces(
        self, fd, i, protocol, date, high_pass_filter: Union[float, None] = None, low_pass_filter: Union[float, None] = None
    ):
        """average_across_traces for abrs with multiple stimuli in a trace.
        This function averages the responses across multiple traces.
        and returns a list broken down by the individual traces.

        Bug: dblist and freqlist were read with eval(), which runs whatever code a data file
        holds. Fix: they are read with parse_protocol_list (2026-12-09).

        Bug: the time base was np.linspace(0, n/fs, n), whose step is n/(n-1) x 1/fs (about 3 us
        too long by 25 ms). Fix: np.arange(n) / fs, exactly one sample per 1/fs (2026-12-15).

        Parameters
        ----------
        fd : _type_
            _description_
        i : _type_
            _description_
        protocol : _type_
            _description_
        date : _type_
            _description_
        stim_type : _type_
            _description_

        Returns
        -------
        _type_
            _description_
        """
        nreps = protocol["stimuli"]["nreps"]
        rec = protocol["recording"]

        dblist = protocol["stimuli"]["dblist"]
        frlist = protocol["stimuli"]["freqlist"]
        stim_type = str(Path(fd).stem)
        # print("Stim type: ", stim_type)
        if stim_type.lower().startswith("interleaved"):
            stim_type = "interleaved_plateau"
        missing_reps = []
        ndata = 0
        for n in range(nreps):
            fn = f"{date}_{stim_type}_{i:03d}_{n+1:03d}.p"
            if not Path(fd, fn).is_file():
                missing_reps.append(n)
                continue
            d = self.read_abr_file(Path(fd, fn))

            if ndata == 0:
                data = d["data"]
            else:
                data += d["data"]
            if ndata == 0:

                tb = np.arange(0, len(data) / d["record_frequency"], 1.0 / d["record_frequency"])
            ndata += 1
        # if len(missing_reps) > 0:
        #     CP.cprint("r", f"Missing {len(missing_reps)} reps for {fn!s}", "red")
        data = data / (nreps - len(missing_reps))
        if high_pass_filter is not None:
            # print("average across traces hpf: ", high_pass_filter, d["record_frequency"])
            data = self.FILT.SignalFilter_HPFButter(
                data, HPF=high_pass_filter, samplefreq=d["record_frequency"], NPole=4, bidir=True
            )
        if low_pass_filter is not None:
            data = self.FILT.SignalFilter_LPFButter(
                data, low_pass_filter, samplefreq=d["record_frequency"], NPole=4, bidir=True
            )
        # tile the traces.
        # first linspace to 100 kHz
        trdur = len(data) / d["record_frequency"]
        newrate = 1e5
        tb = np.arange(len(data)) / d["record_frequency"]
        # f, ax = mpl.subplots(2,1)
        # ax[0].plot(tb, data)

        tb100 = np.arange(0, trdur, 1.0 / newrate)
        # print('len tb100: ', len(tb100), np.mean(np.diff(tb100)))
        abr = np.interp(tb100, tb, data)
        # ax[0].plot(tb100, abr, '--r', linewidth=0.5)
        # mpl.show()
        # exit()

        one_response_100 = int(protocol["stimuli"]["stimulus_period"] * newrate)
        # print("avg across traces:: pyabr3 .p file protocol[stimuli]: ", protocol["stimuli"])
        # these were read with eval(), which runs any code in the file; see parse_protocol_list
        frlist = parse_protocol_list(protocol["stimuli"]["freqlist"])
        dblist = parse_protocol_list(protocol["stimuli"]["dblist"])
        arraylen = one_response_100 * protocol["stimuli"]["nstim"]
        if stim_type.lower() in ["click", "tonepip"]:
            nsplit = protocol["stimuli"]["nstim"]
        elif stim_type.lower() in ["interleaved_plateau"]:
            nsplit = int(len(frlist) * len(dblist))
        else:
            raise ValueError(f"Stimulus type {stim_type} not recognized")
        arraylen = one_response_100 * nsplit
        # print(len(frlist), len(dblist))
        # print("one response: ", one_response_100)
        # print("nsplit: ", nsplit)
        # print("arranlen/nsplit: ", float(arraylen) / nsplit)
        # print("len data: ", len(data), len(abr), nsplit * one_response_100)
        sub_array = np.split(abr[:arraylen], nsplit)
        # print(len(sub_array))
        abr = np.array(sub_array)
        tb = tb100[:one_response_100]

        # print("abr shape: ", abr.shape, "max time: ", np.max(tb))
        stim = np.meshgrid(frlist, dblist)
        return abr, tb, newrate, stim

    def parse_metadata(self, metadata, stim_type, acquisition):
        """parse_metadata : use the metadata dict to generate a
        title string for the plot, and the stack order for the data.

        Parameters
        ----------
        metadata : _type_
            _description_
        filename : _type_
            _description_
        stim_type : _type_
            _description_
        acquisition : _type_
            _description_


        Returns
        -------
        _type_
            _description_

        Raises
        ------
        ValueError
            _description_
        """
        fn = metadata["filename"]
        if metadata["type"] == "ABR4":
            filename = str(Path(fn).name)
            if filename in ["Click", "Clicks", "Tone", "Tones"]:
                filename = str(Path(fn).parent.name)
            else:
                filename = str(Path(fn).parent)
        else:
            filename = str(Path(fn).parent)
        subject_id = metadata["subject_id"]
        age = PA.ISO8601_age(metadata["age"])
        sex = metadata["sex"]
        amplifier_gain = metadata["amplifier_gain"]
        strain = metadata["strain"]
        weight = metadata["weight"]
        genotype = metadata["genotype"]
        rec_freq = metadata["record_frequency"]
        hpf = metadata["highpass"]

        title_file_name = filename
        page_file_name = filename
        if self.hide_treatment:
            # hide the treatment values in the title just in case...
            if acquisition == "ABR4":
                tf_parts = list(Path(fn).parts)
                fnp = tf_parts[-2]
                fnsplit = fnp.split("_")
                fnsplit[-1] = "*"
                tf_parts[-2] = "_".join([x for x in fnsplit])
                title_file_name = tf_parts[-2]
                page_file_name = str(Path(*tf_parts))
            elif acquisition == "pyabr3":
                tf_parts = list(Path(fn).parts)
                fnp = tf_parts[-3]
                fnsplit = fnp.split("_")
                fnsplit[-1] = "*"
                tf_parts[-3] = "_".join([x for x in fnsplit])
                page_file_name = str(Path(*tf_parts[:-1]))
                title_file_name = tf_parts[-3]

        title = f"\n{title_file_name!s}\n"
        title += f"Stimulus: {stim_type}, Amplifier Gain: {amplifier_gain}, Fs: {rec_freq}, HPF: {hpf:.1f}, Acq: {acquisition:s}\n"
        title += f"Subject: {subject_id:s}, Age: {age:s} Sex: {sex:s}, Strain: {strain:s}, Weight: {weight:.2f}, Genotype: {genotype:s}"

        # determine the direction for stacking the plots.
        # stack_dir = "up"
        # if metadata["type"] == "ABR4":
        #     stack_dir = "up"
        # elif metadata["type"] == "pyabr3" and stim_type.lower().startswith("click"):
        #     stack_dir = "up"
        # elif metadata["type"] == "pyabr3" and (
        #     stim_type.lower().startswith("tone") or stim_type.lower().startswith("interleaved")
        # ):
        #     stack_dir = "up"
        # else:
        #     raise ValueError(
        #         f"Stimulus type {stim_type} not recognized togethger with data type {metadata['type']}"
        #     )
        return title, page_file_name  # , stack_dir
