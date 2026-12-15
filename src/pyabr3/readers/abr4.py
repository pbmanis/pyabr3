"""
Reading of the text files written by the MATLAB ABR program (ABR4).

ABR4Reader has the reading parts of pyabr3.read_abr4.READ_ABR4, which subclasses it and
adds the plotting. This module has no Qt, pyqtgraph or hardware imports, so it can be
used by analysis programs that only read data.

The sample rate of an ABR4 run is not stored in its files; abr4_sample_freq gives it from
the date of the run.
"""

import datetime
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

from pyabr3.readers import _cprint as CP
from pyabr3.readers import filter_util as filter_util

re_click = re.compile(r"[\d]{8}-[\d]{4}-[pn]{1}.txt$", re.IGNORECASE)
re_spl = re.compile(r"[\d]{8}-[\d]{4}-SPL.txt$", re.IGNORECASE)
re_khz = re.compile(r"[\d]{8}-[\d]{4}-kHz.txt$", re.IGNORECASE)
re_tone_p = re.compile(r"([\d]{8}-[\d]{4})-[p]{1}-([\d]{3,5}.[\d]{3}).txt$", re.IGNORECASE)
re_tone_n = re.compile(r"([\d]{8}-[\d]{4})-[n]{1}-([\d]{3,5}.[\d]{3}).txt$", re.IGNORECASE)
re_tone_pn = re.compile(r"([\d]{8}-[\d]{4})-[pn]{1}-([\d]{3,5}.[\d]{3}).txt$", re.IGNORECASE)

""" Note: The SPL files are sometimes missing. 
Here we substitute in a "standard" spl array of 20-90 dB SPL in 5 dB steps for clicks,
and 20-90 dB SPL in 10 dB steps for tones, IF the file is not found.

ABR4 has a 1 ms delay from recording onset to start of stimulus.


"""


ABR4_SAMPLE_FREQ = 100000.0  # Hz; acquire4.m interpolates the responses to InterpFreq = 100 kHz
# ABR4 runs dated in this period (inclusive) were acquired at half rate, after a change to the
# TDT DSP circuit, but saved as if at 100 kHz. Found by the click timing survey in ABRPlotting
# (data_quality_tests/click_timing.py); abrplotting.abr_reader.abr4_sample_freq has the same rule.
ABR4_HALF_RATE_PERIOD = (datetime.date(2022, 1, 1), datetime.date(2025, 12, 30))


def abr4_sample_freq(run: str | datetime.date) -> float:
    """The sample rate (Hz) of an ABR4 run, from its date.

    Parameters
    ----------
    run : str | datetime.date
        the run name starting with its date, e.g. "20230503-1057" (a Run.run_id from
        find_runs), or the date

    Returns
    -------
    float
        ABR4_SAMPLE_FREQ / 2 (50 kHz) for runs dated within ABR4_HALF_RATE_PERIOD,
        otherwise ABR4_SAMPLE_FREQ (100 kHz)
    """
    if isinstance(run, datetime.date):
        run_date = run
    else:
        run_date = datetime.datetime.strptime(run[:8], "%Y%m%d").date()
    if ABR4_HALF_RATE_PERIOD[0] <= run_date <= ABR4_HALF_RATE_PERIOD[1]:
        return ABR4_SAMPLE_FREQ / 2.0
    return ABR4_SAMPLE_FREQ


def _read_wave_file(path: Path, levels: Sequence[float]) -> np.ndarray:
    """Read one ABR4 response file; return (n_samples, n_levels), with a NaN last sample
    replaced by the sample before it (see read_pn_pair)."""
    data = pd.io.parsers.read_csv(
        path,
        sep=r"[\t ]+",
        lineterminator=r"[\r\n]+",
        skip_blank_lines=True,
        header=None,
        names=levels,
        engine="python",
    )
    values = data.to_numpy(dtype=float, copy=True)
    last_is_nan = np.isnan(values[-1])
    values[-1, last_is_nan] = values[-2, last_is_nan]
    return values


def read_pn_pair(pos_file: Path, neg_file: Path, levels: Sequence[float]) -> np.ndarray:
    """Read one ABR4 positive/negative file pair; return (n_levels, n_samples) in FILE column order.

    The files are read as get_clicks read them (one column for each level), and the two
    polarities are averaged. The fixes described in ABR4Reader.get_clicks are made here:
    a NaN last sample in either file is replaced by the sample before it (bugs 1 and 2),
    and the polarities are averaged, (p + n) / 2, not summed (bug 3).

    The levels are not reordered: click files store the highest level first and tone files
    the lowest first, so the caller decides the order. The responses are not filtered, and
    no time base is made.
    """
    pos = _read_wave_file(pos_file, levels)
    neg = _read_wave_file(neg_file, levels)
    return ((pos + neg) / 2.0).T


class find_datasets:
    pass


class ABR4Reader:
    def __init__(self):
        self.sample_freq = None  # default for matlab ABR4 program (interpolzted)
        self.amplifier_gain = 1e4  # default for ABR4 recording (set externally on Grass P511J)
        self.FILT = filter_util.Utility()
        self.invert = False
        self.frequencies = []

    def read_dataset(
        self,
        subject: str,
        datapath: Union[Path, str],  # path to the data (.txt files are in this directory)
        datatype: str = "Click",
        sample_frequency: float = 100000.0,
        subdir: str = "Tone",  # or "Clicks"
        run: str = "20220518-1624",
        highpass: Union[float, None] = None,
        lowpass: Union[float, None] = None,
        lineterm="\r",
        fold: bool = False,  # fold flag - for when there are 2 responses in a waveform.
    ):
        """
        Read a dataset, combining the positive and negative recordings,
        which are stored in separate files on disk. The waveforms are averaged
        which helps to minimize the CAP contribution.
        The waveforms are then bandpass filtered to remove the low frequency
        "rumble" and excess high-frequency noise.

        Parameters
        ----------
        run: base run name (str)
        lineterm: str
            line terminator used for this file set

        Returns
        -------
        waveform
            Waveform, as a nxm array, where n is the number of intensities,
            and m is the length of each waveform
        timebase

        """
        metadata = None
        # handle missing files.

        if datatype not in ["Click", "Tone"]:
            raise ValueError(f"Unknown datatype: {datatype:s}")
        print("READ_ABR4.read_dataset filters: ", highpass, lowpass)
        if datatype == "Click":
            # find click runs for this subject:
            click_runs = self.find_click_files([datapath], subject="", subdir="")
            # print("click runs: ", click_runs)
            if len(click_runs) == 0:
                return None, None
            for run in click_runs:
                waves, tb = self.get_clicks(
                    datapath,
                    subject,
                    subdir,
                    click_runs[run],
                    sample_freq=sample_frequency,
                    highpass=highpass,
                    lowpass=lowpass,
                    fold=fold,
                )
                self.sample_freq = 1.0 / np.mean(np.diff(tb))
                print("self sample freq; ", self.sample_freq)

        elif datatype == "Tone":
            self.sample_freq = sample_frequency  # tone data is sampled at 100 kHz
            tone_runs_avg, tb = self.find_tone_files(datapath, "", "", highpass=highpass, fold=fold)
            if tone_runs_avg is None:
                return None, None
            # now, re-organize the data into a 3d array for the main analysis program
            # The frequency columns must be sorted and aligne
            self.frlist = list(tone_runs_avg.keys())
            frequencies = list(set([f[0] for f in self.frlist]))  # from the keys.
            waves = np.zeros((len(self.dblist), len(frequencies), len(tb)))
            empty_trace = np.zeros(len(tb))
            n = 0
            # print("frequencies, dblist: ", frequencies, self.dblist)
            try:
                for ifr, freq in enumerate(sorted(frequencies)):
                    for idb, db in enumerate(self.dblist):
                        if len(tone_runs_avg[(freq, db)]) == 0:
                            waves[idb, ifr, :] = empty_trace
                        else:
                            waves[idb, ifr, :] = tone_runs_avg[(freq, db)][0].squeeze()
                        n += 1
            except:
                raise ValueError(
                    f"Error in reading tone data: {n:d}, {datapath!s}, {subject!s}, {freq}, {db}"
                )
                # print("readdataset wave shape: ", waves.shape)

        if metadata is None:
            metadata = {
                "type": "ABR4",
                "filename": str(self.filename),
                "subject_id": "no id",
                "subject": subject,
                "age": 0,
                "sex": "ND",
                "stim_type": datatype,
                "stimuli": {"dblist": self.dblist, "freqlist": sorted(self.frequencies)},
                "amplifier_gain": 1.0,  # already accounted for in the dataR.amplifier_gain,
                "scale": "V",
                "V_stretch": 0.5,
                "strain": "ND",
                "weight": 0.0,
                "genotype": "ND",
                "record_frequency": self.sample_freq,
                "highpass": highpass,
                "lowpass": lowpass,
            }
        else:

            metadata = {
                "type": "ABR4",
                "filename": str(self.filename),
                "subject_id": "no id",
                "subject": subject,
                "age": 0,
                "sex": "ND",
                "amplifier_gain": 1.0,  # already accounted for in the data: amplifier_gain,
                "stim_type": datatype,
                "stimuli": {"dblist": self.dblist, "freqlist": sorted(self.frequencies)},
                "scale": "V",
                "V_stretch": 0.5,
                "strain": "ND",
                "weight": 0.0,
                "genotype": "ND",
                "record_frequency": self.sample_freq,
                "highpass": highpass,
                "lowpass": lowpass,
            }
        # before returning, sort the waveforms in ascending order of level.
        dbs = metadata["stimuli"]["dblist"]
        print("read dataset wave shape: ", waves.shape)
        print("original dbs: ", dbs)
        if dbs[-1] < dbs[0]:
            print("would need to sort data)")
            waves = np.flip(waves, axis=0)
            metadata["stimuli"]["dblist"] = dbs[::-1]
            exit()
        return waves, tb, metadata

    def find_click_files(self, datapath, subject, subdir):
        print(datapath, subject, subdir)
        for dpath in datapath:
            directory = Path(dpath, subject, subdir)
            if not directory.is_dir():
                directory = directory.parent

            print("Data found: ", str(directory))
            datafiles = list(directory.rglob(f"*.txt"))
            click_runs = {}
            self.filename = directory
            for df in datafiles:
                m = re.match(re_click, df.name)
                if m is not None:
                    click_runs[df.name[:13]] = {
                        "p": f"{df.name[:14]}p.txt",
                        "n": f"{df.name[:14]}n.txt",
                        "SPL": f"{df.name[:14]}SPL.txt",
                    }
                    df_datetime = f"{df.name[:14]}SPL.txt"
                    # print(df_datetime, re.match(re_spl, df_datetime))
            # print("Found runs: ", click_runs)
            return click_runs

    def find_tone_files(
        self, datapath, subject, subdir, highpass: Union[float, None] = None, fold: bool = False
    ):
        """find_tone_files find the tone files in this directory
        The result is a dictionary whose keys are the frequency and intensity pairs,
        and whose values are a list of the csv (txt) files for the negative and positive
        polarity data, and the SPL and kHz files. The SPL and kHz files are not used in this
        Parameters
        ----------
        datapath : _type_
            _description_
        subject : _type_
            _description_
        subdir : _type_
            _description_

        Returns
        -------
        _type_
            _description_

        Bug: the time base was np.linspace(0, n/fs, n), whose step is n/(n-1) x 1/fs (about 3 us
        too long by 25 ms). Fix: np.arange(n) / fs, exactly one sample per 1/fs (2026-12-15).
        """

        directory = Path(datapath, subject, subdir)
        if not directory.is_dir():
            print(f"Directory: {str(directory):s} was not found")
            exit()

        print("Directory for data found: ", str(directory))
        datafiles = list(directory.rglob(f"*.txt"))
        self.filename = directory
        # first find all of the runs with at least one of an n or p files associated with tone stimuli.
        run_times = []
        for df in datafiles:
            runtime = df.name[:13]
            if runtime not in run_times:
                run_times.append(runtime)

        # get the data into two dictionaries, one for each polarity.
        # the keys for each dictionary are tuples of (db, freq)
        tone_runs_n = {}  # negative polirity
        tone_runs_p = {}  # positive polirity
        # the traces will be appened as a list of each db, freq pairing
        # This allows us to average traaces when multpile runs were done for the same
        # stimulus condition.
        print("tone run_times: ", run_times)
        frequencies = []
        spls = []
        # first generate ALL of the frequencis/spl pairs in the runs for this subject
        for run_time in run_times:
            run_files = [datafile for datafile in datafiles if datafile.name.startswith(run_time)]
            spl_file = Path(run_files[0].parent, f"{run_files[0].name[:14]}SPL.txt")
            if not spl_file.is_file():
                spl_list = np.linspace(20, 90, endpoint=True, num=8)
            else:
                spl_list = pd.read_csv(spl_file, header=None, usecols=[0]).values.squeeze()
                if len(spl_list) == 0:
                    spl_list = pd.read_csv(spl_file, header=None).values.squeeze()
            khz_file = Path(run_files[0].parent, f"{run_files[0].name[:14]}kHz.txt")
            if not khz_file.is_file():
                continue  # probably a click group, so skip the freqs.
            # old
            khz_list_1 = pd.read_csv(
                khz_file, sep=r"[ \t\r\n]+", header=None, engine="python"
            ).values.squeeze()
            # sometimes in rows without a return
            # khz_list_2 = pd.read_csv(khz_file, sep=r"[ \t]+", header=None, engine="python").values.squeeze()
            # # print(type(khz_list_1), type(khz_list_2), khz_list_1.shape, khz_list_1.ndim, khz_list_2.ndim, khz_list_1.shape, khz_list_2.shape)
            if khz_list_1.ndim == 0:
                khz_list_1 = [khz_list_1]
            # elif khz_list_1.ndim == 1:
            #     khz_list = khz_list_1
            # else:
            #     khz_list = [khz_list_2]
            # print("\nKhz file: ", khz_file.name)
            # print("    Khz list_1: ", khz_list_1)
            # # print("    Khz list_2: ", khz_list_2)
            khz_list = [float(k) for k in khz_list_1 if not np.isnan(k)]
            # print("    Khz list: ", khz_list)
            for khz in khz_list:
                if int(float(khz)) not in frequencies:
                    frequencies.append(int(float(khz)))
                for spl in spl_list:
                    run_key = (int(float(khz)), int((float(spl))))
                    if run_key not in tone_runs_n.keys():
                        tone_runs_n[run_key] = []
                    if run_key not in tone_runs_p.keys():
                        tone_runs_p[run_key] = []
        if len(datafiles) == 0:
            return None, None

        # now read the data into the dictionaries
        # and assign the data to the appropriate key in the dictionary

        for datafile in datafiles:
            match_tonefile = re.match(re_tone_pn, datafile.name)
            if match_tonefile is None:
                continue  # not a tone file
            filename = match_tonefile.group()
            # get polarity group
            if "-p-" in filename:
                target = "p"
            elif "-n-" in filename:
                target = "n"
            else:
                raise ValueError(f"Unknown target: {filename}")

            # get the frequency for this data file.
            # The data structure is such that EACH file holds data from
            # only one frequency (but all spls at that frequency)
            frequency = match_tonefile.group(2)
            # read the data
            data = pd.io.parsers.read_csv(
                datafile,
                sep=r"[\t ]+",
                lineterminator=r"[\r\n]+",  # lineterm,
                skip_blank_lines=True,
                header=None,
                names=spl_list,
                engine="python",
            )
            data = data.values

            if np.isnan(data[-1, :]).any():
                data[-1, :] = data[-2, :]

            data = np.array(data).T
            for ispl, spl in enumerate(spl_list):
                spl_asint = int(float(spl))
                if spl_asint not in spls:
                    spls.append(spl_asint)
                key = (int(float(frequency)), spl_asint)
                if highpass is not None:
                    data[ispl] = self.FILT.SignalFilter_HPFButter(
                        data[ispl],
                        HPF=highpass,
                        samplefreq=self.sample_freq,
                        NPole=4,
                        bidir=True,
                    )
                if key not in tone_runs_p.keys():
                    tone_runs_p[key] = []
                if key not in tone_runs_n.keys():
                    tone_runs_n[key] = []
                    # raise ValueError(f"Key {key} not found in tone_runs_p for datafile: {str(datafile):s}")
                if target == "p":
                    tone_runs_p[key].append(data[ispl])
                elif target == "n":
                    tone_runs_n[key].append(data[ispl])
                else:
                    raise ValueError(f"Unknown target: {target}")
        # exit()
        self.tone_runs_p = tone_runs_p
        self.tone_runs_n = tone_runs_n
        self.frequencies = frequencies
        if frequencies is None or len(frequencies) == 0:
            return None, None
        self.dblist = spls
        avg = self.abr4_average()
        tb = np.arange(data.shape[1]) / self.sample_freq
        return avg, tb

    def abr4_average(self):
        frequencies = sorted(self.frequencies)
        # print("frequencies: ", frequencies)
        spls = sorted(self.dblist)

        tone_runs_avg = {}
        for ifr, frdb in enumerate(frequencies):
            for idb, spl in enumerate(spls[-1::-1]):
                key = (frdb, spl)
                if len(self.tone_runs_p[key]) > 0:  # data in the keys
                    if len(self.tone_runs_p[key]) > 1:
                        self.tone_runs_p[key] = np.array(self.tone_runs_p[key])
                        self.tone_runs_p[key] = np.mean(self.tone_runs_p[key], axis=0)

                    if len(self.tone_runs_n[key]) > 1:
                        self.tone_runs_n[key] = np.array(self.tone_runs_n[key])
                        self.tone_runs_n[key] = np.mean(self.tone_runs_n[key], axis=0)

                d_avg = np.mean([self.tone_runs_p[key], self.tone_runs_n[key]], axis=0)
                tone_runs_avg[key] = d_avg
        self.tone_runs_avg = tone_runs_avg
        return tone_runs_avg

    def get_clicks(
        self,
        datapath,
        subject,
        subdir,
        run,
        sample_freq: float = None,
        highpass: Union[float, None] = None,
        lowpass: Union[float, None] = None,
        fold: bool = False,
    ):
        """
        Bugs (fixed in abr_analyzer2/src/tools/read_abr4.py, merged here 2026-12-09):
        1. A NaN last sample in the positive file was replaced with "pvals = pvals[-2]",
           which assigned one value to the whole column. Fix: only the last sample is
           replaced, with the one before it.
        2. A NaN last sample in the negative file was not replaced, so the trace ended in
           NaN. Fix: the same replacement as for the positive file.
        3. The two polarities were summed, doubling the amplitude. Fix: they are averaged,
           as in the fold branch and in viewer/abr_files.py.
        The files are read, and the fixes made, by read_pn_pair; get_clicks puts the levels
        in its own order (the reverse of the file) and folds the responses if asked.
        Tested in tests/test_read_abr4.py.
        4. The time base was np.linspace(0, n/fs, n), whose step is n/(n-1) x 1/fs (about 3 us
           too long by 25 ms). Fix: np.arange(n) / fs, exactly one sample per 1/fs (2026-12-15).
        """
        # do a quick check to see if there are subdirectories for tones and clicks:
        # print("subdir: ", subdir)
        if datapath.name == "Click":
            print("run (spl file for click data): ", run["SPL"])
        # if subdir == "":
        #     test_dir = Path(datapath, subject, "Clicks")
        #     if test_dir.is_dir():
        #         subdir = "Clicks"
        #     test_dir = Path(datapath, subject, "Click")
        #     if test_dir.is_dir():
        #         subdir = "Click"

        spl_file = Path(datapath, run["SPL"])
        # print("spl_file: ", spl_file, spl_file.is_file(), subdir)
        if not spl_file.is_file():
            subdir = ""
            # spl_file = Path(datapath, subject, subdir, run["SPL"])
            splf_ile = Path(datapath, run["SPL"])
            if not spl_file.is_file():
                CP.cprint("r", f"    ABR_Reader.read_dataset: Did not find SPL file: {spl_file!s}")
                raise FileNotFoundError(f"Did not find SPL file: {spl_file!s}")

        pos_file = Path(datapath, run["p"])
        neg_file = Path(datapath, run["n"])
        # pos_file = Path(datapath, subject, subdir, run["p"])
        # neg_file = Path(datapath, subject, subdir, run["n"])
        if not pos_file.is_file():
            CP.cprint("r", f"    ABR_Reader.read_dataset: Did not find pos file: {pos_file!s}")
            return None, None
        if not neg_file.is_file():
            CP.cprint("r", f"    ABR_Reader.read_dataset: Did not find neg file: {neg_file!s}")
            return None, None
        CP.cprint("c", f"    ABR_Reader.read_dataset: Reading from: {pos_file!s} and {neg_file!s}")

        if not spl_file.is_file():  # missing spl file, substitute standard values
            spllist = np.linspace(20, 90, endpoint=True, num=15)
        else:
            spllist = pd.read_csv(spl_file, header=None).values.squeeze()

        self.dblist = spllist
        self.frlist = [0]
        # (n_levels, n_samples) in file order, polarities averaged (bugs 1-3 in the docstring)
        averaged = read_pn_pair(pos_file, neg_file, spllist)
        nlevels, npoints = averaged.shape
        self.sample_freq = sample_freq
        tb = np.arange(npoints) / self.sample_freq

        npoints = tb.shape[0]
        n2 = int(npoints / 2)
        #  waves are [#db, #fr, wave]
        if fold:
            waves = np.zeros((nlevels, len(self.frlist), n2))
            tb = tb[:n2]
        else:
            waves = np.zeros((nlevels, len(self.frlist), npoints))

        # app = pg.mkQApp("summarize abr4 output")
        # win = pg.GraphicsLayoutWidget(show=True, title="ABR Data Plot")
        # win.resize(800, 600)
        # win.setWindowTitle(f"awwww")
        # symbols = ["o", "s", "t", "d", "+", "x"]
        # win.setBackground("w")
        # pl = win.addPlot(title=f"abr")

        # the click files store the highest level first: reverse them
        if fold:
            for j, fr in enumerate(self.frlist):
                for i1 in range(nlevels):
                    i = nlevels - i1 - 1
                    waves[i, j] = (averaged[i1, :n2] + averaged[i1, n2:]) / 2.0
        else:
            for j, fr in enumerate(self.frlist):
                for i1 in range(nlevels):
                    i = nlevels - i1 - 1
                    waves[i, j] = averaged[i1]
        if highpass is not None:
            # print("get clicks: higpass, samplefreq: ", highpass, self.sample_freq)
            for i in range(waves.shape[0]):
                for j in range(waves.shape[1]):
                    waves[i, j] = self.FILT.SignalFilter_HPFButter(
                        waves[i, j], HPF=highpass, samplefreq=self.sample_freq, NPole=4, bidir=True
                    )
        if lowpass is not None:
            # print("get clicks: lowpass, samplefreq: ", lowpass, self.sample_freq)
            for i in range(waves.shape[0]):
                for j in range(waves.shape[1]):
                    waves[i, j] = self.FILT.SignalFilter_LPFButter(
                        waves[i, j], LPF=lowpass, samplefreq=self.sample_freq, NPole=4, bidir=True
                    )

        if self.invert:
            waves = -waves

        return waves, tb
