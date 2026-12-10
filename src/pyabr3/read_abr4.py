import datetime
import re
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
import pyqtgraph as pg
import scipy
from matplotlib import pyplot as plt
from pylibrary.tools import cprint as CP
from pyqtgraph.Qt import QtCore, QtGui

from pyabr3.readers import parse_ages
from pyabr3.readers import filter_util as filter_util

from pyabr3 import read_abr as RA
# the reading is in pyabr3.readers.abr4, which has no Qt imports
from pyabr3.readers.abr4 import (
    ABR4Reader,
    find_datasets,
    re_click,
    re_khz,
    re_spl,
    re_tone_n,
    re_tone_p,
    re_tone_pn,
)


class READ_ABR4(ABR4Reader):
    """ABR4Reader (pyabr3.readers.abr4) with plotting of the ABR4 data."""

    def abr4_plot(self, waves: np.ndarray, tb: np.ndarray, frequencies, spls):
        """abr4_plot Plot the tone_runs (could be averaged, or p or n runs)
        This is mostly for testing to be sure the data is getting where it needs to be

        Returns
        -------
        _type_
            _description_
        """
        from matplotlib import pyplot as mpl
        from pylibrary.plotting import plothelpers as PH

        frequencies = sorted(frequencies)
        spls = sorted(spls)
        P = PH.regular_grid(
            len(spls),
            len(frequencies),
            order="rowsfirst",
            figsize=(12, 8),
            verticalspacing=0.03,
            horizontalspacing=0.01,
            margins={"leftmargin": 0.1, "rightmargin": 0.1, "topmargin": 0.1, "bottommargin": 0.1},
        )

        v_min = 0
        v_max = 0

        for ifr, frdb in enumerate(frequencies):
            for idb, spl in enumerate(spls):
                PH.noaxes(P.axarr[idb, ifr])
                P.axarr[idb, ifr].plot(  # convert to microvolts
                    t, np.array(waves[len(spls) - idb - 1, ifr]) * 1e6, linewidth=0.5, color="k"
                )
                PH.referenceline(P.axarr[idb, ifr], 0.0, color="grey", linestyle="--")
                vax = P.axarr[idb, ifr].get_ylim()
                v_min = min(v_min, vax[0])
                v_max = max(v_max, vax[1])
                P.axarr[idb, ifr].set_title(f"{frdb:d} kHz, {spls[len(spls)-idb-1]:d} dB SPL")
        v_scale = np.max([-v_min, v_max])
        for ifr, frdb in enumerate(frequencies):
            for idb, spl in enumerate(spls[-1::-1]):
                P.axarr[idb, ifr].set_ylim(-v_scale, v_scale)
        mpl.text(
            0.96,
            0.01,
            s=datetime.datetime.now(),
            fontsize=6,
            ha="right",
            transform=P.figure_handle.transFigure,
        )

        mpl.show()

    def plot_dataset(
        self,
        AR: object,
        datatype: str,
        subject: str,
        topdir: Union[str, Path],
        subdir: Union[str, Path],
        highpass: Union[float, None],
        maxdur: float,
        hide_treatment: bool = False,
        metadata: Union[dict, None] = None,
        pdf=None,
    ):
        """plot_dataset
        Plot the dataset for the given subject and stimulus type

        Parameters
        ----------
        AR : read_abr instance
            _description_
        datatype : str
            "click" or "tone"
            _description_
        subject : str
            subject name (file)
        topdir : Path, str
            path to the data
        subdir : str,
            subdirectory for the data
        highpass : Union[None, float]
            High pass filter, Hz
        maxdur : float
            plot duration in milliseconds
        pdf : object, optional
            a pdf object for pdfpages by default None
        """
        w, t, metadata = self.read_dataset(
            subject=subject,
            datapath=topdir,
            subdir=subdir,
            datatype=datatype,
            highpass=highpass,
        )
        if w is None:  # no data for this stimulus type
            return
        # average = R.abr4_average()
        # w, t = R.read_dataset(fn, datatype="tones", subject ="")
        # R.plot_waveforms(stim_type="click", waveform=w, tb=t, fn=fn)
        # print("w, t, db, fr: ", w.shape, t.shape, len(R.dblist), len(R.frlist))
        # print("db: ", R.dblist)
        # print(fn)
        # print("R.record freq: ", R.sample_freq)

        # R.abr4_plot(waves=w, tb=t, frequencies = R.frequencies, spls=R.dblist)
        # exit()
        AR.plot_abrs(
            acquisition="ABR4",
            abr_data=w,
            tb=t,
            stim_type=datatype,
            scale="V",
            V_stretch=0.5,
            dblist=self.dblist,
            frlist=sorted(self.frequencies),
            metadata=metadata,
            maxdur=maxdur,
            use_matplotlib=True,
            live_plot=False,
            pdf=pdf,
        )


def make_excel(subject_list):
    # filenames will be of form: "CBA_F_N000_p30_NT"
    df = pd.DataFrame(columns=["Subject", "Age", "sex", "treatment"])
    for subject in subject_list:
        subj_data = subject.name.split("_")
        subj_name = f"{subj_data[0]:s}_{subj_data[2]:s}"
        subj_age = subj_data[3]
        subj_age = parse_ages.ISO8601_age(subj_age)
        subj_treat = subj_data[4]
        subj_sex = subj_data[1]
        df_subject = pd.Series(
            {"Subject": subj_name, "Age": subj_age, "treatment": subj_treat, "sex": subj_sex}
        )
        df = pd.concat([df, df_subject.to_frame().T], ignore_index=True)
    df.to_excel("CBA_ABR4_subjects.xlsx")


if __name__ == "__main__":

    from matplotlib.backends.backend_pdf import PdfPages

    AR = RA.AnalyzeABR()
    ABR4 = READ_ABR4()
    # Load the data
    # fn = "/Volumes/Pegasus_004/ManisLab_Data3/abr_data/Reggie_E/B2S_Math1cre_M_10-8_P36_WT/"
    # fn = Path(fn)

    datatype = "tone"
    if datatype == "tone":
        subdir = "Tones"
    elif datatype == "click":
        subdir = "Click"
    else:
        raise ValueError(f"Unknown datatype: {datatype:s}")
    subdir = ""
    subject = "CBA_M_N001_P21_NT"
    highpass = 300

    maxdur = 14.0
    topdir = "/Volumes/Pegasus_002/ManisLab_Data3/abr_data/Reggie_CBA_Age"  # CBA_18_Months"
    # fn = Path(topdir)
    # if not fn.is_dir():
    #     raise ValueError(f"File: {str(fn):s} not found")
    #     exit()

    dirpath = Path(topdir)
    if not dirpath.is_dir():
        raise FileNotFoundError(f"Directory: {str(dirpath):s} not found")
    subject_list = list(dirpath.glob("CBA*"))

    make_excel(subject_list)

    with PdfPages("ABR4_dataset_clicks.pdf") as pdf:

        for subject in subject_list:
            print("Subject: ", subject)

            ABR4.plot_dataset(
                AR,
                datatype=datatype,
                subject=subject,
                topdir=topdir,
                subdir=subdir,
                highpass=highpass,
                maxdur=maxdur,
                pdf=pdf,
            )
