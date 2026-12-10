import datetime
import pathlib
import pickle
import platform
from pathlib import Path
from string import ascii_letters
from typing import Union

import numpy as np
import pandas as pd
import pyqtgraph as pg
from matplotlib import pyplot as mpl
from pylibrary.plotting import styler as ST
from pylibrary.tools import cprint as CP

# import ephys.tools.get_configuration as GETCONFIG
from pyabr3 import get_configuration as GETCONFIG
from pyabr3 import plothelpers as mpl_PH
from pyabr3.readers import abr_regexs as REX
from pyabr3.readers import filter_util as filter_util
from pyabr3.readers import parse_ages as PA
from pyabr3.readers.pyabr3_files import ABRFileReader
from pyabr3.readers.pyabr3_series import (
    SERIES_FILE,
    is_high_folder,
    merge_series,
    read_high_series,
    read_pyabr3_series,
)
from pyabr3 import read_calibration as read_calibration

use_matplotlib = True
from pylibrary.plotting import plothelpers as PH

class AnalyzeABR(ABRFileReader):
    """Analysis and plotting of pyabr3 data. Reading and averaging of the data files
    (and the setup in __init__) are in pyabr3.readers.pyabr3_files.ABRFileReader."""

    def get_experiment(
        self, config_file_name: Union[Path, str] = "experiments.cfg", exptname: str = None
    ):
        datasets, experiments = GETCONFIG.get_configuration(config_file_name)
        if exptname in datasets:
            self.experiment = experiments[exptname]
        else:
            raise ValueError(
                f"Experiment {exptname} not found in the configuration file with datasets={datasets!s}"
            )

    def show_calibration(self, fn):
        # d = self.read_abr_file(fn)
        # dbc = self.convert_attn_to_db(20.0, 32000)
        # print(dbc)
        read_calibration.plot_calibration(self.caldata)

    def show_calibration_history(self):
        fn = "abr_data/calibration_history"
        files = list(Path(fn).glob("frequency_MF1*.cal"))
        cal_files = []
        creation_dates = []
        for j, f in enumerate(files):
            cal_files.append(read_calibration.get_calibration_data(f))
            creation_dates.append(f.stat().st_ctime)
        app = pg.mkQApp("Calibration Data Plot")
        win = pg.GraphicsLayoutWidget(show=True, title="ABR Data Plot")
        win.resize(800, 600)
        win.setWindowTitle(f"Calibration History")
        symbols = ["o", "s", "t", "d", "+", "x"]
        win.setBackground("w")
        pl = win.addPlot(title=f"Calibration")
        # li = pg.LegendItem()
        # li.setColumnCount(2)

        # li.setParentItem(pl)
        pl.setLogMode(x=True, y=False)
        pl.addLegend()
        pl.legend.setOffset((0.1, 0))
        pl.legend.setColumnCount(2)
        for cd in sorted(creation_dates):
            i = creation_dates.index(cd)
            caldata = cal_files[i]
            freqs = caldata["freqs"]
            if "2022" in caldata["date"]:
                continue
            # pl.plot(freqs, caldata['maxdb'], pen='r', name="Max SPL (0 dB Attn)")
            pl.plot(
                freqs,
                caldata["db_cs"],
                pen=pg.mkPen(i, len(cal_files), width=2),
                symbolPen=pg.mkPen(i, len(cal_files)),
                symbol=symbols[i % len(symbols)],
                symbolSize=7,
                name=f"{caldata['date']:s}",
            )
            # li.addItem(pl.legend.items[-1][1], f"{caldata['date']:s}")
            # pl.plot(freqs, caldata['db_bp'], pen='g', name=f"Measured dB SPL, attn={caldata['calattn']:.1f}, bandpass")
            # pl.plot(freqs, caldata['db_nf'], pen='b', name="Noise Floor")
            # pl.setLogMode(x=True, y=False)
        pl.setLabel("bottom", "Frequency", units="Hz")
        pl.setLabel("left", "dB SPL")
        pl.showGrid(x=True, y=True)
        # text_label = pg.LabelItem(txt, size="8pt", color=(255, 255, 255))
        # text_label.setParentItem(pl)
        # text_label.anchor(itemPos=(0.5, 0.05), parentPos=(0.5, 0.05))

        pg.exec()

    def show_stimuli(self, fn):
        d = self.read_abr_file(fn)
        stims = list(d["stimuli"].keys())
        wave = d["stimuli"][stims[0]]["sound"]
        pg.plot(wave)
        pg.exec()

    ###########################################################################

    def plot_abrs(
        self,
        abr_data: np.ndarray,
        tb: np.ndarray,
        waveana: object,
        scale: str = "V",
        ax_plot: Union[object, None] = None,
        acquisition: str = "pyabr3",
        V_stretch: float = 1.0,
        stim_type: str = "Click",
        dblist: Union[list, None] = None,
        frlist: Union[list, None] = None,
        maxdur: float = 10.0,
        thresholds: Union[list, None] = None,
        csv_filename: Union[str, None] = None,
        metadata: dict = {},
        use_matplotlib: bool = True,
        live_plot: bool = False,
        pdf: Union[object, None] = None,
    ):
        """plot_abrs : Make a plot of the ABR traces, either into a matplotlib figure or a pyqtgraph window.
        If ax_plot is None, then a new figure is created. If ax_plot is not None, then the plot is added to the
        current ax_plot axis.

        Parameters
        ----------
        abr_data : np.ndarray
            the abr data set to plot.
            Should be a 2-d array (db x time)
        tb : np.ndarray
            time base
        scale : str, optional
            scale representation of the data ["uV" or "V"], by default "V"
        ax_plot : Union[object, None], optional
            matplot axis to plot the data into, by default None
        acquisition : str, optional
            what kind of data is being plotted - from ABR4 or pyabr3, by default "pyabr3"
        V_stretch : float, optional
            Voltage stretch factor, by default 1.0
        stim_type : str, optional
            type of stimulus - click or tone, by default "click"
        dblist : Union[list, None], optional
            intensity values, by default None
        frlist : Union[list, None], optional
            frequency values, by default None
        maxdur : float, optional
            max trace duration, in msec, by default 14.0
        metadata : dict, optional
            a dictionary of metadata returned from reading the data file, by default {}
        use_matplotlib : bool, optional
            flag to force usage of matplotlib vs. pyqtgraph, by default True
        live_plot : bool, optional
            flag to allow a live plot (pyqtgraph), by default False
        pdf : Union[object, None], optional
            A pdf file object for the output, by default None

        Raises
        ------
        ValueError
            _description_
        ValueError
            _description_
        """
        # print("metadata: ", metadata)
        sninfo = Path(metadata["filename"]).parent.parent.name
        subid = REX.re_subject.search(sninfo)

        amplifier_gain = metadata["amplifier_gain"]
        # if subid is not None:
        #     subj = subid.group("subject")
        #     if subj in ["N004", "N006", "N005", "N007"]:
        #         amplifier_gain = 1

        if scale == "uV":
            # amplifier gain has already been accountd for.
            added_gain = 1.0
        elif scale == "V":
            added_gain = 1e6  # convert to microvolts
        else:
            raise ValueError(f"Scale {scale} not recognized, must be 'V' or 'uV'")

        title, page_file_name = self.parse_metadata(metadata, stim_type, acquisition)
        if frlist is None or len(frlist) == 0 or stim_type == "click":
            frlist = [0]
            ncols = 1
            width = 5  # (1.0 / 3.0) * len(dblist) * ncols
            height = 1.0 * len(dblist)
            lmar = 0.15
        else:
            ncols = len(frlist)
            width = 2.0 * ncols
            height = 1.0 * len(dblist)
            lmar = 0.1

        stack_increment = self.experiment["ABR_settings"]["stack_increment"]
        if height > 10.0:
            height = 10.0 * (10.0 / height)
        if use_matplotlib:
            if ax_plot is None:  # no external plot to use
                P = mpl_PH.regular_grid(
                    cols=ncols,
                    rows=len(dblist),
                    order="rowsfirst",
                    figsize=(width, height),
                    verticalspacing=0.01,
                    horizontalspacing=0.03,
                    margins={
                        "leftmargin": lmar,
                        "rightmargin": 0.05,
                        "topmargin": 0.15,
                        "bottommargin": 0.10,
                    },
                )

                # check the data type to build the datasets


                print("title: ", title)
                P.figure_handle.text(0.5, 0.99, s=title, fontsize=11, ha="center", va="top")
                ax = P.axarr
            else:
                ax = ax_plot

            v_min = 0.0
            v_max = 0.0
            n = 0
            colors = [
                "xkcd:raspberry",
                "xkcd:red",
                "xkcd:orange",
                "xkcd:golden yellow",
                "xkcd:green",
                "xkcd:blue",
                "xkcd:purple",
                "xkcd:bright violet",
            ]
            click_colors = [
                "xkcd:azure",
                "xkcd:lightblue",
                "xkcd:purple",
                "xkcd:orange",
                "xkcd:red",
                "xkcd:green",
                "xkcd:golden yellow",
            ]
            n_click_colors = len(click_colors)
            refline_ax = []
            # print("dblist: ", dblist)
            df_abr_waves = pd.DataFrame()

            for j, fr in enumerate(range(ncols)):  # enumerate(abr_data.keys()):
                for i, db in enumerate(dblist):
                    db = float(db)
                    delta_y = 0.0
                    if ax_plot is not None:  # single axis
                        ax = ax_plot
                        delta_y = stack_increment * i
                    else:  # multiple axes
                        ax = P.axarr[len(dblist) - i - 1, j]
                        delta_y = 0
                    if not i % 2:
                        ax_plot.text(
                            -0.2, delta_y, f"{int(db):d}", fontsize=8, ha="right", va="center"
                        )
                    npts = abr_data.shape[-1]
                    n_disp_pts = int(
                        maxdur * 1e-3 * metadata["record_frequency"]
                    )  # maxdur is in msec.
                    if n_disp_pts < npts:
                        npts = n_disp_pts
                    # print("added_gain: ", added_gain)
                    if abr_data.ndim > 3:
                        abr_data = abr_data.squeeze(axis=0)
                    if stim_type == "Click":
                        plot_data = added_gain * abr_data[0, i, :] / amplifier_gain
                    else:
                        plot_data = added_gain * abr_data[i, j, :] / amplifier_gain
                    # print("thresholds in plot_abrs: ", thresholds)
                    if (
                        thresholds is not None
                        and isinstance(thresholds, list)
                        and len(thresholds) < j
                        and np.abs(db - thresholds[j]) < 1
                    ):
                        CP.cprint(
                            "c", f"** Found threshold, db: {db!s}, threshold: {thresholds[j]!s}"
                        )
                        ax.plot(
                            tb[:npts] * 1e3,
                            np.zeros_like(plot_data[:npts]) + delta_y,
                            color="xkcd:blue",
                            linewidth=4,
                            clip_on=False,
                            alpha=0.7,
                        )
                    else:
                        pass
                        # if thresholds is None:
                        #     CP.cprint("r", f"** Threshold value is NOne: db: {db!s}")

                        # else:
                        #     CP.cprint("r", f"** DID NOT find threshold, db: {db!s}, threshold: {thresholds[j]!s}")

                    if stim_type in ["Click"]:
                        ax.plot(
                            tb[:npts] * 1e3,
                            plot_data[:npts] + delta_y,
                            color=click_colors[i % n_click_colors],
                            linewidth=1,
                            clip_on=False,
                        )
                        if i == 0:
                            df_abr_waves["time"] = tb[:npts] * 1e3
                        df_abr_waves = pd.concat(
                            [df_abr_waves, pd.DataFrame({f"{dblist[i]:.1f}": plot_data[:npts]})],
                            axis=1,
                        )
                        # ax.plot(waveana.p1_latencies[i]*1e3, waveana.p1_amplitudes[i]+delta_y, 'ro', clip_on=False)
                        # ax.plot(waveana.n1_latencies[i]*1e3, waveana.n1_amplitudes[i]+delta_y, 'bo', clip_on=False)
                        marker_at = 1.0
                        ax.plot(
                            [marker_at, marker_at],
                            [delta_y - 1, delta_y + 1],
                            "k-",
                            clip_on=False,
                            linewidth=0.5,
                        )
                        if i == len(dblist) - 1:
                            ax.text(
                                marker_at,
                                delta_y + 1.5,
                                f"{marker_at:.1f} ms",
                                fontsize=8,
                                ha="center",
                                va="bottom",
                            )
                    else:
                        ax.plot(
                            (tb[:npts]) * 1e3,
                            plot_data[:npts] + delta_y,
                            color=colors[j],
                            clip_on=False,
                        )
                    ax.plot(
                        [tb[0] * 1e3, tb[npts] * 1e3],
                        [delta_y, delta_y],
                        linestyle="--",
                        linewidth=0.3,
                        color="grey",
                        zorder=0,
                    )
                    if ax not in refline_ax:
                        PH.referenceline(ax, reference=delta_y, linewidth=0.5)
                        refline_ax.append(ax)
                    # print(dir(ax))
                    ax.set_facecolor(
                        "#ffffff00"
                    )  # background will be transparent, allowing traces to extend into other axes
                    ax.set_xlim(0, maxdur)
                    # let there be an axis on one trace (at the bottom)

                    # if stack_dir == "up":
                    if i == len(dblist) - 1:
                        if ncols > 1:
                            ax.set_title(f"{frlist[j]} Hz")
                        else:
                            ax.set_title("Click")
                        PH.noaxes(ax)
                    elif i == 0:
                        PH.nice_plot(ax, direction="outward", ticklength=3)
                        ax.set_xlabel("Time (ms)")
                        ticks = np.arange(0, maxdur, 2)
                        ax.set_xticks(ticks, [f"{int(k):d}" for k in ticks])
                    else:
                        PH.noaxes(ax)

                    # elif stack_dir == "down":
                    #     if i == 0:
                    #         if ncols > 1:
                    #             ax.set_title(f"{frlist[j]} Hz")
                    #         else:
                    #             ax.set_title("Click")
                    #         PH.noaxes(ax)
                    #     elif i == len(dblist) - 1:
                    #         PH.nice_plot(ax, direction="outward", ticklength=3)
                    #         ticks = np.arange(0, maxdur, 2)
                    #         ax.set_xticks(ticks, [f"{int(k):d}" for k in ticks])
                    #         ax.set_xlabel("Time (ms)")
                    #     else:
                    #         PH.noaxes(ax)

                    if j == 0:
                        ax.set_ylabel(
                            f"dB SPL",
                            fontsize=8,
                            labelpad=18,
                            rotation=90,
                            ha="center",
                            va="center",
                        )
                        if i == 0:
                            muv = r"\u03BC"
                            PH.calbar(
                                ax,
                                calbar=[-2.5, stack_increment * len(dblist), 1, 1],
                                unitNames={"x": "ms", "y": f"uV"},
                                xyoffset=[0.5, 0.1],
                                fontsize=6,
                            )
                    # ax.set_xlim(0, np.max(tb[:npts]) * 1e3)
                    ax.set_xlim(0, maxdur)

                # ax.set_xticks([1, 3, 5, 7, 9], minor=True)

                n += 1
                if np.max(plot_data[:npts]) > v_max:
                    v_max = np.max(plot_data[:npts])
                if np.min(plot_data[:npts]) < v_min:
                    v_min = np.min(plot_data[:npts])

            # if metadata["type"] == "pyabr3" and stim_type.lower().startswith("click"):
            #     V_stretch = 10.0 * V_stretch
            if csv_filename is not None:
                df_abr_waves.to_csv(csv_filename, index=False)
                CP.cprint("g", f"Saved ABR waveform data to {csv_filename!s}", "green")
            amax = np.max([-v_min, v_max]) * V_stretch
            if amax < 0.5:
                amax = 0.5
            # print(P.axarr.shape, len(dblist), len(frlist))

            for isp in range(len(dblist)):
                if ax_plot is None:
                    for j in range(len(frlist)):
                        P.axarr[isp, j].set_ylim(-amax, amax)
                        P.axarr[isp, j].set_xlim([0, maxdur])
                    # PH.referenceline(ax, linewidth=0.5)
            if ax_plot is None:
                transform = P.figure_handle.transFigure
            else:
                transform = ax_plot.transAxes
            mpl.text(
                0.96, 0.01, s=datetime.datetime.now(), fontsize=6, ha="right", transform=transform
            )
            mpl.text(
                0.02,
                0.01,
                s=f"{page_file_name:s}",
                fontsize=5,
                ha="left",
                transform=transform,
            )

        # else:  # use pyqtgraph
        #     app = pg.mkQApp("ABR Data Plot")
        #     win = pg.GraphicsLayoutWidget(show=True, title="ABR Data Plot")
        #     win.resize(1200, 1000)
        #     win.setWindowTitle(f"File: {str(Path(fn).parent)}")
        #     win.setBackground("w")

        #     lw = pg.LayoutWidget(parent=win)
        #     lw.addLabel(text="Hi there", row=0, col=0, rowspan=1, colspan=len(frlist))
        #     lw.nextRow()

        #     plid = []
        #     if len(frlist) == 0:
        #         frlist = [1]
        #     col = 0

        #     print("stim_type (in pg plotting)", stim_type)
        #     if stim_type not in ["clicks", "click"]:  # this is for tones/interleaved, etc.
        #         ref_set = False
        #         v_min = 0
        #         v_max = 0
        #         for i, db in enumerate(dblist):
        #             row = i  # int(i/5)
        #             for j, fr in enumerate(frlist):
        #                 col = j
        #                 # if tb is None:
        #                 #     npts = len(abr_data[i, j])
        #                 #     tb = np.linspace(0, npts / rec_freq, npts)

        #                 pl = win.addPlot(
        #                     title=f"{dblist[-i-1]} dB, {fr} Hz", col=col, row=row
        #                 )  # i % 5)
        #                 if not ref_set:
        #                     ref_ax = pl
        #                     ref_set = True
        #                 plot_data = 1e6 * abr_data[len(dblist) - i - 1, j] / amplifier_gain
        #                 lpd = len(plot_data)
        #                 if stim_type in ["click", "tonepip"]:
        #                     pl.plot(
        #                         tb[:lpd] * 1e3,
        #                         plot_data,
        #                         pen=pg.mkPen(j, len(dblist), width=2),
        #                         clipToView=True,
        #                     )
        #                 else:
        #                     pl.plot(
        #                         tb[:lpd] * 1e3,
        #                         plot_data,
        #                         pen=pg.mkPen(j, len(dblist), width=2),
        #                         clipToView=True,
        #                     )
        #                 pl.plot(
        #                     tb[:lpd] * 1e3,
        #                     np.zeros_like(plot_data),
        #                     pen=pg.mkPen(
        #                         "grey", linetype=pg.QtCore.Qt.PenStyle.DashLine, width=0.33
        #                     ),
        #                     clipToView=True,
        #                 )
        #                 # pl.showGrid(x=True, y=True)
        #                 if j == 0:
        #                     pl.setLabel("left", "Amp", units="uV")
        #                 if i == len(dblist) - 1:
        #                     pl.setLabel("bottom", "Time", units="ms")
        #                 pl.setYRange(-3.0, 3.0)
        #                 pl.setXRange(0, 10)
        #                 if ref_set:
        #                     pl.setXLink(ref_ax)
        #                     pl.setYLink(ref_ax)
        #                 if np.max(plot_data) > v_max:
        #                     v_max = np.max(plot_data)
        #                 if np.min(plot_data) < v_min:
        #                     v_min = np.min(plot_data)

        #         ref_ax.setYRange(v_min * V_stretch, v_max * V_stretch)

        #     else:  # pyqtgraph
        #         v0 = 0
        #         v = []
        #         for i, db in enumerate(dblist):
        #             if i == 0:
        #                 pl = win.addPlot(title=f"{db} dB, {fr} Hz")  # i % 5)
        #             pl.plot(
        #                 tb * 1e3,
        #                 -v0 + abr_data[i, j] / amplifier_gain,
        #                 pen=pg.mkPen(pg.intColor(i, hues=len(dblist)), width=2),
        #                 clipToView=True,
        #             )
        #             v0 += 1e-6 * amplifier_gain
        #             v.append(v0)
        #             # pl.showGrid(x=True, y=True)
        #             pl.setLabel("left", "Amplitude", units="mV")
        #             pl.setLabel("bottom", "Time", units="s")
        #             label = pg.LabelItem(f"{db:.1f}", size="11pt", color="#99aadd")
        #             label.setParentItem(pl)
        #             label.anchor(itemPos=(0.05, -v0 * 180), parentPos=(0.1, 0))
        #             # pl.setYRange(-2e-6, 2e-6)
        #             plid.append(pl)
        #         for i, db in enumerate(dblist):
        #             label = pg.LabelItem(f"{db:.1f}", size="11pt", color="#99aadd")
        #             label.setParentItem(pl)
        #             label.anchor(itemPos=(0.05, -v[i] * 200), parentPos=(0.1, 0))
        #             # win.nextRow()
        #             for j, fr in enumerate(frlist):
        #                 ax.set_title(f"{self.convert_attn_to_db(db, fr)} dBSPL, {fr} Hz")
        #                 if i == 0:
        #                     ax.set_xlabel("Time (s)")
        #                 if j == 0:
        #                     ax.set_ylabel("Amplitude")
        #                 ax.set_ylim(-50, 50)
        #                 PH.noaxes(ax)
        #                 if i == 0 and j == 0:
        #                     PH.calbar(
        #                         ax,
        #                         calbar=[0, -20, 2, 10],
        #                         scale=[1.0, 1.0],
        #                         xyoffset=[0.05, 0.1],
        #                     )
        #                 PH.referenceline(ax, linewidth=0.5)
        #                 n += 1

        #     pg.exec()

        # # Enable antialiasing for prettier plots
        # pg.setConfigOptions(antialias=True)

    # def check_fsamp(self, d):
    #     if d["record_frequency"] is None:
    #         raise ValueError()
    #     d["record_frequency"] = 24414.0625  # 97656.25
    #     return d["record_frequency"]

    def get_high_merge(self, subject_name: str, high_merge: str = "average", stitch_db=None):
        """How a subject's interleaved plateau runs are merged with its High runs: the
        subject's "high_merge" and "stitch_db" in the experiment's ABR_parameters if it has
        them, otherwise high_merge and stitch_db (see read_and_average_abr_files)."""
        parameters = (self.experiment or {}).get("ABR_parameters") or {}
        subject = parameters.get(subject_name) or {}
        return subject.get("high_merge", high_merge), subject.get("stitch_db", stitch_db)

    def read_and_average_abr_files(
        self,
        filename,
        amplifier_gain=1e4,
        scale: str = "V",
        high_pass_filter: Union[float, None] = None,
        low_pass_filter: Union[float, None] = None,
        maxdur: Union[float, None] = None,
        pdf: Union[object, None] = None,
        high_merge: str = "average",
        stitch_db: Union[float, None] = None,
    ):
        """Read and average the pyabr3 series that filename belongs to (a click run, or one
        interleaved plateau run), with pyabr3.readers.read_pyabr3_series.

        An interleaved plateau run is merged with the Interleaved_plateau_High runs of the
        same date (pyabr3.readers.read_high_series and merge_series), unless filename is in a
        High folder itself. high_merge is "average" (levels in both runs averaged, weighted by
        repetitions), "stitch" (the main run below stitch_db dB, the High run from stitch_db
        up) or "main" (the High runs are not used). A subject's entry in the experiment's
        ABR_parameters (keyed by the subject folder name) can set "high_merge" and
        "stitch_db", and then overrides these arguments.

        Bug: the series index of an interleaved plateau file was ignored (series 000 was
        always read); the index in filename is now used.
        Bug: low_pass_filter was not applied to interleaved plateau runs; it is now.
        Bug: dblist and freqlist were read with eval(); see readers.parse_protocol_list.
        The reading moved to pyabr3/readers/pyabr3_series.py (tests/test_pyabr3_series.py),
        2026-12-10.
        """
        d = self.read_abr_file(filename)
        # print("     Read and average abrs")

        if maxdur is None:
            maxdur = 25.0
        fd = Path(filename).parent
        series_file = SERIES_FILE.match(Path(filename).name)
        if series_file is None:
            raise ValueError(f"Not a pyabr3 click or interleaved plateau file: {filename!s}")

        subject_id = d["subject_data"]["Subject ID"]
        if d["subject_data"]["Age"] != "":
            age = PA.ISO8601_age(d["subject_data"]["Age"])
        else:
            age = 0
        sex = d["subject_data"]["Sex"]
        strain = d["subject_data"]["Strain"]
        if d["subject_data"]["Weight"] != "":
            weight = float(d["subject_data"]["Weight"])
        else:
            weight = 0.0
        genotype = d["subject_data"]["Genotype"]

        # the file name is <date>_<stimulus type>_<series index>_<repetition>.p
        file_parts = Path(filename).stem.split("_")
        date = file_parts[0]
        stim_type = file_parts[1]  # "click" or "interleaved"
        series_index = None if series_file["stimulus"] == "click" else int(series_file["index"])
        abr_data, tb, series_metadata = read_pyabr3_series(
            fd, date, series_index, high_pass_filter=high_pass_filter, low_pass_filter=low_pass_filter
        )
        if series_index is not None and not is_high_folder(fd):
            high_merge, stitch_db = self.get_high_merge(fd.parent.name, high_merge, stitch_db)
            high = None
            if high_merge != "main":
                high = read_high_series(fd, date, high_pass_filter=high_pass_filter, low_pass_filter=low_pass_filter)
            abr_data, tb, series_metadata = merge_series(
                (abr_data, tb, series_metadata), high, mode=high_merge, stitch_db=stitch_db
            )
        dblist = series_metadata["levels"]  # ascending, the order of abr_data
        frlist = series_metadata["frequencies"] if len(series_metadata["frequencies"]) > 0 else [1]
        sample_rate = series_metadata["sample_rate"]
        # print("sample_rate: ", sample_rate, 1.0 / np.mean(np.diff(tb)))
        amp_gain = 1e4

        metadata = {
            "type": "pyabr3",
            "filename": filename,
            "subject_id": subject_id,
            "age": age,
            "sex": sex,
            "stim_type": stim_type,
            "stimuli": {"dblist": dblist, "freqlist": frlist},
            "amplifier_gain": amp_gain,
            "strain": strain,
            "weight": weight,
            "genotype": genotype,
            "record_frequency": sample_rate,
            "highpass": high_pass_filter,
            "high_merge": series_metadata.get("high_merge"),  # None when no High run was merged
        }

        if pdf is not None:
            self.plot_abrs(
                abr_data=abr_data,
                tb=tb,
                waveana=waveana,
                stim_type=stim_type,
                scale=scale,
                dblist=dblist,
                frlist=frlist,
                metadata=metadata,
                maxdur=maxdur,
                highpass=300.0,
                use_matplotlib=True,
                pdf=pdf,
            )
        # print("max time base rad and average: ", np.max(tb))
        return abr_data, tb, metadata

