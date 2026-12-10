"""
Reading of the MATLAB calibration files (.cal) written by the ABR4 calibration programs.

This module has no Qt, pyqtgraph or hardware imports, so it can be used by analysis
programs that only read data. Plotting of the calibrations is in pyabr3.read_calibration.
"""

from pathlib import Path

import scipy.io

"""File structure is: 
CAL.RefSPL = CALIBRATION.SPLCAL.maxtones;
CAL.Freqs = spkr_freq; [1]
CAL.maxdB = maxdB; [2]
CAL.dBSPL = dbspl_cs; [3]
CAL.dBSPL_bp = dbspl_bp;
CAL.dBSPL_nf = dbspl_nf; [4]
CAL.Vmeas = Vrms_cs; [5]
CAL.Vmeas_bp = Vrms_bp; [6]
CAL.Gain = 20; % dB setting microphone amplifier gain
CAL.CalAttn = CALIBRATION.SPKR.CalAttn; % attenuator setting at which calibration was done
CAL.Speaker = Speaker;
CAL.Microphone = Mic;
CAL.Date = date;
CAL.DateTime = datetime();

cs refers to cosinor measurements.
bp refers to bandpass (narrow band filter)
nf refers to noise floor.
maxdB refers to max sound pressure level at 0 dB attenuation.

"""

def get_calibration_data(fn):
    if not Path(fn).is_file():
        raise ValueError(f'Calibration file: {str(fn):s} not found')
        exit()
    dm = scipy.io.loadmat(fn, appendmat=False,  squeeze_me=True)
    print(fn)
    d = dm["CAL"].item()
    caldata = {}
    caldata['refspl'] = d[0]
    # print("Ref SPL: ", caldata['maxspl'])
    caldata['freqs'] = d[1]
    caldata['maxdb'] = d[2]
    caldata['db_cs'] = d[3]
    caldata['db_bp'] = d[4]
    caldata['db_nf'] = d[5]
    caldata['vm_cs'] = d[6]
    caldata['vm_bp'] = d[7]
    caldata['gain'] = d[8]
    caldata['calattn'] = d[9]
    caldata['spkr'] = d[10]
    caldata['mic'] = d[11]
    caldata['date'] = d[12]
    caldata['filename'] = fn

    return caldata

def get_microphone_calibration(fn):
    dm = scipy.io.loadmat(fn, appendmat=False,  squeeze_me=True)
    # print(fn)
    """
     MIC is a structure with the following fields:

          Gain: 20  # amplifier gain
        RefSig: 94  # level used for the calibration in this file
          Vrms: 0.0395  # raw rms microphone voltage, in V
        Vref_c: 0.0286  # cosinor measure of microphone voltage, in Vrms
       Vref_bp: 0.0389  # bandpassed measure of microphone voltae, in Vrms
    Microphone: '7016#10252'  # identiy of the the microphone
          Date: '11-Jan-2022'  # date of calibration
      dBPerVPa: -48.2029   # sensitivity
       mVPerPa: 3.8892   # calibration factor
    """
    d = dm["MIC"].item()
    micdata = {}
    micdata['cal_gain'] = d[0]
    micdata['cal_ref'] = d[1]
    micdata['Vrms'] = d[2]
    micdata['Vref_c'] = d[3]
    micdata['Vref_bp'] = d[4]
    micdata["microphone"] = d[5]
    micdata["date"] = d[6]
    micdata["dBPerVPa"] = d[7]
    micdata["mVPerPa"] = d[8]
    # print(micdata)
    return micdata
