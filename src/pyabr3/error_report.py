"""
What to tell the user about an error during an acquisition (added 2026-12-10, with
run_log.py; see PyABR.report_error in pyabr_gui.py, which shows the message).

Errors are sorted into four kinds, from the exception and the stage of the acquisition at
which it happened:

    files     the data folder, disk or a file name (the user can usually fix this)
    hardware  setting up or using the TDT, NI or sound card hardware
    protocol  reading the protocol or making its waveforms
    program   anything else: a program or hardware fault, to be sent to the maintainer

Stages: "protocol", "hardware", "files", "acquisition" (presenting and recording) and
"saving" (writing a data file).

No Qt imports.
"""

import errno
from pathlib import Path

FILES, HARDWARE, PROTOCOL, PROGRAM = "files", "hardware", "protocol", "program"

# errors of folders, disks and file names
FILE_ERRNOS = {
    errno.ENOENT,  # no such file or folder
    errno.EACCES,  # permission denied
    errno.EPERM,
    errno.ENOSPC,  # disk full
    errno.EROFS,  # read-only disk
    errno.ENAMETOOLONG,
    errno.ENOTDIR,
    errno.EISDIR,
    errno.EEXIST,
    errno.EINVAL,  # on Windows, an illegal file name
}
FILE_EXCEPTIONS = (FileNotFoundError, PermissionError, NotADirectoryError, IsADirectoryError, FileExistsError)
# exceptions of the hardware libraries, recognized by module so they need not be imported
HARDWARE_MODULES = ("nidaqmx", "tdt", "tdtpy", "pywintypes", "win32com", "comtypes", "pyaudio", "sounddevice")
HARDWARE_EXCEPTION_NAMES = ("CircuitError", "DaqError", "DaqReadError", "DaqWriteError", "com_error")
PROTOCOL_EXCEPTION_NAMES = ("UnreachableLevelError",)

TITLES = {
    FILES: "Data could not be saved",
    HARDWARE: "Hardware problem",
    PROTOCOL: "Protocol problem",
    PROGRAM: "Program error",
}
ADVICE = {
    FILES: (
        "This is usually a setting or the disk, not the program:\n"
        "  - Check that the folder of the Data Path exists and can be written to (a network "
        "drive that is not connected, or a USB disk that was removed, cannot be used).\n"
        "  - Check that the disk is not full.\n"
        '  - A Subject ID or protocol name cannot contain \\ / : * ? " < > | and cannot be very long.\n'
        "Fix the folder, or choose another Data Path, then start again."
    ),
    HARDWARE: (
        "The hardware could not be set up or used:\n"
        "  - Check that the TDT RP2.1 and PA5 and the NI-DAQ (as used) are switched on and "
        "connected by USB, then restart pyabr3.\n"
        "  - Close other programs that use the TDT or NI devices (e.g. OpenEx, zBUS Monitor).\n"
        '  - Check "required_hardware" and "NI_device" in the configuration file.'
    ),
    PROTOCOL: (
        "The protocol could not be prepared:\n"
        "  - Check the levels, frequencies and durations in the protocol file, and save a "
        "corrected copy as a new protocol.\n"
        "  - Levels above the calibrated maximum cannot be produced: lower them, or check the "
        "calibration in use."
    ),
    PROGRAM: (
        "This is a fault in the program or the hardware, not something you did. Recording has "
        "stopped; files already saved are kept."
    ),
}


def _is_from(exc: BaseException, modules: tuple) -> bool:
    return any(type(exc).__module__.split(".")[0] == m for m in modules)


def classify(exc: BaseException, stage: str | None = None) -> str:
    """The kind of an error: FILES, HARDWARE, PROTOCOL or PROGRAM (see the module docstring)."""
    name = type(exc).__name__
    if name in HARDWARE_EXCEPTION_NAMES or _is_from(exc, HARDWARE_MODULES) or stage == "hardware":
        return HARDWARE
    if name in PROTOCOL_EXCEPTION_NAMES or stage == "protocol":
        return PROTOCOL
    if isinstance(exc, OSError) and (
        isinstance(exc, FILE_EXCEPTIONS)
        or (exc.errno in FILE_ERRNOS and (exc.filename is not None or stage in ("files", "saving")))
    ):
        return FILES
    return PROGRAM


def user_message(
    exc: BaseException, stage: str | None, log_file: Path | None, contact: str | None
) -> tuple[str, str]:
    """The title and text of the message for the user.

    Parameters
    ----------
    exc : BaseException
        the error
    stage : str | None
        the stage of the acquisition at which it happened (see the module docstring)
    log_file : Path | None
        the run log (pyabr3.run_log.log_path()); None if none could be written
    contact : str | None
        the maintainer's e-mail address (run_log.maintainer_contact), if the configuration has one

    Returns
    -------
    (title, text)
    """
    kind = classify(exc, stage)
    where = f" (while {STAGE_TEXT.get(stage, stage)})" if stage else ""
    maintainer = f"the maintainer ({contact})" if contact else "the maintainer"
    if log_file is not None:
        details = f"The details are in the log file:\n{log_file!s}"
    else:
        details = "No log file could be written; the details are in the console window."
    text = f"{type(exc).__name__}: {exc!s}{where}\n\n{ADVICE[kind]}\n\n{details}"
    if kind == PROGRAM:
        text += f"\n\nPlease send the log file to {maintainer} by e-mail, with the time of the error."
    else:
        text += f"\n\nIf this does not solve it, send the log file to {maintainer}."
    return TITLES[kind], text


STAGE_TEXT = {
    "protocol": "preparing the protocol",
    "hardware": "setting up the hardware",
    "files": "making the data folder",
    "acquisition": "presenting stimuli and recording",
    "saving": "saving a data file",
}
