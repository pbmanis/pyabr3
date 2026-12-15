# init
"""
Bug: this file ran "import src.pyabr3", so importing the package loaded the Qt
acquisition GUI and the hardware modules, even when only the data readers were needed.
Fix: the import was removed; main.py imports the GUI itself.

The version is set only in pyproject.toml (YYYY.M.D.patch) and read from the installed
package (pyabr3.version); __version__ is kept for the modules that use it.
"""

from pyabr3.version import get_version

__version__: str = get_version()
