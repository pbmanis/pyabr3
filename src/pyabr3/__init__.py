# init
"""
Bug: this file ran "import src.pyabr3", so importing the package loaded the Qt
acquisition GUI and the hardware modules, even when only the data readers were needed.
Fix: the import was removed; main.py imports the GUI itself.
The version path in pyproject.toml ([tool.pdm.version]) points to this file.
"""

__version__ = "0.6.0"
