"""
Colour printing for the readers, the same as pylibrary.tools.cprint.

pylibrary.tools.cprint itself has no Qt imports, but "from pylibrary.tools import cprint"
runs pylibrary/tools/__init__.py, which imports fileselector and with it Qt. The readers
must not import Qt, so they use this copy. It can be removed when pylibrary.tools no
longer imports its submodules on import.
"""

colors = {'red': '\x1b[31m', 'r': '\x1b[31m',
          'orange': '\x1b[48:5:208:0m', 'o': '\x1b[48:5:208:0m',
          'yellow': '\x1b[33m', 'y': '\x1b[33m',
          'green': '\x1b[32m', 'g': '\x1b[32m',
          'magenta': '\x1b[35m', 'm': '\x1b[35m',
          'blue': '\x1b[34m', 'b': '\x1b[34m',
          'cyan': '\x1b[36m', 'c': '\x1b[36m',
          'white': '\x1b[0m', 'w': '\x1b[0m',
          'backgray': '\x1b[100m'}


def cprint(c, txt, default='white', textonly: bool = False, **kwds):
    """Print txt in colour c, then return to the default colour (see pylibrary.tools.cprint)."""
    if c not in list(colors.keys()):
        raise ValueError(f'cprint: color {c:s} is not in valid list of colors')
    if not isinstance(txt, str):
        txt = str(txt)
    text = f"{colors[c]:s}{txt:s}{colors[default]:s}"
    if not textonly:
        print(text, **kwds)
        return None
    else:
        return text
