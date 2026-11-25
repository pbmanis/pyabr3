"""
Check that every library routine pyabr3 uses exists in the installed libraries.

Used by tests/test_library_symbols.py (running from source) and by
"PyABR3.exe --selfcheck" (a Windows build), which build_windows.sh runs after
building. It needs no hardware: it imports modules and looks up names, but does
not open any device.

From source, the check imports the program (src.pyabr3), collects the project files
it loads (src/, nidaq/ and the patched tdtpy in tdtpy/), and reads them to find every
reference to an imported module, such as np.fft.rfft, tdt.util.connect_pa5 or
nidaqmx.constants.AcquisitionType.FINITE. Each one is then looked up in the
installed library, so a routine removed from a library (as np.nbytes was in numpy 2)
is found before the program runs on the rig.

A build has no source to read, so build_windows.sh first writes the list of modules
and references to a manifest (python -m src.selfcheck --write-manifest FILE), which
is bundled into the program and checked there.

    python -m src.selfcheck                         check from source
    python -m src.selfcheck --write-manifest FILE   write the manifest for a build
    PyABR3.exe --selfcheck                          check a build
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PROJECT_DIRS = ("src", "nidaq", "tdtpy")
ENTRY_MODULE = "src.pyabr3"
MANIFEST_NAME = "selfcheck_manifest.json"

# Modules that exist only on the Windows acquisition computer.
WINDOWS_ONLY = {"nidaqmx", "nidaq", "tdt", "win32com", "pythoncom", "pywintypes", "win32api"}

# References that do not resolve, but are in code that cannot run, with the reason.
# They are listed in the report so they are not forgotten, but do not fail the check.
# Add an entry only for code that truly cannot run; prefer fixing the reference.
KNOWN_UNREACHABLE: dict[str, str] = {}


def _handler_reraises(handler: ast.ExceptHandler) -> bool:
    return any(isinstance(n, ast.Raise) for n in ast.walk(handler))


def _optional_import_nodes(tree: ast.AST) -> set[int]:
    """ids of import statements in a try whose handlers do not re-raise.

    Those are fallbacks (e.g. "try: import cElementTree except ImportError: ..."), so
    a module missing there is expected. pystim3's "try: import tdt" re-raises, so it
    still counts.
    """
    optional: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and not any(_handler_reraises(h) for h in node.handlers):
            for stmt in node.body + [s for h in node.handlers for s in h.body]:
                for sub in ast.walk(stmt):
                    if isinstance(sub, (ast.Import, ast.ImportFrom)):
                        optional.add(id(sub))
    return optional


@dataclass
class Report:
    modules: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    environment: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failures


# ---------------------------------------------------------------------------
# Finding the project modules and the references in them (from source only)
# ---------------------------------------------------------------------------


def _is_project_file(path: str | None) -> bool:
    if not path:
        return False
    p = Path(path).resolve()
    return any(p.is_relative_to(REPO / d) for d in PROJECT_DIRS)


def _project_modules() -> dict[str, Path]:
    """Module name -> file for each project module currently imported."""
    return {
        name: Path(mod.__file__).resolve()
        for name, mod in list(sys.modules.items())
        if _is_project_file(getattr(mod, "__file__", None))
    }


def _package_of(module_name: str, path: Path) -> str:
    return module_name if path.name == "__init__.py" else module_name.rpartition(".")[0]


def _import_aliases(tree: ast.AST, module_name: str, path: Path) -> dict[str, str]:
    """Local name -> "module:attribute" target, for every import in the file (at any
    depth), except optional imports (see _optional_import_nodes).

    The module part is kept apart from the attributes because a package can export
    a name that hides its submodule: in "from pyqtgraph.Point import Point" the
    module is pyqtgraph.Point, but pyqtgraph.Point is the class.
    """
    package = _package_of(module_name, path)
    optional = _optional_import_nodes(tree)
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if id(node) in optional:
            continue
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    aliases[a.asname] = f"{a.name}:"
                else:  # "import scipy.signal" binds "scipy" (and imports scipy.signal)
                    top = a.name.partition(".")[0]
                    aliases[top] = f"{top}:"
                    if a.name != top:  # also check that scipy.signal exists
                        aliases[f"<import {a.name}>"] = f"{a.name}:"  # not a valid name: never matched
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                try:
                    base = importlib.util.resolve_name("." * node.level + base, package)
                except (ImportError, ValueError):
                    continue
            for a in node.names:
                if a.name != "*":
                    aliases[a.asname or a.name] = f"{base}:{a.name}"
    return aliases


def _join(target: str, attrs: list[str]) -> str:
    if not attrs:
        return target
    return target + ("" if target.endswith(":") else ".") + ".".join(attrs)


def _covers(longer: str, shorter: str) -> bool:
    """True if checking longer also checks shorter."""
    return longer != shorter and longer.startswith(shorter) and (
        shorter.endswith(":") or longer[len(shorter)] == "."
    )


def _attribute_chain(node: ast.Attribute) -> list[str] | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return parts[::-1]


def _references_in_file(path: Path, module_name: str) -> tuple[set[str], set[str]]:
    """Return (references, local modules imported) for one source file."""
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), str(path))
    aliases = _import_aliases(tree, module_name, path)
    refs = set(aliases.values())
    for node in ast.walk(tree):
        # only the outermost attribute of a chain, and not "module.attr = value"
        if isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Store):
            chain = _attribute_chain(node)
            if chain and chain[0] in aliases:
                refs.add(_join(aliases[chain[0]], chain[1:]))
    # drop references covered by longer ones: "numpy:fft" by "numpy:fft.rfft"
    refs = {r for r in refs if not any(_covers(o, r) for o in refs)}
    local = {r for r in refs if _root(r) in ("src", "nidaq", "tdt")}
    return refs, local


def collect_from_source() -> tuple[list[str], list[str]]:
    """Import the program and return (module names, references) for the project."""
    importlib.import_module(ENTRY_MODULE)
    scanned: set[Path] = set()
    references: set[str] = set()
    while True:
        new = {n: p for n, p in _project_modules().items() if p not in scanned}
        if not new:
            break
        for name, path in sorted(new.items()):
            if path in scanned:  # the same file imported under two names
                continue
            scanned.add(path)
            refs, local = _references_in_file(path, name)
            references |= refs
            for target in local:  # follow imports inside functions, too
                try:
                    _resolve(target)
                except Exception:
                    pass  # reported by check()
    modules = sorted(_project_modules())
    return modules, sorted(references)


# ---------------------------------------------------------------------------
# Checking (from source or in a build)
# ---------------------------------------------------------------------------


def _root(reference: str) -> str:
    return reference.partition(":")[0].partition(".")[0]


def _resolve(reference: str):
    """Resolve "module:attr.attr": import the module, then look up each attribute,
    importing a submodule when a package does not have the attribute yet."""
    module, _, attrs = reference.partition(":")
    obj = importlib.import_module(module)
    for attr in filter(None, attrs.split(".")):
        if not hasattr(obj, attr) and hasattr(obj, "__path__"):
            submodule = f"{obj.__name__}.{attr}"
            try:
                importlib.import_module(submodule)
            except ModuleNotFoundError as err:
                if err.name != submodule:
                    raise  # the submodule exists, but something it imports does not
        obj = getattr(obj, attr)  # AttributeError if neither attribute nor submodule
    return obj


def _environment() -> dict[str, str]:
    env = {"python": sys.version.split()[0], "frozen": str(getattr(sys, "frozen", False))}
    for name in ("numpy", "scipy", "nidaqmx", "tdt"):
        try:
            mod = importlib.import_module(name)
            env[name] = f"{getattr(mod, '__version__', '?')} from {Path(mod.__file__).parent}"
        except Exception as err:
            env[name] = f"not available ({type(err).__name__}: {err})"
    if "tdt" in sys.modules:
        env["tdt patched for pyabr3"] = str(getattr(sys.modules["tdt"], "PYABR3_PATCHED", False))
    try:  # the NI-DAQmx driver, not the python package (does not open a device)
        import nidaqmx.system

        env["NI-DAQmx driver"] = str(nidaqmx.system.System.local().driver_version)
    except Exception as err:
        env["NI-DAQmx driver"] = f"not available ({type(err).__name__})"
    return env


def check(modules: list[str], references: list[str]) -> Report:
    on_windows = platform.system() == "Windows"
    report = Report(modules=modules, references=references)
    for kind, names in (("import", modules), ("reference", references)):
        for name in names:
            if name in KNOWN_UNREACHABLE:
                report.skipped.append(f"{kind} {name}: unreachable code ({KNOWN_UNREACHABLE[name]})")
                continue
            try:
                if kind == "import":
                    importlib.import_module(name)
                else:
                    _resolve(name)
            except Exception as err:
                message = f"{kind} {name}: {type(err).__name__}: {err}"
                if not on_windows and _root(name) in WINDOWS_ONLY:
                    report.skipped.append(message)
                else:
                    report.failures.append(message)
    report.environment = _environment()
    tdt = sys.modules.get("tdt")
    if on_windows and not getattr(tdt, "PYABR3_PATCHED", False):
        report.failures.append(
            f"tdt is not pyabr3's patched tdtpy (loaded from {getattr(tdt, '__file__', None)})"
        )
    return report


def manifest_path() -> Path:
    base = Path(getattr(sys, "_MEIPASS", REPO))
    return base / MANIFEST_NAME


def write_manifest(path: Path) -> None:
    modules, references = collect_from_source()
    path.write_text(json.dumps({"modules": modules, "references": references}, indent=1))
    print(f"selfcheck: wrote {len(modules)} modules and {len(references)} references to {path}")


def run() -> int:
    """Run the check, print a report, and return a process exit status."""
    if getattr(sys, "frozen", False):
        data = json.loads(manifest_path().read_text())
        modules, references = data["modules"], data["references"]
    else:
        modules, references = collect_from_source()
    report = check(modules, references)
    print("pyabr3 self-check")
    for key, value in report.environment.items():
        print(f"  {key}: {value}")
    print(f"  checked {len(modules)} modules and {len(references)} references")
    for message in report.skipped:
        print(f"  skipped: {message}")
    for message in report.failures:
        print(f"  FAILED: {message}")
    print("self-check passed" if report.ok else f"self-check FAILED ({len(report.failures)})")
    return 0 if report.ok else 1


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--write-manifest"] and len(args) == 2:
        write_manifest(Path(args[1]))
    else:
        sys.exit(run())
