"""TokenSim, a deterministic event simulator for LLM serving workloads.

This file makes ``TokenSim`` a regular package and keeps its imports inside
the checkout it comes from. An editable install (``pip install -e .``) adds a
finder to ``sys.meta_path`` that looks up every direct submodule of
``TokenSim`` in the installed checkout's directory, whatever the package's
``__path__`` says. A second checkout that runs with the same environment
(``PYTHONPATH=$PWD``) would then load a module it lacks from the installed
checkout. ``_ThisCheckoutFinder`` answers ``TokenSim.*`` imports before that
finder: it searches only the parent package's ``__path__`` and raises
``ModuleNotFoundError`` when the module is not there.
"""

from __future__ import annotations

import sys
from importlib.machinery import ModuleSpec, PathFinder

_PACKAGE = __name__


class _ThisCheckoutFinder:
    """Find ``TokenSim`` submodules only on their parent package's path."""

    @staticmethod
    def find_spec(fullname: str, path=None, target=None) -> ModuleSpec | None:
        if path is None or not fullname.startswith(_PACKAGE + "."):
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None:
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return spec


def _install_finder() -> None:
    """Put the finder just before PathFinder, once per interpreter."""
    finders = sys.meta_path
    name = _ThisCheckoutFinder.__qualname__
    if any(getattr(f, "__qualname__", None) == name for f in finders):
        return
    position = finders.index(PathFinder) if PathFinder in finders else len(finders)
    finders.insert(position, _ThisCheckoutFinder)


_install_finder()
