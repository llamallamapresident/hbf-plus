"""TokenSim, a deterministic event simulator for LLM serving workloads.

Flow: request trace -> scheduler -> step latency -> KV store and flash tier -> metrics.
Scripts import the TokenSim of the checkout they sit in: an import finder resolves ``TokenSim.*``
only on this package's path (CONTRIBUTING.md).
"""

from __future__ import annotations

import sys
from importlib.machinery import ModuleSpec, PathFinder

_PACKAGE = __name__


class _ThisCheckoutFinder:
    """Find ``TokenSim`` submodules only on their parent package's path.

    Else an editable install loads a module this checkout lacks from another one.
    """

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
