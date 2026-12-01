"""TokenSim loads its modules only from the checkout it comes from.

``OtherCheckoutFinder`` stands in for the finder that an editable install of
another checkout adds: it looks up every direct submodule of ``TokenSim`` in
that checkout's directory. TokenSim/__init__.py must keep it from answering.
"""

import importlib
import shutil
import sys
import tempfile
import unittest
from importlib.machinery import PathFinder
from pathlib import Path

import TokenSim

ROOT = Path(__file__).resolve().parents[1]
MODULE = "only_in_other_checkout"


class OtherCheckoutFinder:
    def __init__(self, directory: Path):
        self.directory = str(directory)

    def find_spec(self, fullname, path=None, target=None):
        if fullname.rpartition(".")[0] == "TokenSim":
            return PathFinder.find_spec(fullname, [self.directory])
        return None


class ThisCheckoutTest(unittest.TestCase):
    def setUp(self):
        other = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, other)
        (other / f"{MODULE}.py").write_text("ORIGIN = 'other checkout'\n")
        finder = OtherCheckoutFinder(other)
        sys.meta_path.append(finder)
        self.addCleanup(sys.meta_path.remove, finder)
        self.addCleanup(sys.modules.pop, f"TokenSim.{MODULE}", None)
        self.addCleanup(lambda: TokenSim.__dict__.pop(MODULE, None))

    def test_package_comes_from_this_checkout(self):
        here = ROOT / "TokenSim"
        self.assertEqual(Path(TokenSim.__file__).resolve().parent, here)
        self.assertEqual([Path(p).resolve() for p in TokenSim.__path__], [here])

    def test_module_missing_here_raises(self):
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module(f"TokenSim.{MODULE}")
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("TokenSim.llm.only_in_other_checkout")

    def test_modules_here_still_load(self):
        errors = importlib.import_module("TokenSim.errors")
        forward = importlib.import_module("TokenSim.llm.forward")
        for module in (errors, forward):
            self.assertTrue(Path(module.__file__).resolve().is_relative_to(ROOT))

    def test_control_other_checkout_answers_without_the_finder(self):
        # Positive control: with TokenSim's finder removed, the stand-in
        # finder loads the module from the other directory.
        guard = TokenSim._ThisCheckoutFinder
        position = sys.meta_path.index(guard)
        sys.meta_path.remove(guard)
        try:
            module = importlib.import_module(f"TokenSim.{MODULE}")
        finally:
            sys.meta_path.insert(position, guard)
        self.assertEqual(module.ORIGIN, "other checkout")


if __name__ == "__main__":
    unittest.main()
