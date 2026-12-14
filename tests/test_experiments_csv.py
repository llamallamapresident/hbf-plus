"""The experiment scripts write CSV files with Unix line endings.

The committed tables and summary use ``\\n``, and Python's csv module ends rows
with ``\\r\\n`` unless told otherwise, so a rerun would otherwise mark every
regenerated file as changed in git although no value moved.
"""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib not installed")
class WriteTableTest(unittest.TestCase):
    def test_table_rows_end_with_newline_only(self):
        from analysis import common

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(common, "TABLES", Path(tmp)):
                common.write_table("t_demo", ["trace", "ratio"], [["traceA", 1.5]])
            data = (Path(tmp) / "t_demo.csv").read_bytes()
        self.assertNotIn(b"\r", data)
        self.assertEqual(data, b"trace,ratio\ntraceA,1.5\n")


class SummaryTest(unittest.TestCase):
    def test_summary_rows_end_with_newline_only(self):
        import summarize

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "E2" / "cell").mkdir(parents=True)
            row = {"experiment": "E2", "slo_pct": 97.5}
            with (
                mock.patch.object(summarize, "RESULTS", Path(tmp)),
                mock.patch.object(summarize, "row_for", return_value=row),
                mock.patch("builtins.print"),
            ):
                summarize.main([])
            data = (Path(tmp) / "summary.csv").read_bytes()
        self.assertEqual(data, b"experiment,slo_pct\nE2,97.5\n")


if __name__ == "__main__":
    unittest.main()
