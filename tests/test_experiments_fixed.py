"""The FIXED experiment's cells and ``summarize.py --only``.

FIXED (experiments/matrix_fixed.py) runs each cell under one step-cost profile
named by its label, and ``summarize.py --only`` adds an experiment's rows to
``summary.csv`` without touching any other row.
"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "experiments", ROOT / "examples/storage/hbf"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import matrix_fixed  # noqa: E402
import summarize  # noqa: E402


class FixedMatrixTest(unittest.TestCase):
    def test_every_cell_names_its_profile_once(self):
        cells = matrix_fixed.FIXED()
        self.assertEqual(len({c["id"] for c in cells}), len(cells))
        for cell in cells:
            self.assertIn(cell["label"], matrix_fixed.PROFILES)
            self.assertEqual(cell["extra_args"], ["--step_cost_profile", cell["label"]])
            self.assertTrue(cell["id"].endswith(cell["label"]))

    def test_refined_loads_join_the_grid(self):
        key = ("sota", "8H+SSD4", "dropin", "traceA")
        with patch.dict(matrix_fixed.REFINE, {key: (2.75,)}):
            loads = sorted(
                c["load"]
                for c in matrix_fixed.FIXED()
                if c["system"].name == "8H+SSD4"
                and c["label"] == "sota"
                and c["policy_name"] == "dropin"
                and c["trace"] == "traceA"
            )
        self.assertEqual(loads, sorted({*matrix_fixed.LOADS["sota"], 2.75}))

    def test_dense_traces_take_every_midpoint(self):
        loads = matrix_fixed.series_loads("practice", "8H+4F", "async", "traceB")
        self.assertEqual(loads, [1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75])
        self.assertNotIn("traceA", matrix_fixed.DENSE_TRACES)


class SummarizeOnlyTest(unittest.TestCase):
    HEADER = ["experiment", "cell", "slo_pct"]

    def write(self, path, rows):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.HEADER)
            writer.writeheader()
            writer.writerows(rows)

    def test_only_replaces_the_named_experiment(self):
        old = [
            {"experiment": "E2", "cell": "a", "slo_pct": "99.5"},
            {"experiment": "FIXED", "cell": "stale", "slo_pct": "1.0"},
            {"experiment": "E3C", "cell": "b", "slo_pct": "12.25"},
        ]
        with tempfile.TemporaryDirectory() as folder:
            results = Path(folder)
            (results / "FIXED" / "fresh").mkdir(parents=True)
            out = results / "summary.csv"
            self.write(out, old)
            fresh = {"experiment": "FIXED", "cell": "fresh", "slo_pct": "97"}
            with (
                patch.object(summarize, "RESULTS", results),
                patch.object(summarize, "row_for", return_value=fresh),
            ):
                summarize.main(["--only", "FIXED"])
            with out.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows, [old[0], old[2], fresh])
            self.assertFalse((results / "summary.csv.partial").exists())

    def test_only_refuses_an_experiment_without_cell_folders(self):
        with tempfile.TemporaryDirectory() as folder:
            results = Path(folder)
            self.write(results / "summary.csv", [])
            with patch.object(summarize, "RESULTS", results):
                with self.assertRaises(SystemExit):
                    summarize.main(["--only", "FIXDE"])


if __name__ == "__main__":
    unittest.main()
