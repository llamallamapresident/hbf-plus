"""Known answers for the sample rerun (experiments/rerun_sample.py).

They cover the code version that summarize.py copies into each row, the
spread of the pick over experiments, the field comparison and the inputs that
make a cell skip. No case runs the simulator.
"""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import rerun_sample  # noqa: E402
import summarize  # noqa: E402

COMMIT = "15d51623f132a72ea7118e3940ddbe361652da28"


def write_cell(directory: Path, duration=10.0, version=None) -> Path:
    """A finished cell with two requests, enough for summarize.row_for."""
    directory.mkdir(parents=True)
    cell = {
        "experiment": "E2",
        "id": "qwen3-32b_traceA_w0_x1_4Hp4F_dropin",
        "model": "qwen3-32b",
        "trace": "traceA",
        "window": 0,
        "load": 1.0,
        "system": "4H+4F",
        "policy_name": "dropin",
        "label": None,
    }
    if version is not None:
        cell["code_version"] = version
    result = {
        "hbfplus_request_latencies": {
            "e2e_s": [1.0, 3.0],
            "ttft_s": [0.5, 2.5],
            "tbt_s": [0.1, 0.1],
        },
        "duration": duration,
        "output_qps": 0.2,
        "output_token_ps": 20.0,
        "prefix_cache_hit_rate": 0.5,
        "mooncake_disk_hit_tokens": 0,
        "kv_cache_capacity_tokens_per_dp_rank": 1000,
        "connector_save_wait_time": 0.0,
        "connector_load_wait_time": 0.0,
        "preemption_count": 0,
    }
    (directory / "cell.json").write_text(json.dumps(cell))
    (directory / "result.json").write_text(json.dumps(result))
    (directory / "status.json").write_text(json.dumps({"wall_s": 12.3}))
    return directory


def as_csv_row(row: dict) -> dict:
    """The row as csv.DictReader returns it from summary.csv."""
    return {key: rerun_sample.as_text(value) for key, value in row.items()}


def scratch(test: unittest.TestCase) -> Path:
    """A temporary directory that the test removes when it ends."""
    path = Path(tempfile.mkdtemp())
    test.addCleanup(shutil.rmtree, path)
    return path


class CodeVersionRowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = scratch(self)

    def test_row_copies_the_recorded_version(self):
        version = {"commit": COMMIT, "dirty": False}
        row = summarize.row_for(write_cell(self.tmp / "cell", version=version))
        self.assertEqual((row["code_commit"], row["code_dirty"]), (COMMIT, False))
        # The two requests: one meets TTFT <= 2 s, so 50% meet the SLO.
        self.assertEqual((row["requests"], row["slo_pct"]), (2, 50.0))

    def test_cell_without_a_version_gives_empty_columns(self):
        row = as_csv_row(summarize.row_for(write_cell(self.tmp / "cell")))
        self.assertEqual((row["code_commit"], row["code_dirty"]), ("", ""))


class PickTest(unittest.TestCase):
    KEYS = [("A", f"a{i}") for i in range(5)] + [("B", "b0")]
    KEYS += [("C", f"c{i}") for i in range(3)]

    def test_small_pick_covers_every_experiment(self):
        picked = rerun_sample.pick_cells(self.KEYS, 3, seed=2430)
        self.assertEqual(sorted(e for e, _ in picked), ["A", "B", "C"])

    def test_pick_repeats_for_a_seed_and_never_repeats_a_cell(self):
        first = rerun_sample.pick_cells(self.KEYS, 7, seed=2430)
        self.assertEqual(first, rerun_sample.pick_cells(self.KEYS[::-1], 7, 2430))
        self.assertEqual(len(set(first)), 7)
        everything = rerun_sample.pick_cells(self.KEYS, 50, seed=1)
        self.assertEqual(sorted(everything), sorted(self.KEYS))

    def test_experiment_filter(self):
        picked = rerun_sample.pick_cells(self.KEYS, 4, seed=2430, experiments=["C"])
        self.assertEqual(sorted(picked), [("C", "c0"), ("C", "c1"), ("C", "c2")])


class CompareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = scratch(self)
        self.cell = {"experiment": "E2", "id": "cell"}
        self.out = self.tmp / "out"
        write_cell(self.out / "E2" / "cell", version={"commit": "x", "dirty": True})
        self.reference = as_csv_row(
            summarize.row_for(write_cell(self.tmp / "reference"))
        )
        self.reference["sim_wall_s"] = "999.9"

    def test_wall_time_and_code_version_are_not_compared(self):
        state, detail = rerun_sample.outcome(self.cell, self.out, "ok", self.reference)
        self.assertEqual((state, detail), ("equal", ""))

    def test_tiny_change_is_different(self):
        # Positive control: a duration 1e-9 larger moves every rate derived
        # from it, and the comparison must report it.
        self.reference["duration_s"] = str(10.0 * (1 + 1e-9))
        state, detail = rerun_sample.outcome(self.cell, self.out, "ok", self.reference)
        self.assertEqual(state, "different")
        self.assertIn("duration_s: reference 10.00000001 rerun 10.0", detail)
        self.assertIn("(relative 1.00e-09)", detail)

    def test_missing_field_counts_as_empty(self):
        rerun = {"a": None, "b": 1.5}
        self.assertEqual(rerun_sample.compare_rows({"b": "1.5"}, rerun), {})
        self.assertEqual(
            rerun_sample.compare_rows({"b": "1.5", "c": "2"}, rerun),
            {"c": ("2", "")},
        )

    def test_failed_run_points_at_its_log(self):
        state, detail = rerun_sample.outcome(
            self.cell, self.out, "exit 1", self.reference
        )
        self.assertEqual(state, "failed")
        self.assertTrue(detail.startswith("exit 1; log "))

    def test_relative_difference(self):
        diff = rerun_sample.relative_difference
        self.assertEqual(diff("2", "2.0"), 0.0)
        self.assertEqual(diff("nan", "nan"), 0.0)
        self.assertAlmostEqual(diff("1", "0.5"), 0.5)
        self.assertEqual(diff("inf", "1e9"), float("inf"))
        self.assertEqual(diff("async", "dropin"), float("inf"))


class MissingInputTest(unittest.TestCase):
    def setUp(self):
        self.trace = scratch(self) / "trace.jsonl"
        self.trace.write_text("{}\n")

    def test_missing_trace_is_named(self):
        cell = {"external": "absent/absent_blksz_16.jsonl", "extra_args": []}
        self.assertEqual(
            rerun_sample.missing_input(cell),
            "trace dataset/external/absent/absent_blksz_16.jsonl is missing",
        )

    def test_eplb_without_torch(self):
        eplb = {"extra_args": ["--expert_placement_strategy", "eplb"]}
        linear = {"extra_args": ["--expert_placement_strategy", "linear"]}
        with (
            mock.patch.object(rerun_sample.run, "trace_path", return_value=self.trace),
            mock.patch.object(rerun_sample.importlib.util, "find_spec") as find,
        ):
            find.return_value = None
            self.assertIn("needs torch", rerun_sample.missing_input(eplb))
            self.assertIsNone(rerun_sample.missing_input(linear))
            find.return_value = object()
            self.assertIsNone(rerun_sample.missing_input(eplb))


if __name__ == "__main__":
    unittest.main()
