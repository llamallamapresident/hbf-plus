"""Known-answer tests for the coverage analyses (experiments/analysis/coverage.py,
weights.py and scenario_sets.py)."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib not installed")
class RatioTest(unittest.TestCase):
    def setUp(self):
        from analysis import coverage

        self.coverage = coverage

    def test_uncensored_ratio(self):
        text, value = self.coverage.ratio((3.0, "", []), (2.0, "", []))
        self.assertEqual(text, "1.500")
        self.assertEqual(value, 1.5)

    def test_censored_sides_give_bounds_without_values(self):
        ratio = self.coverage.ratio
        # The arm met the SLO at every load: its capacity is at least 3.
        self.assertEqual(ratio((3.0, "high", []), (2.0, "", []))[0], ">1.500")
        # The control met it at every load: the ratio is at most 1.5.
        self.assertEqual(ratio((3.0, "", []), (2.0, "high", []))[0], "<1.500")
        # Both bounds point the same way.
        self.assertEqual(ratio((3.0, "high", []), (2.0, "low", []))[0], ">1.500")
        # Opposite bounds say nothing.
        self.assertEqual(ratio((3.0, "high", []), (2.0, "high", []))[0], "n/a")
        for arm, control in (((3.0, "high", []), (2.0, "", [])), (None, (1.0, "", []))):
            self.assertNotEqual(ratio(arm, control)[1], ratio(arm, control)[1])  # NaN

    def test_ratio_row_skips_bounds_in_the_mean(self):
        arms = {("A", "traceA"): (2.0, "", []), ("A", "traceB"): (3.0, "high", [])}
        controls = {("B", "traceA"): (1.0, "", []), ("B", "traceB"): (1.5, "", [])}
        row, values = self.coverage.ratio_row(["x"], arms, "A", controls, "B")
        self.assertEqual(row, ["x", "2.000", ">2.000", "n/a", "n/a", "2.000"])
        self.assertEqual(values, [2.0])

    def test_report_formats(self):
        self.assertEqual(
            self.coverage.percent_range([0.997, 1.024]), r"$-$0.3 to +2.4\%"
        )
        self.assertEqual(self.coverage.percent_range([1.005, 1.228]), r"0.5 to 22.8\%")
        self.assertEqual(self.coverage.gc_mode("4H+4F-cap32G-gccopy"), "copy")
        self.assertEqual(self.coverage.gc_mode("4H+4F-cap32G"), "drop")


def rule_row(experiment, system, policy, slo, mean):
    return {
        "experiment": experiment,
        "system": system,
        "trace": "traceA",
        "load": "1.0",
        "policy": policy,
        "slo_pct": str(slo),
        "e2e_mean_s": str(mean),
    }


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib not installed")
class RulesTest(unittest.TestCase):
    def test_best_rule_and_spread(self):
        from analysis import common, coverage

        system = "4H+4F-cap32G-gccopy"
        rows = [
            rule_row("E4", system, "fifo-always", 100, 8.0),
            rule_row("E4", system, "lru-always", 100, 8.4),
            # Blocking writes: the faster rule misses the SLO more often.
            rule_row("E4D", system, "fifo-always", 90, 9.0),
            rule_row("E4D", system, "lru-always", 95, 36.0),
        ]
        saved = common.TABLES
        with tempfile.TemporaryDirectory() as tmp:
            common.TABLES = Path(tmp)
            try:
                found = coverage.table_rules_blocking(rows)
            finally:
                common.TABLES = saved
        self.assertEqual(found["settings"], 1)
        self.assertEqual(found["same"], 0)  # fifo-always, then lru-always
        self.assertAlmostEqual(found[("E4", "copy")][0], 0.05)
        self.assertAlmostEqual(found[("E4D", "copy")][0], 3.0)


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib not installed")
class NamesTest(unittest.TestCase):
    def test_tornado_arm_names(self):
        from analysis import scenario_sets

        rows = [
            {"experiment": "TORNADO", "system": "4H+4F-read_latency_us-max"},
            {"experiment": "TORNADO", "system": "8H+4F-power_budget_w-min"},
            {"experiment": "SCEN", "system": "8H+4F-base"},
        ]
        self.assertEqual(
            scenario_sets.tornado_arms(rows),
            {
                "4H+4F-read_latency_us-max": (4, "read_latency_us", "max"),
                "8H+4F-power_budget_w-min": (8, "power_budget_w", "min"),
            },
        )

    def test_zipf_exponent_from_labels(self):
        from analysis import weights

        self.assertEqual(weights.zipf_of("place-eplb-zipf1.2"), "1.2")
        self.assertEqual(weights.zipf_of("w50-zipf2"), "2")
        self.assertEqual(weights.zipf_of("eplb16"), "measured")
        self.assertEqual(weights.zipf_of("place-linear"), "measured")


if __name__ == "__main__":
    unittest.main()
