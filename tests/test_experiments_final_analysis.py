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


def dram_row(system, trace, hits):
    return {
        "experiment": "DRAM",
        "system": system,
        "trace": trace,
        "dram_hit_tokens": str(hits),
    }


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib not installed")
class DramTierTest(unittest.TestCase):
    def setUp(self):
        from analysis import coverage

        self.coverage = coverage

    def test_join_words(self):
        join = self.coverage.join_words
        self.assertEqual(join(["traceA"]), "traceA")
        self.assertEqual(join(["traceA", "coder"]), "traceA and coder")
        self.assertEqual(
            join(["traceA", "traceB", "coder"]), "traceA, traceB and coder"
        )

    def test_dry_traces_have_no_hit_in_any_cell(self):
        rows = [
            dram_row("8H+DRAM1T", "traceA", 0),
            dram_row("8H+DRAM1T", "traceA", 0),
            dram_row("8H+DRAM1T", "thinking", 0),
            dram_row("8H+DRAM1T", "thinking", 12),  # one hit makes the trace wet
            dram_row("4H+DRAM1T", "coder", 0),  # another system
        ]
        self.assertEqual(self.coverage.dry_traces(rows, "8H+DRAM1T"), ["traceA"])

    def test_tier_numbers(self):
        dram = {
            (8, "CXL8", "dropin"): [1.10, 1.10],
            (8, "DRAM1T", "dropin"): [1.20, 1.20],
            (8, "DRAM1T", "async"): [0.99, 0.99],
            (8, "DRAM2T", "async"): [1.002, 1.002],
            (4, "DRAM1T", "async"): [0.5, 0.5],  # half HBM is left out
        }
        rows = [dram_row("8H+DRAM1T", "coder", 0)]
        values = self.coverage.dram_tier_numbers(rows, dram)
        self.assertEqual(values["DRAMTIERGAIN"], r"10.0 to 20.0\%")
        self.assertEqual(values["DRAMTIERASYNC"], r"1.0\%")
        self.assertEqual(values["DRAMDRY"], "coder")


def skew_arm(strategy, copies, zipf, load, imbalance, tbt_s):
    row = {
        "load": str(load),
        "moe_rank_imbalance": str(imbalance),
        "tbt_mean_s": str(tbt_s),
    }
    return (strategy, copies, zipf, row)


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib not installed")
class SkewNumbersTest(unittest.TestCase):
    def test_copies_skew_and_half_in_hbf(self):
        from analysis import weights

        arms = [
            skew_arm("eplb", "8", "measured", 0.5, 1.001, 0.0363),
            skew_arm("eplb", "64", "measured", 0.5, 1.001, 0.0426),
            skew_arm("eplb", "16", "measured", 0.5, 1.001, 0.0372),
            skew_arm("eplb", "16", "measured", 0.875, 1.001, 0.0711),  # other load
            skew_arm("eplb", "8", "2", 0.5, 1.000, 0.0305),  # other routing
            skew_arm("eplb", "8", "1.5", 0.5, 1.0013, 0.0328),  # rounds up
            skew_arm("linear", "", "measured", 0.5, 1.341, 0.0368),
            skew_arm("linear", "", "1", 0.5, 1.667, 0.0355),
            skew_arm("round_robin", "", "2", 0.5, 1.941, 0.0324),
        ]
        tbt = lambda ms: {"tbt_mean_s": str(ms / 1000)}  # noqa: E731
        skew = {
            ("1", "0.5", "w0"): tbt(60.0),
            ("1", "0.5", "w50"): tbt(90.0),
            ("2", "0.5", "w0"): tbt(50.0),
            ("2", "0.5", "w50"): tbt(55.0),
            ("2", "0.875", "w50"): tbt(99.0),  # no w0 twin at this load
        }
        values = weights.skew_numbers(arms, skew)
        self.assertEqual(values["EPLBEIGHT"], "36.3")
        self.assertEqual(values["EPLBMORE"], "37.2 and 42.6")
        # A maximum stated after "at most" rounds up: 1.0013 gives 1.002.
        self.assertEqual(values["SKEWEPLB"], "1.002")
        self.assertEqual(values["SKEWLINEAR"], "1.34 to 1.67")
        self.assertEqual(values["SKEWROUND"], "1.94 to 1.94")
        self.assertEqual(values["HALFHBFLOW"], "1.50")
        self.assertEqual(values["HALFHBFHIGH"], "1.10")


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib not installed")
class RoundUpTest(unittest.TestCase):
    def test_rounds_up_and_keeps_exact_values(self):
        from analysis.common import at_most, round_up

        self.assertEqual(round_up(1.424, 1), 1.5)
        self.assertEqual(round_up(2.0429, 1), 2.1)
        self.assertEqual(round_up(1.0013, 3), 1.002)
        self.assertEqual(round_up(2.0, 1), 2.0)
        self.assertEqual(round_up(1.001, 3), 1.001)
        self.assertEqual(round_up(0.1 + 0.2, 1), 0.3)
        self.assertEqual(at_most(2.0, 1), "2.0")
        self.assertEqual(at_most(1.0013, 3), "1.002")
