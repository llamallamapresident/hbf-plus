"""Known-answer tests for the capacity ratios (analysis/common.py) and DRAM tiers (analysis/cost.py)."""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib not installed")
class RatioTest(unittest.TestCase):
    def setUp(self):
        from analysis import common

        self.common = common

    def test_uncensored_ratio(self):
        text, value = self.common.ratio((3.0, "", []), (2.0, "", []))
        self.assertEqual(text, "1.500")
        self.assertEqual(value, 1.5)

    def test_censored_sides_give_bounds_without_values(self):
        ratio = self.common.ratio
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
        row, values = self.common.ratio_row(["x"], arms, "A", controls, "B")
        self.assertEqual(row, ["x", "2.000", ">2.000", "n/a", "n/a", "2.000"])
        self.assertEqual(values, [2.0])

    def test_report_formats(self):
        self.assertEqual(
            self.common.percent_range([0.997, 1.024]), r"$-$0.3 to +2.4\%"
        )
        self.assertEqual(self.common.percent_range([1.005, 1.228]), r"0.5 to 22.8\%")

    def test_whole_percent_signs(self):
        self.assertEqual(self.common.whole_percent(0.13), r"13\%")
        self.assertEqual(self.common.whole_percent(-0.16), r"$-$16\%")
        self.assertEqual(self.common.whole_percent(-0.002), r"0\%")  # no negative zero
        self.assertEqual(self.common.whole_percent(float("nan")), "n/a")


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
        from analysis import cost

        self.cost = cost

    def test_join_words(self):
        join = self.cost.join_words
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
        self.assertEqual(self.cost.dry_traces(rows, "8H+DRAM1T"), ["traceA"])

    def test_tier_numbers(self):
        dram = {
            (8, "CXL8", "dropin"): [1.10, 1.10],
            (8, "DRAM1T", "dropin"): [1.20, 1.20],
            (8, "DRAM1T", "async"): [0.99, 0.99],
            (8, "DRAM2T", "async"): [1.002, 1.002],
            (4, "DRAM1T", "async"): [0.5, 0.5],  # half HBM is left out
        }
        rows = [dram_row("8H+DRAM1T", "coder", 0)]
        values = self.cost.dram_tier_numbers(rows, dram)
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
