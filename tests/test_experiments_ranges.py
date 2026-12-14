"""Known-answer tests for the range figures (experiments/analysis/ranges.py)."""

import csv
import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None

TRACES = ("traceA", "traceB", "coder", "thinking")


def caps_of(capacities, censored=None):
    """The ``capacity_table`` format from {(system, trace): capacity}."""
    censored = censored or {}
    return {
        key: (value, censored.get(key, ""), []) for key, value in capacities.items()
    }


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib not installed")
class SpanTest(unittest.TestCase):
    def setUp(self):
        from analysis import ranges

        self.ranges = ranges

    def test_trace_ratios_skip_censored_and_missing(self):
        caps = caps_of(
            {
                ("8H+SSD4", "traceA"): 2.0,
                ("8H+4F", "traceA"): 3.0,
                ("8H+SSD4", "traceB"): 4.0,
                ("8H+4F", "traceB"): 5.0,
                ("8H+SSD4", "coder"): 1.0,
            },
            censored={("8H+4F", "traceB"): "high"},
        )
        self.assertEqual(self.ranges.trace_ratios(caps, "8H+4F"), {"traceA": 1.5})

    def test_span_is_floor_ceiling_and_geometric_mean(self):
        found = self.ranges.span({"a": 0.5, "b": 2.0, "c": math.nan})
        self.assertEqual((found.floor, found.floor_at), (0.5, "a"))
        self.assertEqual((found.ceiling, found.ceiling_at), (2.0, "b"))
        self.assertAlmostEqual(found.center, 1.0)
        self.assertEqual(found.values, {"a": 0.5, "b": 2.0})

    def test_span_keeps_a_given_center_and_rejects_empty(self):
        self.assertEqual(self.ranges.span({"a": 1.0, "b": 3.0}, center=3.0).center, 3.0)
        self.assertIsNone(self.ranges.span({"a": math.nan}))
        self.assertIsNone(self.ranges.span({}))

    def test_tier_colors(self):
        tier = self.ranges.tier_color
        self.assertEqual(tier("8H+4F"), self.ranges.HBF_COLOR)
        self.assertEqual(tier("2H+6F"), self.ranges.HBF_COLOR)
        self.assertEqual(tier("8H+SSD16"), self.ranges.SSD_COLOR)
        self.assertEqual(tier("4H+SSD4"), self.ranges.SSD_COLOR)

    def test_capacity_spans_over_the_four_traces(self):
        base = {("8H+SSD4", t): 10.0 for t in TRACES}
        arm = {("8H+4F", t): v for t, v in zip(TRACES, (11.0, 12.0, 10.5, 10.0))}
        spans = self.ranges.capacity_spans(caps_of({**base, **arm}), None)
        found = spans[("dropin", "8H+4F")]
        self.assertEqual(list(spans), [("dropin", "8H+4F")])
        self.assertEqual((found.floor, found.floor_at), (1.0, "thinking"))
        self.assertEqual((found.ceiling, found.ceiling_at), (1.2, "traceB"))
        expected = math.exp(sum(math.log(v) for v in (1.1, 1.2, 1.05, 1.0)) / 4)
        self.assertAlmostEqual(found.center, expected)


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib not installed")
class RangeNumbersTest(unittest.TestCase):
    def test_macros_in_percent_and_points(self):
        from analysis import ranges

        span = ranges.span
        factors = [
            ("Workload (4 traces)", span({"thinking": 1.021, "traceB": 1.229}), True),
            ("Write timing", span({"async": 1.004, "drop-in": 1.129}), True),
            ("SSD write budget", span({"budget": 1.011, "none": 1.129}), True),
            ("Latency model", span({"measured": 1.063, "formula": 1.137}), True),
            ("Parameter sets, traceA", span({"a": 1.157, "b": 1.163}), False),
            ("One parameter, coder", span({"a": 1.113, "b": 1.116}), False),
        ]
        costs = [("4H+4F", "dropin", None, 15, 27)]
        self.assertEqual(
            ranges.range_numbers(factors, costs),
            {
                "RANGETRACES": r"2.1 to 22.9\%",
                "RANGEFACTORS": "7.4 to 12.5",
                "RANGEPARAMS": "0.6",
                "COSTFOURNONE": "15 of 27",
            },
        )


def price_points(system, policy, value_of):
    """Sensitivity points for every price set, from value_of(gpu, ssd, hbm)."""
    from analysis.token_cost import GPU_COSTS, PRICE_FACTORS

    return {
        (policy, system, gpu, ssd, hbm): (value_of(gpu, ssd, hbm), 0.0)
        for gpu in GPU_COSTS
        for ssd in PRICE_FACTORS
        for hbm in PRICE_FACTORS
    }


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib not installed")
class CostRowsTest(unittest.TestCase):
    def test_base_center_range_and_sets_without_a_break_even(self):
        from analysis import cost, ranges

        points = price_points("8H+4F", "dropin", lambda g, s, h: g * s)
        # 4H+4F pays off only where SSDs cost twice as much: 9 of 27 sets.
        points.update(
            price_points("4H+4F", "dropin", lambda g, s, h: 2.0 if s == 2.0 else -1.0)
        )
        rows = {(r[0], r[1]): r for r in ranges.cost_rows(points)}
        self.assertEqual(set(rows), {("8H+4F", "dropin"), ("4H+4F", "dropin")})
        _, _, found, none, sets = rows[("8H+4F", "dropin")]
        self.assertEqual((none, sets), (0, 27))
        self.assertAlmostEqual(found.center, cost.GPU_HOUR_USD)
        self.assertAlmostEqual(found.floor, cost.GPU_HOUR_USD * 0.5)
        self.assertAlmostEqual(found.ceiling, cost.GPU_RENTAL_HOUR_USD * 2.0)
        _, _, found, none, sets = rows[("4H+4F", "dropin")]
        self.assertEqual((none, sets), (18, 27))
        self.assertTrue(math.isnan(found.center))  # the base prices have none
        self.assertEqual((found.floor, found.ceiling), (2.0, 2.0))

    def test_no_break_even_anywhere_has_no_span(self):
        from analysis import ranges

        points = price_points("4H+4F", "async", lambda g, s, h: 0.0)
        self.assertEqual(ranges.cost_rows(points), [("4H+4F", "async", None, 27, 27)])


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib not installed")
class FigureTest(unittest.TestCase):
    def test_figures_and_table_from_synthetic_results(self):
        from analysis import common, ranges

        base = {("8H+SSD4", t): 10.0 for t in TRACES}
        arm = {("8H+4F", t): v for t, v in zip(TRACES, (11.0, 12.0, 10.5, 10.0))}
        spans = ranges.capacity_spans(caps_of({**base, **arm}), caps_of(base))
        factors = [
            (
                "Write timing",
                ranges.span({"async": 1.0, "drop-in": 1.1}, math.nan),
                True,
            ),
            (
                "Parameter sets, traceA",
                ranges.span({"min": 1.15, "max": 1.16}, 1.155),
                False,
            ),
        ]
        points = price_points("8H+4F", "dropin", lambda g, s, h: g)
        points.update(price_points("4H+4F", "async", lambda g, s, h: -1.0))
        costs = ranges.cost_rows(points)
        figs, tables, real_save = common.FIGS, common.TABLES, ranges.save
        marks = {}

        def counting_save(fig, name):
            # Scatter marks only: the reference line at 1.0 is a line too.
            marks[name] = sum(
                len(c.get_offsets()) for ax in fig.axes for c in ax.collections
            )
            real_save(fig, name)

        with tempfile.TemporaryDirectory() as tmp:
            common.FIGS = common.TABLES = Path(tmp)
            ranges.save = counting_save
            try:
                ranges.fig_ranges_capacity(spans)
                ranges.fig_ranges_drivers(factors)
                ranges.fig_ranges_cost(costs)
                ranges.table_ranges(spans, factors, costs)
                for name in ("f_ranges_capacity", "f_ranges_drivers", "f_ranges_cost"):
                    self.assertTrue((Path(tmp) / f"{name}.pdf").stat().st_size > 0)
                with (Path(tmp) / "t_ranges.csv").open() as f:
                    table = list(csv.DictReader(f))
            finally:
                common.FIGS, common.TABLES = figs, tables
                ranges.save = real_save
        # A row name can recur across figures, so the figure is part of the key.
        rows = {(r["Figure"], r["Row"]): r for r in table}
        capacity = rows[("capacity", "8H+4F, drop-in")]
        self.assertEqual(capacity["Floor at"], "thinking")
        self.assertEqual(capacity["Ceiling"], "1.200")
        self.assertEqual(capacity["Points"], "4")
        self.assertEqual(rows[("8H+4F gain", "Write timing")]["Center value"], "n/a")
        sets = rows[("8H+4F gain", "Parameter sets, traceA")]
        self.assertEqual(sets["Center value"], "1.155")
        price = rows[("break-even $/GB", "8H+4F, drop-in")]
        self.assertEqual(price["Floor"], "1.73")
        self.assertEqual(
            rows[("break-even $/GB", "4H+4F, asynchronous")]["Center"],
            "none in 27 of 27",
        )
        # Drop-in rows come first, in the figure's order.
        self.assertEqual(table[0]["Row"], "8H+4F, drop-in")
        # Every table row is drawn: at least one value mark per row, so a
        # figure that lost its data marks fails even though its PDF is not empty.
        per_figure = {}
        for r in table:
            per_figure[r["Figure"]] = per_figure.get(r["Figure"], 0) + 1
        figure_of = {
            "f_ranges_capacity": "capacity",
            "f_ranges_drivers": "8H+4F gain",
            "f_ranges_cost": "break-even $/GB",
        }
        for name, figure in figure_of.items():
            self.assertGreaterEqual(marks[name], per_figure[figure], name)


if __name__ == "__main__":
    unittest.main()
