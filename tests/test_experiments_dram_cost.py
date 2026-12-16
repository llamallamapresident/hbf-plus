"""Known answers for the DRAM cost model and the step-cost analysis.

``experiments/analysis/prices.py`` prices a host-DRAM tier per node and finds the
DRAM price at which it costs the same per token as 8H+SSD4.
``experiments/analysis/step_cost.py`` reads each step-cost profile's FIXED
cells apart from the other profile's, and ``common.slo_capacity`` interpolates
the load at which 95% of requests meet the SLO.
"""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None
HOURS = 5 * 8_760
TIB_GB = 2**40 / 1e9


def load_cost():
    # analysis/__init__ imports matplotlib, so load prices.py on its own.
    spec = importlib.util.spec_from_file_location(
        "dram_cost_model", ROOT / "experiments" / "analysis" / "prices.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DramCostTest(unittest.TestCase):
    def setUp(self):
        self.cost = load_cost()

    def test_dram_the_server_holds_costs_only_the_gpus(self):
        node = self.cost.dram_node_usd_per_hour(TIB_GB, 0.0)
        self.assertAlmostEqual(node, 8 * 1.73, places=12)

    def test_bought_dram_is_amortized_over_five_years(self):
        held = self.cost.dram_node_usd_per_hour(TIB_GB, 0.0)
        bought = self.cost.dram_node_usd_per_hour(TIB_GB, 40.89)
        self.assertAlmostEqual(bought - held, TIB_GB * 40.89 / HOURS, places=12)
        self.assertAlmostEqual(bought - held, 1.0265, places=3)

    def test_break_even_price_equalizes_cost_per_token(self):
        ratio, life = 1.129, 1.6
        price = self.cost.break_even_dram_price(ratio, TIB_GB, life)
        base = self.cost.node_usd_per_hour(8, 0, 4, 0.0, flash_life_years=life)
        node = self.cost.dram_node_usd_per_hour(TIB_GB, price)
        self.assertAlmostEqual(node / ratio, base, places=9)
        # The same gain over twice the DRAM breaks even at half the price.
        twice = self.cost.break_even_dram_price(ratio, 2 * TIB_GB, life)
        self.assertAlmostEqual(twice, price / 2, places=9)

    def test_no_price_breaks_even_when_dram_loses_capacity(self):
        # Saving four SSDs cannot pay for a 10% capacity loss.
        self.assertLess(self.cost.break_even_dram_price(0.9, TIB_GB, 1.6), 0)


@unittest.skipUnless(HAS_MATPLOTLIB, "the analysis package needs matplotlib")
class StepCostAnalysisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from analysis import common, step_cost

        cls.common, cls.step_cost = common, step_cost

    def test_slo_capacity_interpolates_and_censors(self):
        capacity = self.common.slo_capacity
        self.assertAlmostEqual(
            capacity([(1.0, 99.0), (1.5, 96.0), (2.0, 90.0)])[0], 1.5 + 0.5 / 6
        )
        self.assertEqual(capacity([(1.0, 90.0), (2.0, 80.0)]), (1.0, "low"))
        self.assertEqual(capacity([(1.0, 99.0), (2.0, 97.0)]), (2.0, "high"))

    def rows(self):
        rows = []
        for label, slo in (("practice", (99.0, 90.0)), ("sota", (99.0, 99.0))):
            for system in ("8H+SSD4", "4H+SSD4"):
                for trace in ("traceA", "traceB"):
                    for load, pct in zip((1.0, 2.0), slo):
                        if system == "4H+SSD4" and load == 2.0:
                            pct -= 5.0
                        rows.append(
                            dict(
                                experiment="FIXED",
                                label=label,
                                system=system,
                                trace=trace,
                                load=str(load),
                                policy="dropin",
                                model="qwen3-32b",
                                slo_pct=str(pct),
                            )
                        )
        return rows

    def test_each_profile_reads_only_its_own_cells(self):
        practice = self.step_cost.capacities(self.rows(), "practice", "dropin")
        # 8H+SSD4 (90% at 2.0) crosses 95% at 1 + 4/9, 4H+SSD4 (85%) at 1 + 4/14.
        expected = (1.0 + 4 / 14) / (1.0 + 4 / 9)
        self.assertAlmostEqual(practice["4H+SSD4"], expected, places=9)
        sota = self.step_cost.capacities(self.rows(), "sota", "dropin")
        # sota's 8H+SSD4 passes every load, so its ratio is censored.
        self.assertIsNone(sota["4H+SSD4"])

    def test_changes_print_with_a_true_minus_sign(self):
        self.assertEqual(self.step_cost.change(0.87), "$-$13\\%")
        self.assertEqual(self.step_cost.change(1.19), "+19\\%")
        self.assertIsNone(self.step_cost.change(None))


if __name__ == "__main__":
    unittest.main()
