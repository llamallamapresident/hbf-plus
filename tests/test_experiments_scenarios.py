"""Known-answer tests for the device scenarios (experiments/scenarios.py).

Every rate below is worked by hand from experiments/scenarios.csv. A stack
delivers min(array, link, (power_budget_w - idle_power_w) / (energy per bit x
8 bits)) in each direction, with the preset's 2 W idle power.
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "examples/storage/hbf", ROOT / "experiments"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import matrix_scenarios  # noqa: E402
import scenarios  # noqa: E402
from systems import hbf_read_bandwidth_per_gpu, kv_transfer_config  # noqa: E402
from tokensim_hbf.presets import PRESETS  # noqa: E402

GB = 1e9
IDLE_W = 2.0


def power_bound(power_w, pj_per_bit):
    """Bytes per second that a power budget sustains at an energy per bit."""
    return (power_w - IDLE_W) / (pj_per_bit * 8e-12)


def edited_table(row, column, value):
    """The table with one cell changed, loaded from a temporary copy."""
    directory = Path(tempfile.mkdtemp())
    path = directory / "scenarios.csv"
    shutil.copy(scenarios.TABLE, path)
    lines = path.read_text().splitlines()
    header = lines[0].split(",")
    for index, line in enumerate(lines):
        fields = line.split(",")
        if fields[0] == row:
            fields[header.index(column)] = str(value)
            lines[index] = ",".join(fields)
    path.write_text("\n".join(lines) + "\n")
    try:
        return scenarios.load(path)
    finally:
        shutil.rmtree(directory)


class BaseTest(unittest.TestCase):
    def test_base_equals_the_default_preset(self):
        preset = PRESETS[scenarios.PRESET]
        base = scenarios.whole_set("base")
        self.assertEqual(len(base), 11)  # nine rows, two of them set two keys
        for key, value in base.items():
            self.assertAlmostEqual(value, preset[key], delta=1e-9 * preset[key])

    def test_fixed_parameters_stay_at_the_preset(self):
        base = scenarios.whole_set("base")
        for key in ("capacity_bytes", "erase_latency_us", "idle_power_w", "planes"):
            self.assertNotIn(key, base)


class CouplingTest(unittest.TestCase):
    def setUp(self):
        self.table = scenarios.load()

    def test_every_device_set_that_runs_delivers_its_stated_rates(self):
        devices = [
            name
            for name in matrix_scenarios.SCEN_SETS
            if name not in scenarios.STRESS_SETS
        ]
        self.assertEqual(devices, ["base", "min", "optimistic", "pessimistic"])
        for name in devices:
            with self.subTest(set=name):
                v = {p: row.values[name] for p, row in self.table.items()}
                for direction in ("read", "write"):
                    stated = v[f"{direction}_bandwidth"] * GB
                    energy = v[f"{direction}_energy_pj_per_bit"]
                    by_hand = min(
                        stated,
                        v["link_bandwidth"] * GB,
                        power_bound(v["power_budget_w"], energy),
                    )
                    self.assertEqual(by_hand, stated)
                    bounds = scenarios.delivered(scenarios.whole_set(name))
                    self.assertAlmostEqual(
                        bounds[direction]["delivered"], stated, delta=1.0
                    )
                    self.assertEqual(scenarios.capped(bounds), [])

    def test_min_set_has_the_least_power_headroom(self):
        # 8 W / (6.8 pJ/bit x 8) = 147.1 GB/s, above the stated 112.5 GB/s.
        self.assertAlmostEqual(power_bound(10, 6.8) / GB, 147.06, places=2)
        self.assertEqual(
            scenarios.capped(scenarios.delivered(scenarios.column("min"))), []
        )

    def test_pessimistic_is_the_slow_corner(self):
        # 18 W / (20 pJ/bit x 8) = 112.5 GB/s of reads, the stated rate, so
        # the power bound ties the array. Programs: 18 W / 1,200 pJ = 15 GB/s
        # of headroom over the stated 8 GB/s, and the grade-2 link is wider.
        self.assertEqual(power_bound(20, 20), 112.5 * GB)
        bounds = scenarios.delivered(scenarios.whole_set("pessimistic"))
        self.assertAlmostEqual(bounds["read"]["power"], 112.5 * GB, delta=1.0)
        self.assertAlmostEqual(bounds["read"]["delivered"], 112.5 * GB, delta=1.0)
        self.assertAlmostEqual(bounds["write"]["power"], 15 * GB, delta=1.0)
        self.assertAlmostEqual(bounds["write"]["delivered"], 8 * GB, delta=1.0)
        self.assertEqual(bounds["read"]["link"], 1536 * GB)
        # Every set lies within the rows' ranges, Min's read rate included.
        self.assertEqual(self.table["read_bandwidth"].values["min"], 112.5)

    def test_max_is_a_stress_set_that_records_what_it_delivers(self):
        # 102.4 W / (30 pJ/bit x 8) = 426.7 GB/s against 1,600 GB/s stated;
        # programs at 56 GB/s stay under 102.4 W / 1,200 pJ = 85.3 GB/s.
        self.assertEqual(scenarios.STRESS_SETS, ("max",))
        self.assertIn("max", matrix_scenarios.SCEN_SETS)
        self.assertIn("stress set", self.table["read_bandwidth"].source)
        overrides = scenarios.whole_set("max")
        self.assertEqual(overrides["seq_read_bandwidth_bytes_per_s"], 1600 * GB)
        bounds = scenarios.delivered(overrides)
        self.assertEqual(bounds["read"]["binding"], "power")
        self.assertAlmostEqual(
            bounds["read"]["delivered"], power_bound(104.4, 30), delta=1.0
        )
        self.assertEqual(bounds["write"]["binding"], "array")
        self.assertAlmostEqual(bounds["write"]["delivered"], 56 * GB, delta=1.0)
        # Without the stress label, the same column would raise.
        with mock.patch.object(scenarios, "STRESS_SETS", ()):
            with self.assertRaisesRegex(scenarios.ScenarioError, "power bound"):
                scenarios.whole_set("max")

    def test_running_and_held_sets_cover_the_table(self):
        running = set(matrix_scenarios.SCEN_SETS)
        held = set(matrix_scenarios.HELD_SETS)
        self.assertFalse(running & held)
        self.assertEqual(running | held, set(scenarios.set_names(self.table)))

    def test_optimistic_read_rate_without_more_power_raises(self):
        # At the base 20 W: 18 W / (6.8 pJ/bit x 8) = 330.9 GB/s < 1,600 GB/s.
        table = edited_table("power_budget_w", "optimistic", 20)
        with self.assertRaisesRegex(scenarios.ScenarioError, "read 1600 GB/s .*power"):
            scenarios.whole_set("optimistic", table)

    def test_optimistic_read_rate_over_a_grade_2_link_raises(self):
        table = edited_table("link_bandwidth", "optimistic", 1536)
        with self.assertRaisesRegex(
            scenarios.ScenarioError, "delivers 1536 GB/s .*link"
        ):
            scenarios.whole_set("optimistic", table)

    def test_optimistic_store_config_delivers_its_rate_per_gpu(self):
        system = matrix_scenarios.scenario_systems(
            "optimistic", scenarios.whole_set("optimistic")
        )[0]
        self.assertEqual(system.name, "4H+4F-optimistic")
        self.assertAlmostEqual(hbf_read_bandwidth_per_gpu(system), 4 * 1600 * GB)
        config = kv_transfer_config(system, {})["kv_connector_extra_config"]
        options = config["offload"]["config"]
        self.assertEqual(options["power_budget_w"], 104.4)
        self.assertEqual(options["link_bandwidth_bytes_per_s"], 3072 * GB)
        # 56 GB/s x 50 us / 4 KiB = 683.6, so 684 planes sustain the programs.
        self.assertEqual(options["planes"], 684)


class OrderingTest(unittest.TestCase):
    def test_optimistic_base_pessimistic_in_the_direction_that_favours_hbf(self):
        for name, row in scenarios.load().items():
            better = scenarios.PARAMETERS[name].better
            v = row.values
            with self.subTest(parameter=name):
                self.assertGreaterEqual(better * (v["optimistic"] - v["base"]), 0)
                self.assertGreaterEqual(better * (v["base"] - v["pessimistic"]), 0)


class TornadoTest(unittest.TestCase):
    def setUp(self):
        self.settings = scenarios.tornado()
        self.base = scenarios.whole_set("base")

    def test_sixteen_settings_each_change_one_parameter(self):
        self.assertEqual(len(self.settings), 16)
        names = {s.name for s in self.settings}
        self.assertEqual(len(names), 16)
        # Equal to base, so skipped: the grade-2 link and 150 pJ/bit programs.
        self.assertNotIn("link_bandwidth-min", names)
        self.assertNotIn("write_energy_pj_per_bit-max", names)
        for setting in self.settings:
            with self.subTest(setting=setting.name):
                parameter = scenarios.PARAMETERS[setting.parameter]
                changed = {k for k, v in setting.overrides.items() if v != self.base[k]}
                self.assertEqual(changed, set(parameter.keys))
                for key in parameter.keys:
                    self.assertAlmostEqual(
                        setting.overrides[key], setting.value * parameter.scale
                    )

    def test_delivered_rates_of_every_setting(self):
        capped = {
            "read_bandwidth-max": {"read": power_bound(20, 8)},  # 281.25 GB/s
            "write_bandwidth-max": {"write": power_bound(20, 150)},  # 15 GB/s
            "read_energy_pj_per_bit-max": {"read": power_bound(20, 30)},  # 75 GB/s
            "power_budget_w-min": {
                "read": power_bound(10, 8),  # 125 GB/s
                "write": power_bound(10, 150),  # 6.67 GB/s
            },
        }
        for setting in self.settings:
            with self.subTest(setting=setting.name):
                for direction in ("read", "write"):
                    bound = setting.bounds[direction]
                    rate = capped.get(setting.name, {}).get(direction)
                    if rate is None:
                        self.assertEqual(bound["binding"], "array")
                        self.assertEqual(bound["delivered"], bound["array"])
                    else:
                        self.assertEqual(bound["binding"], "power")
                        self.assertAlmostEqual(bound["delivered"], rate, delta=1.0)


class LoaderTest(unittest.TestCase):
    def test_wrong_unit_raises(self):
        path = Path(tempfile.mkdtemp()) / "scenarios.csv"
        text = scenarios.TABLE.read_text().replace(",GB/s,262,", ",TB/s,262,")
        path.write_text(text)
        with self.assertRaisesRegex(scenarios.ScenarioError, "unit 'TB/s'"):
            scenarios.load(path)
        shutil.rmtree(path.parent)

    def test_non_positive_value_raises(self):
        with self.assertRaisesRegex(scenarios.ScenarioError, "must be positive"):
            edited_table("pe_cycles", "pessimistic", 0)

    def test_value_outside_min_and_max_raises(self):
        # 16,000 GB/s, a slip for 1,600, lies above the row's max.
        with self.assertRaisesRegex(scenarios.ScenarioError, "outside min"):
            edited_table("read_bandwidth", "optimistic", 16000)

    def test_unknown_set_raises(self):
        with self.assertRaisesRegex(scenarios.ScenarioError, "unknown set"):
            scenarios.column("typical")


class MatrixTest(unittest.TestCase):
    def check_cells(self, cells, systems):
        self.assertEqual(len({c["id"] for c in cells}), len(cells))
        self.assertEqual(len({c["system"].name for c in cells}), systems)
        # Per system: traceA 6 loads, coder 9 (12 with full HBM), 2 policies.
        for c in cells:
            full = c["system"].hbm_stacks == 8
            self.assertIn(c["policy_name"], ("dropin", "writeback-reuse"))
            self.assertIn(c["trace"], ("traceA", "coder"))
            if c["trace"] == "coder" and c["load"] > 0.8:
                self.assertTrue(full)

    def test_scen_runs_each_set_and_the_ssd_baseline_once(self):
        cells = matrix_scenarios.SCEN()
        sets = len(matrix_scenarios.SCEN_SETS)
        self.assertEqual(sets, 5)  # every column, Max and Pessimistic included
        self.assertEqual(matrix_scenarios.HELD_SETS, ())
        # 8H+SSD4 36 cells, then per set 4H+4F 30 and 8H+4F 36.
        self.assertEqual(len(cells), 36 + sets * 66)
        self.check_cells(cells, 1 + 2 * sets)
        ssd = [c for c in cells if c["system"].tier == "ssd"]
        self.assertEqual({c["system"].name for c in ssd}, {"8H+SSD4"})

    def test_tornado_has_sixteen_settings_on_both_packages(self):
        cells = matrix_scenarios.TORNADO()
        self.assertEqual(len(cells), 16 * 66)
        self.check_cells(cells, 32)
        self.assertFalse([c for c in cells if c["system"].tier != "hbf"])


if __name__ == "__main__":
    unittest.main()
