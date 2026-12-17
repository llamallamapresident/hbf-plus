"""Known-answer tests for the package-split systems (experiments/systems.py SPLITS).

Every split fills the B200 package's 8 memory sites, and every HBM variant
scales one per-stack value: 24 GiB and 1.0 TB/s per HBM3e stack.
"""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from TokenSim.hardware.context import HardwareContext  # noqa: E402

GIB = 1 << 30


class PackageSplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import systems

        cls.systems = systems
        cls.hardware = HardwareContext.load()

    def test_splits_fill_the_eight_package_sites(self):
        names = sorted(self.systems.SPLITS)
        self.assertEqual(names, ["3H+5F", "5H+3F", "6H+2F", "7H+1F"])
        for system in self.systems.SPLITS.values():
            self.assertEqual(system.hbm_stacks + system.devices, 8)
            self.assertEqual(system.tier, "hbf")

    def test_every_hbm_variant_scales_one_stack_value(self):
        for stacks, device_id in self.systems.HBM_DEVICE.items():
            device = self.hardware.device(device_id)
            capacity = device.memory_capacity_bytes.value
            bandwidth = device.memory_bandwidth_bytes_per_s.value
            self.assertEqual(capacity, stacks * 24 * GIB)
            self.assertAlmostEqual(bandwidth, stacks * 1.0e12)

    def test_split_systems_use_their_own_hbm_variant(self):
        for system in self.systems.SPLITS.values():
            expected = f"b200_sxm_{system.hbm_stacks}hbm"
            self.assertEqual(system.gpu_device, expected)
            self.hardware.device(expected)  # raises if the variant is missing


class SplitMacroTest(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("matplotlib"), "matplotlib not installed"
    )
    def test_layout_and_report_formats(self):
        from analysis import package as splits

        self.assertEqual(splits.split_layout("7H+1F"), (7, 1))
        self.assertEqual(splits.split_layout("2H+6F"), (2, 6))
        self.assertEqual(splits._percent(-0.096), r"$-$10\%")
        self.assertEqual(splits._percent(0.021), r"+2\%")
        self.assertEqual(splits._break_even_tex(16.33), r"\$16")
        self.assertEqual(splits._break_even_tex(3.75), r"\$3.8")
        # A negative price means no HBF price breaks even.
        self.assertEqual(splits._break_even_tex(-0.5), "none")
        self.assertEqual(splits._break_even(-0.5), "none")


if __name__ == "__main__":
    unittest.main()
