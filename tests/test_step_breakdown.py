"""Known answers for experiments/step_breakdown.py.

Qwen3-32B on TP8: each GPU holds 64 layers of the QKV (5120 x 1280), output
(1024 x 5120), gate-up (5120 x 6400) and down (3200 x 5120) projections plus
an 18992 x 5120 slice of the LM head, all in bf16, and one KV head of 128
dimensions per layer. The full-HBM package reads at 8 TB/s x 0.8.
"""

import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import step_breakdown  # noqa: E402

FULL_HBM_BYTES_PER_US = 8.0e12 * 0.8 / 1e6
WEIGHT_BYTES = 64 * 2 * (5120 * 1280 + 1024 * 5120 + 5120 * 6400 + 3200 * 5120)
WEIGHT_BYTES += 2 * 18992 * 5120  # 7,995,883,520 bytes
KERNELS = 64 * 11 + 2  # 4 GEMMs, 6 elementwise, attention per layer; LM head, norm


class StepBreakdownTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hw = step_breakdown.HardwareContext.load(ROOT / "data")

    def parts(self, setting, package, batch, context):
        backend = step_breakdown.decode_backend(self.hw, setting, package)
        return step_breakdown.step_parts(backend, batch, context)

    def test_batch_1_on_the_upstream_topology_by_hand(self):
        parts = self.parts("upstream", "full", 1, 1024)
        self.assertEqual(WEIGHT_BYTES, 7_995_883_520)
        self.assertAlmostEqual(
            parts["weights"], WEIGHT_BYTES / FULL_HBM_BYTES_PER_US, places=6
        )
        # 1,025 keys bucket to 1,152: K and V of 1,152 tokens plus the new one.
        kv_bytes = 64 * (2 * 1152 * 128 * 2 + 2 * 128 * 2)
        self.assertAlmostEqual(parts["kv"], kv_bytes / FULL_HBM_BYTES_PER_US, places=9)
        self.assertEqual(parts["launches"], KERNELS * 3.0)
        # Tree: 10 us launch, 6 rounds of 1 us, 2 (M + 4 MiB) at 360 GB/s.
        each = 10.0 + 6.0 + 2 * (10240 + 4194304) / 360e9 * 1e6
        self.assertAlmostEqual(parts["allreduce_each"], each, places=9)
        self.assertAlmostEqual(parts["allreduce"], 128 * each, places=6)
        self.assertEqual(parts["compute"], 0.0)
        self.assertEqual(parts["overhead"], 0.0)
        named = sum(parts[name] for name in step_breakdown.PARTS)
        self.assertAlmostEqual(parts["total"], named, places=6)

    def test_half_hbm_doubles_only_the_hbm_parts(self):
        full = self.parts("fitted", "full", 64, 1024)
        half = self.parts("fitted", "half", 64, 1024)
        for name in step_breakdown.HBM_PARTS:
            self.assertAlmostEqual(half[name], 2 * full[name], places=6)
        for name in ("compute", "launches", "allreduce", "overhead", "fixed"):
            self.assertAlmostEqual(half[name], full[name], places=9)
        hbm = full["total"] - full["fixed"]
        self.assertAlmostEqual(
            half["total"] / full["total"],
            (2 * hbm + full["fixed"]) / (hbm + full["fixed"]),
            places=12,
        )

    def test_fitted_allreduce_is_the_one_shot_formula(self):
        parts = self.parts("fitted", "full", 1, 1024)
        link = self.hw.link("nvlink5_hgx")
        launch = self.hw.topology("hgx_b200_8x_xdr_measured").collective_launch_us
        bandwidth = link.bandwidth_per_direction_bytes_per_s
        bandwidth *= link.collective_efficiency
        one_shot = launch + link.latency_us
        one_shot += 7 * (10240 + link.half_bandwidth_bytes) / bandwidth * 1e6
        self.assertAlmostEqual(parts["allreduce_each"], one_shot, places=9)

    def test_measured_allreduce_interpolates_on_a_log_axis(self):
        parts = self.parts("measured", "full", 1, 1024)
        rows = {
            row["message_bytes"]: row["latency_us"]
            for row in self.hw.operator_package("b200_sxm", "vllm").tables["collective"]
            if row["operation"] == "all_reduce"
            and row["dtype"] == "bf16"
            and row["group_size"] == 8
        }
        low, high = rows[8192], rows[16384]
        expected = low + (high - low) * math.log2(10240 / 8192)
        self.assertAlmostEqual(parts["allreduce_each"], expected, places=9)

    def test_a_missing_kernel_stops_the_script(self):
        backend = step_breakdown.decode_backend(self.hw, "fitted", "full")
        complete = step_breakdown.operators

        def drop_last(*args):
            return complete(*args)[:-1]

        with patch.object(step_breakdown, "operators", drop_last):
            with self.assertRaises(RuntimeError):
                step_breakdown.step_parts(backend, 1, 1024)


if __name__ == "__main__":
    unittest.main()
