"""Known answers for the kernel optimization ladder (experiments/kernel_ladder.py).

Batch 1 with 1,024 cached tokens: Qwen3-32B TP8 runs 64 layers of 11 kernels
in the analytical model (4 GEMMs, attention, 6 elementwise) plus the LM head
and its norm, 706 kernels, and 128 all-reduces of 10,240 bytes.
"""

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import kernel_ladder  # noqa: E402
import ladder_tables  # noqa: E402
import step_breakdown  # noqa: E402
from TokenSim.comm.collective_types import CollectiveQuery  # noqa: E402
from tests.test_measured_b200 import (  # noqa: E402
    ALLREDUCE_TOLERANCE,
    SMALLEST,
    STEP_SIZES,
    allreduce_rows,
)

KERNELS = 64 * 11 + 2
FUSED = 64 * 10 + 2  # TensorRT-LLM: 10 kernels per layer, final norm, LM head


class KernelLadderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hw = step_breakdown.HardwareContext.load(ROOT / "data")
        cls.ladder = kernel_ladder.Ladder(cls.hw, 1, 1024)
        cls.full = cls.ladder.rungs["full"]
        cls.half = cls.ladder.rungs["half"]
        cls.floor = cls.ladder.floor.latency_us

    def test_rungs_0_and_1_are_the_backend_steps(self):
        for rung, setting in ((0, "upstream"), (1, "fitted")):
            backend = step_breakdown.decode_backend(self.hw, setting, "full")
            parts = step_breakdown.step_parts(backend, 1, 1024)
            self.assertAlmostEqual(self.full[rung].total_us, parts["total"], places=6)
            self.assertEqual(self.full[rung].kernels, KERNELS + 128)
        self.assertAlmostEqual(self.full[0].total_us, 8413.536, places=3)

    def test_rung_1_all_reduce_reproduces_the_measured_table(self):
        # The collective model rung 1 prices with, against every measured
        # size, with the tolerances of tests/test_measured_b200.py.
        model, topology = step_breakdown.collectives(self.hw, "fitted", "b200_sxm_8hbm")
        layout = topology.group_layout(list(range(8)))
        rows = allreduce_rows(self.hw.operator_package("b200_sxm", "vllm"))
        before_step = max(t for size, t in rows if size < min(STEP_SIZES))
        for size, measured in rows:
            if size < SMALLEST:
                continue
            query = CollectiveQuery("all_reduce", size, layout, "bf16")
            estimate = model.estimate(query).latency_us
            with self.subTest(message_bytes=size):
                if size in STEP_SIZES:
                    self.assertTrue(before_step <= estimate <= measured)
                else:
                    self.assertLessEqual(
                        abs(estimate / measured - 1), ALLREDUCE_TOLERANCE
                    )
        query = CollectiveQuery("all_reduce", 10240, layout, "bf16")
        self.assertAlmostEqual(
            self.full[1].parts["all-reduces"],
            128 * model.estimate(query).latency_us,
            places=6,
        )

    def test_rung_2_floor_is_the_shortest_measured_kernel(self):
        floor = self.ladder.floor
        self.assertEqual(floor.engine, "trtllm")
        self.assertEqual(
            {k: floor.row[k] for k in ("dtype", "m", "n", "k")},
            {"dtype": "bf16", "m": 8, "n": 32, "k": 32},
        )
        for engine, (latency, *_) in floor.engine_minima.items():
            self.assertGreaterEqual(latency, floor.latency_us, engine)
        # Decode is HBM-bound, so only the per-kernel charge changes.
        for rungs in (self.full, self.half):
            expected = rungs[1].total_us - KERNELS * (3.0 - self.floor)
            self.assertAlmostEqual(rungs[2].total_us, expected, places=6)
            self.assertAlmostEqual(rungs[2].hbm_us, rungs[1].hbm_us, places=9)

    def test_rung_3_charges_the_fused_kernel_count(self):
        self.assertEqual(len(kernel_ladder.LAYER_KERNELS), 10)
        self.assertEqual(self.full[3].kernels, FUSED + 128)
        for rungs in (self.full, self.half):
            expected = rungs[2].total_us - (KERNELS - FUSED) * self.floor
            self.assertAlmostEqual(rungs[3].total_us, expected, places=6)

    def test_rung_4_splits_a_measured_kernel_by_hand(self):
        backend = step_breakdown.decode_backend(self.hw, "fitted", "full")
        o_proj = next(op for op in self.ladder.operators(backend) if op.name == "o")
        moved = 2 * 1024 * 5120 + 2 * (1024 + 5120)  # weights + activations
        self.assertEqual(o_proj.bytes, moved)
        measured, engine = ladder_tables.fastest(
            self.ladder.lookups, "gemm", o_proj.key
        )
        self.assertEqual(engine, "vllm")
        hbm, rest = self.ladder.split(o_proj, measured, 8.0e12)
        self.assertAlmostEqual(hbm, moved / (8.0e12 * 0.8) * 1e6, places=9)
        self.assertAlmostEqual(rest, measured - moved / (7.7e12 * 0.8) * 1e6, places=9)
        half_hbm, half_rest = self.ladder.split(o_proj, measured, 4.0e12)
        self.assertAlmostEqual(half_hbm, 2 * hbm, places=9)
        self.assertEqual(half_rest, rest)

    def test_rung_4_all_reduce_is_the_fastest_table(self):
        each, engine = ladder_tables.fastest(
            self.ladder.lookups,
            "collective",
            {
                "dtype": "bf16",
                "operation": "all_reduce",
                "group_size": 8,
                "nodes": 1,
                "message_bytes": 10240,
            },
        )
        self.assertEqual(engine, "sglang")
        self.assertEqual(self.ladder.winners["all-reduce"], "sglang")
        self.assertAlmostEqual(self.full[4].parts["all-reduces"], 128 * each, places=6)

    def test_rung_5_fit_recovers_a_known_line(self):
        peak = 7.7e12
        points = [(b, 2.0 + b / (peak * 0.75) * 1e6) for b in (1e7, 5e7, 2e8, 1e9)]
        efficiency, intercept = ladder_tables.least_squares(points, peak)
        self.assertAlmostEqual(efficiency, 0.75, places=9)
        self.assertAlmostEqual(intercept, 2.0, places=6)
        for fit in self.ladder.fits.values():
            self.assertTrue(0.5 < fit.efficiency <= 1.0)

    def test_rung_6_is_bytes_over_peak(self):
        backend = step_breakdown.decode_backend(self.hw, "fitted", "full")
        moved = sum(op.count * op.bytes for op in self.ladder.operators(backend))
        weights_and_kv = 7_995_883_520 + 64 * (2 * 1152 * 128 * 2 + 2 * 128 * 2)
        self.assertGreater(moved, weights_and_kv)
        self.assertLess(moved, weights_and_kv * 1.01)
        self.assertAlmostEqual(self.full[6].total_us, moved / 8.0e6, places=6)
        self.assertEqual(self.half[6].total_us / self.full[6].total_us, 2.0)
        self.assertEqual(self.full[6].fixed_us, 0.0)

    def test_gap_adds_up_to_the_difference(self):
        best, light = self.full[kernel_ladder.RECOMMENDED_RUNG], self.full[6]
        items = kernel_ladder.gap(best, light)
        self.assertTrue(
            math.isclose(
                sum(items.values()), best.total_us - light.total_us, rel_tol=1e-12
            )
        )


if __name__ == "__main__":
    unittest.main()
