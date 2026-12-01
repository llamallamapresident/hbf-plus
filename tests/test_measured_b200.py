"""Compare the analytical B200 TP8 costs with the measured vLLM tables.

``data/operator_data/b200_sxm/vllm`` holds AIConfigurator's measurements of
vLLM 0.24.0 on a stock HGX B200 node. The experiment matrix prices every main
cell with the analytical models instead (``--latency_backend analytical``),
so these tests price the measured shapes with the same models and require
each estimate to stay within a stated tolerance of the measured row.
"""

import unittest
from pathlib import Path
from types import SimpleNamespace

from TokenSim.comm.collective_types import CollectiveQuery
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.topology import TopologyPlacement
from TokenSim.latency import build_latency_backend
from TokenSim.latency.operator_table import collective_model_for

ROOT = Path(__file__).resolve().parents[1]
TOPOLOGY = "hgx_b200_8x_xdr_measured"  # the analytical cells' node (opt-in)
UPSTREAM_TOPOLOGY = "hgx_b200_8x_xdr"  # upstream TokenSim's node, unchanged
STOCK = "b200_sxm"  # the measured device: 180 GiB at 7.7 TB/s
TP = 8

# All-reduce tolerance, relative to the measured row. The table is not smooth:
# no cost that is a straight line in message size with a fixed cost below
# 17 us (the small messages set it near 8 to 17 us) is within 13% of both the
# 64 MiB row (442 us) and the 512 MiB row (2,604 us). The same vLLM kernel
# measured on the B300 (data/operator_data/b300_sxm/vllm) differs from these
# rows by up to 11% from 8 KiB up, apart from 512 KiB and 1 MiB. 20% leaves
# room for both.
ALLREDUCE_TOLERANCE = 0.20
# At 128 KiB and 256 KiB the kernel takes 25.8 and 26.1 us, more than at
# 512 KiB (17.2 us), and the B300 table shows the same step. A cost that grows
# with message size cannot follow it, so at these sizes the estimate only has
# to lie between the last row before the step (64 KiB) and the row itself.
STEP_SIZES = (131072, 262144)
SMALLEST = 8192

# GEMM tolerance per call, in microseconds. The measured rows of one (n, k)
# scatter by up to 1.1 us between neighbouring batch sizes (the 5120 x 1024
# projection takes 3.2 to 4.3 us from m = 1 to 17), and the largest gap over
# the decode batches below is 3.5 us (QKV projection at m = 32, interpolated
# between the n = 1,024 and 1,536 rows).
GEMM_TOLERANCE_US = 4.0
DECODE_BATCHES = (1, 8, 16, 32, 64, 128)


def hardware():
    return HardwareContext.load(ROOT / "data")


def allreduce_rows(package):
    """Measured bf16 custom all-reduce rows of one 8-GPU node, by size."""
    return sorted(
        (int(row["message_bytes"]), float(row["latency_us"]))
        for row in package.tables["collective"]
        if row["operation"] == "all_reduce"
        and row["dtype"] == "bf16"
        and row["group_size"] == TP
        and row["nodes"] == 1
    )


def analytical_collectives(hw, device_id=STOCK, topology=TOPOLOGY):
    """The collective model a TP8 worker builds under the analytical backend."""
    placement = TopologyPlacement(
        topology=hw.topology(topology),
        device_index_by_worker={rank: rank for rank in range(TP)},
    )
    model = collective_model_for(
        hw.device(device_id), placement, hw.links, None, fallback="analytical_only"
    )
    return model, placement.layout(list(range(TP)))


class AllReduceAgainstMeasuredTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hw = hardware()
        cls.rows = allreduce_rows(cls.hw.operator_package(STOCK, "vllm"))
        cls.model, cls.layout = analytical_collectives(cls.hw)

    def estimate(self, message_bytes):
        query = CollectiveQuery("all_reduce", message_bytes, self.layout, "bf16")
        return self.model.estimate(query).latency_us

    def test_table_holds_the_rows_the_check_reads(self):
        sizes = [size for size, _ in self.rows]
        self.assertEqual(sizes[0], 128)
        self.assertEqual(sizes[-1], 536870912)
        self.assertTrue(set(STEP_SIZES) < set(sizes))
        self.assertIn(SMALLEST, sizes)

    def test_every_size_from_8_kib_is_within_tolerance(self):
        before_step = max(t for size, t in self.rows if size < min(STEP_SIZES))
        for size, measured in self.rows:
            if size < SMALLEST:
                continue
            estimate = self.estimate(size)
            with self.subTest(message_bytes=size, measured_us=measured):
                if size in STEP_SIZES:
                    self.assertGreaterEqual(estimate, before_step)
                    self.assertLessEqual(estimate, measured)
                else:
                    self.assertLessEqual(
                        abs(estimate / measured - 1), ALLREDUCE_TOLERANCE, estimate
                    )

    def test_b200_devices_share_the_communication_settings(self):
        # The HBM comparison changes only memory, so every B200 package
        # variant must price a collective exactly as the stock B200 does.
        for topology in (TOPOLOGY, UPSTREAM_TOPOLOGY):
            stock_model, layout = analytical_collectives(self.hw, STOCK, topology)
            query = CollectiveQuery("all_reduce", 10240, layout, "bf16")
            stock = stock_model.estimate(query).latency_us
            for path in sorted((ROOT / "data/devices").rglob("b200_sxm*.yaml")):
                model, _ = analytical_collectives(self.hw, path.stem, topology)
                with self.subTest(topology=topology, device=path.stem):
                    self.assertEqual(model.estimate(query).latency_us, stock)

    def test_upstream_topology_keeps_upstream_cost(self):
        # hgx_b200_8x_xdr stays as upstream TokenSim has it, so the regression
        # check (experiments/validation/validate_regression.py, b200_sxm_hbf2)
        # still compares equal inputs. Tree: 10 us launch, 6 rounds of 1 us,
        # 2 (M + 4 MiB) bytes at 900 GB/s x 0.4.
        model, layout = analytical_collectives(
            self.hw, "b200_sxm_hbf2", UPSTREAM_TOPOLOGY
        )
        result = model.estimate(CollectiveQuery("all_reduce", 10240, layout, "bf16"))
        expected = 10.0 + 6 * 1.0 + 2 * (10240 + 4194304) / (900e9 * 0.4) * 1e6
        self.assertAlmostEqual(result.latency_us, expected, places=9)
        self.assertAlmostEqual(result.latency_us, 39.358578, places=6)
        self.assertEqual(
            (result.levels[0].algorithm, result.levels[0].steps), ("tree", 6)
        )


class GemmAgainstMeasuredTest(unittest.TestCase):
    """The analytical GEMMs of a Qwen3-32B TP8 decode step on the stock B200."""

    @classmethod
    def setUpClass(cls):
        hw = hardware()
        model = hw.models.resolve(str(ROOT / "data/models/qwen3-32b.yaml"))
        parallel = ParallelConfig(tensor_parallel_size=TP)
        device = hw.device(STOCK)
        cls.analytical = build_latency_backend(
            "analytical", device=device, model=model, parallel_config=parallel
        )
        # table_only: a shape the tables cannot answer raises instead of
        # falling back to the formula under test.
        cls.measured = build_latency_backend(
            "operator_table",
            device=device,
            model=model,
            parallel_config=parallel,
            package=hw.operator_package(STOCK, "vllm"),
            fallback="table_only",
        )
        b = cls.analytical
        cls.shapes = {
            "qkv": (b.q_dim_local + 2 * b.kv_dim_local, model.hidden_size),
            "o": (model.hidden_size, b.q_dim_local),
            "gate_up": (model.ffn_projection_count * b.inter_local, model.hidden_size),
            "down": (model.hidden_size, b.inter_local),
            "lm_head": (b.vocab_local, model.hidden_size),
        }

    def test_shapes_are_the_tp8_slices(self):
        self.assertEqual(
            self.shapes,
            {
                "qkv": (1280, 5120),
                "o": (5120, 1024),
                "gate_up": (6400, 5120),
                "down": (5120, 3200),
                "lm_head": (18992, 5120),
            },
        )

    def test_decode_gemms_are_within_tolerance(self):
        for m in DECODE_BATCHES:
            for name, (n, k) in self.shapes.items():
                estimate = self.analytical.gemm(m, n, k)
                measured = self.measured.gemm(m, n, k)
                with self.subTest(gemm=name, m=m, measured_us=measured):
                    self.assertLessEqual(
                        abs(estimate - measured), GEMM_TOLERANCE_US, estimate
                    )


if __name__ == "__main__":
    unittest.main()
