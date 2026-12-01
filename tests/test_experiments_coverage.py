"""Known-answer tests for the coverage experiments (experiments/matrix_coverage.py).

They check the systems and policies these experiments add, and that each
experiment builds the cells its docstring describes. Each case is small
enough to check by hand.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "experiments", ROOT / "examples/storage/hbf"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import matrix  # noqa: E402
import matrix_coverage as coverage  # noqa: E402
import summarize  # noqa: E402
from systems import DEFAULT, POLICIES, cxl, dram  # noqa: E402
from systems import kv_transfer_config  # noqa: E402
from TokenSim.mooncake.config import parse_mooncake_config  # noqa: E402
from TokenSim.mooncake.store import MooncakeStore  # noqa: E402

GIB = 1 << 30
BLOCK = 1 << 19  # Qwen3-32B: 16 tokens x 32 KiB per rank


def store_options(system, policy=None):
    extra = kv_transfer_config(system, policy or POLICIES["dropin"])
    return extra["kv_connector_extra_config"]


def store(system, policy=None):
    return MooncakeStore(parse_mooncake_config(store_options(system, policy)), BLOCK)


def check_cells(test, name, count):
    """The experiment has ``count`` cells, unique ids, and is registered."""
    cells = matrix.EXPERIMENTS[name]()
    test.assertEqual(len(cells), count)
    test.assertEqual(len({c["id"] for c in cells}), count)
    test.assertTrue(all(c["experiment"] == name for c in cells))
    return cells


def summary_row(**result_fields):
    """summarize.row_for on a one-request cell without a flash tier."""
    cell = {
        "experiment": "T",
        "id": "t",
        "model": "m",
        "trace": "t",
        "window": "full",
        "load": 1.0,
        "system": "8H+DRAM1T",
        "policy_name": "dropin",
    }
    result = {
        "hbfplus_request_latencies": {"e2e_s": [1.0], "ttft_s": [0.1], "tbt_s": [0.01]},
        "duration": 10.0,
        "output_qps": 0.1,
        "output_token_ps": 1.0,
        "prefix_cache_hit_rate": 0.5,
        "mooncake_disk_hit_tokens": 0,
        "kv_cache_capacity_tokens_per_dp_rank": 1,
        "connector_save_wait_time": 0.0,
        "connector_load_wait_time": 0.0,
        "preemption_count": 0,
        **result_fields,
    }
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "cell.json").write_text(json.dumps(cell))
        (Path(tmp) / "result.json").write_text(json.dumps(result))
        return summarize.row_for(Path(tmp))


class DramTest(unittest.TestCase):
    def test_host_dram_alone_is_a_node_local_pool(self):
        # 1 TiB per node over 8 GPUs: rank 0 holds 128 GiB.
        system = dram(8, 1)
        self.assertEqual(system.name, "8H+DRAM1T")
        extra = store_options(system)
        self.assertNotIn("memory_capacity_blocks", extra)
        self.assertNotIn("offload", extra)
        self.assertEqual(extra["offload_path"], "local")
        self.assertTrue(extra["overlap_loads"])
        built = store(system)
        self.assertEqual(built.memory_capacity_bytes, 128 * GIB)
        self.assertIsNone(built.offload)

    def test_host_dram_above_ssds_keeps_the_ssd_tier(self):
        system = dram(4, 1, DEFAULT["4H+SSD4"])
        self.assertEqual(system.name, "4H+DRAM1T+SSD4")
        extra = store_options(system)
        self.assertEqual(
            extra["offload"]["config"], {"preset": "kioxia_cm7v", "stacks": 0.5}
        )
        self.assertEqual(store(system).memory_capacity_bytes, 128 * GIB)
        # The control keeps the one-block host tier of every earlier cell.
        self.assertEqual(store_options(DEFAULT["4H+SSD4"])["memory_capacity_blocks"], 1)

    def test_dram_needs_the_flash_systems_hbm(self):
        with self.assertRaises(ValueError):
            dram(8, 1, DEFAULT["4H+SSD4"])

    def test_cxl_expanders_are_a_node_pool_without_flash_pieces(self):
        # 8 expanders per node: rank 0 sees one, 256 GiB at 52 GB/s.
        system = cxl(8, 8)
        self.assertEqual(system.name, "8H+CXL8")
        extra = store_options(system)
        self.assertEqual(extra["offload"]["name"], "cxl")
        self.assertEqual(extra["offload_path"], "local")
        self.assertEqual(extra["media_rw"], "shared")
        for flash_only in ("gc_mode", "media_erase", "read_reclaim_threshold"):
            self.assertNotIn(flash_only, extra)
        tier = store(system).offload
        self.assertEqual(tier.backend.capacity_bytes, 256 * GIB)
        self.assertEqual(tier.profile["seq_read_bandwidth_bytes_per_s"], 52e9)

    def test_cells_run_the_capacity_grids_of_e2_extra_and_e3c(self):
        # 5 systems per HBM: 8H drop-in 33 and async 30 loads, 4H 30 and 27.
        check_cells(self, "DRAM", 5 * (33 + 30 + 30 + 27))
        eight, four = DEFAULT["8H+SSD4"], DEFAULT["4H+SSD4"]
        self.assertEqual(coverage.capacity_loads("coder", eight, "dropin")[-1], 1.2)
        self.assertEqual(coverage.capacity_loads("coder", four, "dropin")[-1], 0.8)
        self.assertEqual(max(coverage.capacity_loads("thinking", four, "async")), 1.0)
        e3c = {(c["trace"], c["load"]) for c in matrix.E3C() if c["system"] is eight}
        ours = {
            (t, load)
            for t in matrix.TRACES
            for load in coverage.capacity_loads(t, eight, "async")
        }
        self.assertEqual(ours, e3c)

    def test_summary_reports_host_memory_hits_without_a_flash_tier(self):
        row = summary_row(mooncake_memory_hit_tokens=4_096)
        self.assertEqual(row["dram_hit_tokens"], 4_096)
        self.assertNotIn("flash_write_bytes", row)


if __name__ == "__main__":
    unittest.main()
