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
from systems import DEFAULT, GPUS, POLICIES, cxl, dram  # noqa: E402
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


class BudgetTest(unittest.TestCase):
    def arms(self):
        return {system.name: (system, dwpd) for system, dwpd in coverage.budget_arms()}

    def test_budgets_hold_each_tier_to_five_years(self):
        arms = self.arms()
        self.assertEqual(arms["8H+SSD4"][1], 3.0)  # the CM7-V's 5-year rating
        # HBF: P/E cycles over 365 x 5 days.
        self.assertAlmostEqual(arms["4H+4F"][1], 100_000 / 1_825)
        self.assertAlmostEqual(arms["8H+4F-tlc"][1], 3_300 / 1_825)
        self.assertEqual(arms["4H+4F-tlc"][0].tier_overrides, {"pe_cycles": 3_300})

    def test_ssd_budget_refills_the_drives_rated_writes(self):
        # Node refill: 8 ranks x half a drive = 3 DWPD of 4 x 3.2 TB a day,
        # which summarize.py counts as exactly five years of life.
        system, dwpd = self.arms()["8H+SSD4"]
        policy = {**POLICIES["dropin"], "write_budget_dwpd": dwpd}
        tier = store(system, policy).offload
        node_per_day = tier.budget.rate * BLOCK * 86_400 * GPUS
        self.assertAlmostEqual(node_per_day / 1e12, 3 * 4 * 3.2)
        pe = summarize.dwpd_pe_cycles(3.0, 12e12, 12.8e12)
        self.assertAlmostEqual(summarize.wear_life_years(pe, 12e12, node_per_day), 5)

    def test_cells_carry_their_systems_budget(self):
        arms = self.arms()
        # Drop-in 33 and write-back 30 loads for the three 8-stack arms,
        # 30 and 27 for the two 4-stack arms.
        for c in check_cells(self, "BUDGET", 3 * (33 + 30) + 2 * (30 + 27)):
            dwpd = arms[c["system"].name][1]
            self.assertEqual(c["policy"]["write_budget_dwpd"], dwpd)

    def test_cells_run_the_capacity_grids_of_e2_extra_and_e3c(self):
        # Drop-in arms over E2's grid with EXTRA, write-back with reuse over
        # E3C's, so the old MID cells lie inside each capacity grid.
        grids = {}
        for c in matrix.EXPERIMENTS["BUDGET"]():
            key = (c["system"].name, c["policy_name"])
            grids.setdefault(key, set()).add((c["trace"], c["load"]))
        ssd = DEFAULT["8H+SSD4"]
        e2 = {
            (c["trace"], c["load"])
            for c in matrix.E2() + matrix.EXTRA()
            if c["system"] is ssd
        }
        e3c = {(c["trace"], c["load"]) for c in matrix.E3C() if c["system"] is ssd}
        self.assertEqual(grids["8H+SSD4", "dropin-life5y"], e2)
        self.assertEqual(grids["8H+SSD4", "writeback-reuse-life5y"], e3c)
        tlc = grids["4H+4F-tlc", "writeback-reuse-life5y"]
        self.assertEqual(max(load for t, load in tlc if t == "coder"), 0.8)
        self.assertEqual(max(load for t, load in tlc if t == "thinking"), 1.0)
        for grid in grids.values():
            self.assertLessEqual({(t, matrix.MID[t]) for t in matrix.TRACES}, grid)


class WeightTest(unittest.TestCase):
    def test_dense_arms_move_half_or_all_ffn_weights(self):
        # 2 fractions x (4H+4F 30, 2H+6F 30 and 8H+4F 33 loads).
        cells = check_cells(self, "E6D", 2 * (30 + 30 + 33))
        fractions = {c["hbf_weights"]["fraction"] for c in cells}
        self.assertEqual(fractions, {0.5, 1.0})
        self.assertTrue(all(c["model"] == "qwen3-32b" for c in cells))

    def test_prefetch_arms_turn_prefetch_off(self):
        # 4 MoE arms x 6 loads, and the 3 dense arms over E6D's grid
        # (4H+4F 30, 2H+6F 30 and 8H+4F 33 loads).
        for c in check_cells(self, "E6P", 4 * 6 + 30 + 30 + 33):
            self.assertFalse(c["hbf_weights"]["prefetch"])

    def test_dense_prefetch_arms_twin_e6ds_all_weights_arms(self):
        # Each dense E6P cell is an E6D w100 cell with prefetch off, and
        # every E6D w100 cell has its twin; the MoE arms keep E6's loads.
        def arm(c):
            weights = {k: v for k, v in c["hbf_weights"].items() if k != "prefetch"}
            key = (c["system"].name, c["policy_name"], c["trace"], c["load"])
            return key + tuple(sorted(weights.items()))

        dense = [c for c in coverage.E6P() if c["model"] == "qwen3-32b"]
        e6d = [c for c in coverage.E6D() if c["label"] == "w100"]
        self.assertEqual(sorted(map(arm, dense)), sorted(map(arm, e6d)))
        moe = {c["load"] for c in coverage.E6P() if c["model"] == "qwen3-235b"}
        self.assertEqual(moe, set(coverage.MOE_LOADS))


class SweepTest(unittest.TestCase):
    def test_agxw_runs_agx_with_the_write_saving_policies(self):
        cells = check_cells(self, "AGXW", 5 * 2 * 9)
        policies = {c["policy_name"] for c in cells}
        self.assertEqual(policies, {"selective", "writeback-reuse"})

    def test_e4d_is_e4_with_blocking_writes(self):
        check_cells(self, "E4D", 80)
        for old, new in zip(matrix.E4(), coverage.E4D(), strict=True):
            self.assertEqual(old["system"], new["system"])
            self.assertEqual((old["trace"], old["load"]), (new["trace"], new["load"]))
            self.assertTrue(old["policy"].pop("save_async"))
            self.assertEqual(old["policy"], new["policy"])
            extra = store_options(new["system"], new["policy"])
            self.assertNotIn("async_write_buffer_bytes", extra)

    def test_moe_sweeps(self):
        # Placement: 3 exponents x 3 strategies x 2 loads; weights 4 x 3 x 2.
        check_cells(self, "E6Z", 18 + 24)
        for c in check_cells(self, "E6R", 2 * 3 * 2):
            copies = int(c["extra_args"][-1])
            self.assertIn(copies, (16, 32, 64))
            self.assertEqual((128 + copies) % GPUS, 0)

    def test_rank_imbalance_is_the_busiest_gpu_over_the_mean(self):
        # Loads 3, 1, 1, 3: mean 2, busiest 3, so 1.5. The per-expert ratio
        # is reported unchanged.
        row = summary_row(
            moe_per_rank_expert_load={"0": 3.0, "1": 1.0, "2": 1.0, "3": 3.0},
            moe_expert_load_imbalance_ratio=16.0,
        )
        self.assertAlmostEqual(row["moe_rank_imbalance"], 1.5)
        self.assertEqual(row["moe_imbalance"], 16.0)
        self.assertEqual(summary_row()["moe_rank_imbalance"], 0.0)


class SmokeTest(unittest.TestCase):
    def test_smokex_runs_each_arm_once_on_the_smoke_window(self):
        cells = coverage.SMOKEX()
        self.assertEqual(len({c["id"] for c in cells}), len(cells))
        self.assertTrue(all(c["trace"] == "smoke" and c["window"] == 0 for c in cells))
        builders = ("E6D", "DRAM", "BUDGET", "E4D", "E6Z", "E6R", "E6P")
        arms = {
            (
                c["experiment"],
                c["model"],
                c["system"].name,
                c["policy_name"],
                c["label"],
            )
            for name in builders
            for c in matrix.EXPERIMENTS[name]()
        }
        self.assertEqual(len(cells), len(arms))
        for c in cells:
            self.assertEqual(c["eplb"], "eplb" in c["extra_args"])


class WidthTest(unittest.TestCase):
    def test_width_runs_three_replicas_at_two_loads_per_arm(self):
        cells = check_cells(self, "WIDTH", 48)
        self.assertTrue(all(c["tp"] == 1 and c["replica"] in (0, 1, 2) for c in cells))
        arm = [c for c in cells if c["trace"] == "traceA" and c["system"].name == "8H+SSD4"
               and c["policy_name"] == "dropin"]
        self.assertEqual(sorted((c["load"], c["replica"]) for c in arm),
                         [(x, r) for x in (3.9731, 4.0462) for r in range(3)])

    def test_cluster_config_sets_the_width(self):
        from systems import cluster_config

        one = cluster_config(DEFAULT["8H+SSD4"], model_is_moe=False, tp=1)
        self.assertEqual(one["num_workers"], 1)
        self.assertEqual(one["worker_groups"][0]["num_workers"], 1)
        self.assertEqual(one["parallel_config"]["tensor_parallel_size"], 1)
        full = cluster_config(DEFAULT["8H+SSD4"], model_is_moe=False)
        self.assertEqual(full["parallel_config"]["tensor_parallel_size"], GPUS)

    def test_replica_trace_deals_whole_sessions_round_robin(self):
        import run

        # Sessions by first turn: {1, 3, 5}, {2}, {4}. Two replicas: 0 serves
        # the first and third sessions, 1 the second.
        parents = {1: -1, 2: -1, 3: 1, 4: -1, 5: 3}
        lines = [json.dumps({"chat_id": c, "parent_chat_id": p}) for c, p in parents.items()]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "t.jsonl"
            src.write_text("\n".join(lines) + "\n")
            for replica, chats in ((0, [1, 3, 4, 5]), (1, [2])):
                dst = run.replica_trace(src, 2, replica, Path(tmp) / f"r{replica}.jsonl")
                got = [json.loads(x)["chat_id"] for x in dst.read_text().splitlines()]
                self.assertEqual(got, chats)


if __name__ == "__main__":
    unittest.main()
