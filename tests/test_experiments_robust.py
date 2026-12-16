"""Known-answer tests for the robustness experiments (experiments/matrix_robust.py).

They cover the cost model's price arguments, the closed-loop WEKA filter and
the cells that run.py turns into TokenSim commands. Each case is small enough
to check by hand.
"""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "experiments", ROOT / "experiments" / "traces"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def load_cost():
    # analysis/__init__ imports matplotlib, so load prices.py on its own.
    spec = importlib.util.spec_from_file_location(
        "robust_cost", ROOT / "experiments" / "analysis" / "prices.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CostPriceTest(unittest.TestCase):
    def setUp(self):
        self.cost = load_cost()

    def relative_cost(self, price, ratio, **prices):
        base = self.cost.node_usd_per_hour(8, 0, 4, 0.0, **prices)
        node = self.cost.node_usd_per_hour(8, 4, 0, price, **prices)
        return node / ratio / base

    def test_break_even_gives_equal_cost_per_token(self):
        for prices in (
            {},
            {"gpu_hour_usd": 3.70},
            {"ssd_usd_per_gb": 2 * self.cost.SSD_USD_PER_GB},
        ):
            p_star = self.cost.break_even_hbf_price(1.13, 8, 4, **prices)
            self.assertAlmostEqual(self.relative_cost(p_star, 1.13, **prices), 1.0)

    def test_hbm_price_cannot_move_full_hbm_systems(self):
        cheap = self.cost.break_even_hbf_price(1.13, 8, 4, hbm_usd_per_gb=6.2)
        dear = self.cost.break_even_hbf_price(1.13, 8, 4, hbm_usd_per_gb=24.8)
        self.assertAlmostEqual(cheap, dear)
        # 4H+4F is credited for the four stacks it gives up.
        low = self.cost.break_even_hbf_price(0.92, 4, 4, hbm_usd_per_gb=6.2)
        high = self.cost.break_even_hbf_price(0.92, 4, 4, hbm_usd_per_gb=24.8)
        self.assertGreater(high, low)

    def test_dearer_gpu_time_raises_break_even_with_more_capacity(self):
        own = self.cost.break_even_hbf_price(1.13, 8, 4)
        rent = self.cost.break_even_hbf_price(
            1.13, 8, 4, gpu_hour_usd=self.cost.GPU_RENTAL_HOUR_USD
        )
        self.assertGreater(rent, own)

    def test_ssd_price_sets_break_even_without_capacity_gain(self):
        # Equal capacity: HBF pays only through the SSDs it replaces, so the
        # break-even scales with the SSD price (both amortized over 5 years).
        one = self.cost.break_even_hbf_price(1.0, 8, 4)
        two = self.cost.break_even_hbf_price(
            1.0, 8, 4, ssd_usd_per_gb=2 * self.cost.SSD_USD_PER_GB
        )
        self.assertAlmostEqual(two, 2 * one)


@unittest.skipUnless(importlib.util.find_spec("orjson"), "orjson not installed")
class ClosedLoopTraceTest(unittest.TestCase):
    def tree(self):
        def req(t, length, hashes):
            return {
                "t": t,
                "model": "m",
                "in": length,
                "out": 10,
                "hash_ids": hashes,
                "api_time": 1.0,
                "type": "n",
            }

        return {
            "id": "tree",
            "block_size": 64,
            "hash_id_scope": "local",
            "requests": [
                {
                    "type": "subagent",
                    "t": 0.0,
                    "agent_id": "early",
                    "requests": [req(0.5, 64, [9])],
                },
                req(1.0, 128, [0, 1]),
                req(5.0, 256, [0, 1, 2, 3]),  # over the 200-token cap
                {
                    "type": "subagent",
                    "t": 6.0,
                    "agent_id": "kept",
                    "requests": [req(6.5, 64, [7]), req(7.0, 512, list(range(8)))],
                },
                req(9.0, 128, [0, 1]),
            ],
        }

    def test_filter_drops_over_context_requests_and_orphans(self):
        from TokenSim.workload.agentx_support.parser import parse_trace_graph
        from trace_common import PadIds
        from weka_closed import filter_tree

        tree, counts = filter_tree(self.tree(), 200, PadIds())
        self.assertEqual(counts["raw_requests"], 6)
        # The over-cap main request, the long subagent request and the
        # subagent spawned before any kept main request.
        self.assertEqual(counts["dropped_requests"], 3)
        self.assertEqual(counts["subagents_dropped"], 1)
        self.assertEqual(tree["block_size"], 16)
        first = tree["requests"][0]
        self.assertEqual(first["hash_ids"], [0, 1, 2, 3, 4, 5, 6, 7])
        graph = parse_trace_graph(tree)
        self.assertEqual(graph.request_count, 3)

    def test_tree_without_main_requests_is_dropped(self):
        from trace_common import PadIds
        from weka_closed import filter_tree

        tree, counts = filter_tree(self.tree(), 64, PadIds())
        self.assertIsNone(tree)
        self.assertEqual(counts["dropped_requests"], counts["raw_requests"])


class RobustCellTest(unittest.TestCase):
    def test_closed_loop_cells(self):
        import matrix_robust

        cells = matrix_robust.AGX()
        ids = [c["id"] for c in cells]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(
            len(cells),
            len(matrix_robust.AGX_SYSTEMS) * 2 * len(matrix_robust.AGX_CONCURRENCY),
        )
        extra = cells[0]["extra_args"]
        self.assertEqual(extra[extra.index("--workload_type") + 1], "agentx_weka")
        self.assertEqual(
            extra[extra.index("--agentx_concurrency") + 1],
            str(cells[0]["concurrency"]),
        )

    def test_measured_cells_pair_both_models_on_the_stock_device(self):
        import matrix_robust

        cells = matrix_robust.MEAS()
        self.assertEqual(len(cells), len({c["id"] for c in cells}))
        self.assertTrue(all(c["system"].gpu_device == "b200_sxm" for c in cells))
        measured = [c for c in cells if c["label"] == "vllm"]
        grid = sum(len(loads) for loads in matrix_robust.MEASURED_LOADS.values())
        self.assertEqual(len(measured), len(matrix_robust.MEAS_SYSTEMS) * grid)
        arms = {(c["system"].name, c["trace"], c["label"]) for c in cells}
        self.assertEqual(len(arms), len(matrix_robust.MEAS_SYSTEMS) * 4 * 2)
        for c in measured:
            args = c["extra_args"]
            self.assertEqual(
                args[args.index("--latency_backend") + 1], "operator_table"
            )


if __name__ == "__main__":
    unittest.main()


class TopologyForTest(unittest.TestCase):
    def test_measured_tables_keep_the_upstream_node(self):
        import systems

        for extra, expected in (
            ([], systems.TOPOLOGY),
            (["--latency_backend", "analytical"], systems.TOPOLOGY),
            (["--latency_backend", "operator_table"], systems.UPSTREAM_TOPOLOGY),
            (["--latency_backend=operator_table"], systems.UPSTREAM_TOPOLOGY),
            (
                ["--latency_backend=operator_table", "--latency_backend", "analytical"],
                systems.TOPOLOGY,
            ),
        ):
            with self.subTest(extra=extra):
                self.assertEqual(systems.topology_for(extra), expected)
