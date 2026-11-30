"""Known-answer tests for hbf-plus MoE routing under skew (``TokenSim.hbfplus.moe``)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from TokenSim.hbfplus.moe import active_experts, feasible_shares, routing_weights
from TokenSim.operator_data.workload import moe_work


ZIPF = SimpleNamespace(distribution="zipf", zipf_s=1.0, zipf_seed=0)
UNIFORM = SimpleNamespace(distribution="uniform")


class FeasibleSharesTest(unittest.TestCase):
    def test_zipf_shares_fit_top_k(self):
        # The hottest of 128 Zipf experts takes 18% of routes, which top-8
        # routing cannot give it: a token picks an expert at most once.
        raw = routing_weights(ZIPF, 128)
        self.assertGreater(max(raw) * 8, 1.0)
        shares = routing_weights(ZIPF, 128, top_k=8)
        self.assertLessEqual(max(shares) * 8, 1.0 + 1e-12)
        self.assertAlmostEqual(sum(shares), 1.0, places=12)
        # Capping keeps the order of the other experts.
        order = sorted(range(128), key=lambda e: raw[e])
        kept = [shares[e] for e in order if shares[e] * 8 < 1.0 - 1e-12]
        self.assertEqual(kept, sorted(kept))

    def test_uniform_is_unchanged(self):
        self.assertEqual(routing_weights(UNIFORM, 128, top_k=8), [1 / 128] * 128)
        self.assertEqual(feasible_shares([0.5, 0.5], 1), [0.5, 0.5])


class ActiveExpertsTest(unittest.TestCase):
    def test_uniform_matches_upstream_count(self):
        shares = [1 / 128] * 128
        copies = {e: 1 for e in range(128)}
        got = active_experts(shares, 8, copies, list(range(16)), 16)
        self.assertAlmostEqual(got, 16 * (1 - (1 - 8 / 128) ** 16), places=9)

    def test_skew_touches_fewer_experts(self):
        shares = routing_weights(ZIPF, 128, top_k=8)
        copies = {e: 1 for e in range(128)}
        for rank in range(8):
            experts = list(range(16 * rank, 16 * rank + 16))
            self.assertLess(active_experts(shares, 8, copies, experts, 16), 10.3)

    def test_replica_splits_its_tokens(self):
        # One expert picked by every token, held on two ranks: each replica
        # still sees a token with near certainty, but half as often.
        one = active_experts([1.0], 1, {0: 2}, [0], 1)
        self.assertAlmostEqual(one, 0.5)

    def test_moe_work_uses_override(self):
        args = (16, 4096, 1536, 8, 128, 1, 8, "bf16")
        base = moe_work(*args, expert_count="expected")
        lighter = moe_work(*args, active_experts=5.0, expert_count="expected")
        self.assertAlmostEqual(
            lighter.weight_bytes / base.weight_bytes,
            5.0 / base.details["active_local_experts"],
        )
        self.assertEqual(lighter.flops, base.flops)


class ExpertCountTest(unittest.TestCase):
    ARGS = (16, 4096, 1536, 8, 128, 1, 8, "bf16")

    def test_default_is_upstream_pairs(self):
        # 16 tokens x top-8 / EP8 = 16 pairs per rank, so upstream reads all 16.
        work = moe_work(*self.ARGS)
        self.assertEqual(work.details["active_local_experts"], 16.0)
        self.assertEqual(
            moe_work(*self.ARGS, active_experts=5.0).weight_bytes, work.weight_bytes
        )

    def test_expected_counts_distinct_experts(self):
        work = moe_work(*self.ARGS, expert_count="expected")
        expected = 16 * (1 - (1 - 8 / 128) ** 16)
        self.assertAlmostEqual(work.details["active_local_experts"], expected)

    def test_config_validation(self):
        from TokenSim.errors import ConfigurationError
        from TokenSim.moe.config import RoutingConfig

        self.assertEqual(RoutingConfig().expert_count, "pairs")
        with self.assertRaises(ConfigurationError):
            RoutingConfig(expert_count="all")
        with self.assertRaises(ConfigurationError):
            RoutingConfig(distribution="empirical")


class EmpiricalProfileTest(unittest.TestCase):
    PATH = "data/moe_routing/qwen3_30b_a3b_swe_rebench.json"

    def test_profile_matches_measured_head_and_tail(self):
        routing = SimpleNamespace(
            distribution="empirical", profile=self.PATH, zipf_seed=308, zipf_s=1.0
        )
        shares = routing_weights(routing, 128, top_k=8)
        self.assertAlmostEqual(sum(shares), 1.0, places=9)
        self.assertAlmostEqual(max(shares), 0.0428, places=3)
        copies = {e: 1 for e in range(128)}
        touched = [
            active_experts(shares, 8, copies, list(range(16 * r, 16 * r + 16)), 16)
            for r in range(8)
        ]
        self.assertAlmostEqual(sum(touched) / 8, 8.15, places=1)
        loads = [sum(shares[16 * r : 16 * r + 16]) for r in range(8)]
        self.assertAlmostEqual(max(loads) * 8, 1.34, places=2)

    def test_resampled_to_other_expert_counts(self):
        from TokenSim.hbfplus.moe import profile_weights

        self.assertEqual(len(profile_weights(self.PATH, 64)), 64)
        self.assertEqual(len(profile_weights(self.PATH, 256)), 256)


if __name__ == "__main__":
    unittest.main()
