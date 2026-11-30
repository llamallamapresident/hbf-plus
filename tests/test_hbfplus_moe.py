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
        base = moe_work(*args)
        lighter = moe_work(*args, active_experts=5.0)
        self.assertAlmostEqual(
            lighter.weight_bytes / base.weight_bytes,
            5.0 / base.details["active_local_experts"],
        )
        self.assertEqual(lighter.flops, base.flops)


if __name__ == "__main__":
    unittest.main()
