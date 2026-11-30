"""Known-answer tests for the hbf-plus additions (TokenSim/hbfplus).

Each case is small enough to check by hand.
"""

import unittest
from types import SimpleNamespace

from TokenSim.hbfplus.admission import SecondHitAdmit, WriteBudget, make_admission_rule
from TokenSim.hbfplus.eviction import EVICTION_POLICIES, make_eviction_policy
from TokenSim.mooncake import KeyMetadata, PoolKey
from TokenSim.mooncake.config import parse_mooncake_config
from TokenSim.mooncake.store import MooncakeStore

ANY = lambda key: True  # noqa: E731


def drain(policy, n, can_evict=ANY):
    return [policy.victim(can_evict) for _ in range(n)]


class EvictionPolicyTest(unittest.TestCase):
    def setUp(self):
        self.policies = {
            name: make_eviction_policy(name, 4) for name in EVICTION_POLICIES
        }
        for policy in self.policies.values():
            for key in "abcd":
                policy.insert(key)
            policy.access("a")  # a is hit once

    def test_simple_orders_match_sglang_priorities(self):
        # SGLang evict_policy.py: LRU by last access, FIFO by creation,
        # MRU/FILO the reverses, LFU by (hits, last access).
        self.assertEqual(drain(self.policies["lru"], 4), ["b", "c", "d", "a"])
        self.assertEqual(drain(self.policies["fifo"], 4), ["a", "b", "c", "d"])
        self.assertEqual(drain(self.policies["mru"], 4), ["a", "d", "c", "b"])
        self.assertEqual(drain(self.policies["filo"], 4), ["d", "c", "b", "a"])
        self.assertEqual(drain(self.policies["lfu"], 4), ["b", "c", "d", "a"])

    def test_pinned_keys_are_skipped(self):
        for name, policy in self.policies.items():
            with self.subTest(policy=name):
                victim = policy.victim(lambda key: key != "b" and key != "a")
                self.assertNotIn(victim, {"a", "b"})
                self.assertNotIn(victim, policy)
                self.assertEqual(len(policy), 3)

    def test_remove_forgets_key(self):
        for name, policy in self.policies.items():
            with self.subTest(policy=name):
                policy.remove("c")
                self.assertNotIn("c", policy)
                self.assertNotIn("c", drain(policy, 3))

    def test_arc_promotes_hits_and_learns_from_ghosts(self):
        arc = self.policies["arc"]
        # a was hit, so it sits in T2; T1 holds b, c, d.
        self.assertEqual(list(arc.t2), ["a"])
        self.assertEqual(list(arc.t1), ["b", "c", "d"])
        self.assertEqual(arc.victim(ANY), "b")  # T1 >= target (0): evict from T1
        self.assertIn("b", arc.b1)
        arc.insert("b")  # B1 ghost hit: grow target_t1 and enter T2
        self.assertGreater(arc.target_t1, 0)
        self.assertIn("b", arc.t2)

    def test_s3fifo_keeps_frequent_keys_and_drops_one_hit_wonders(self):
        s3 = make_eviction_policy("s3fifo", 10)  # small FIFO holds 1, main 9
        for key in range(10):
            s3.insert(key)
        for _ in range(2):
            s3.access(0)  # key 0 reaches frequency 2
        # Small FIFO is the eviction source while main is within its share:
        # key 0 moves to main, key 1 (never hit) leaves and becomes a ghost.
        self.assertEqual(s3.victim(ANY), 1)
        self.assertIn(0, s3.main)
        self.assertIn(1, s3.ghost)
        s3.insert(1)  # a ghost hit goes straight to main
        self.assertIn(1, s3.main)


class AdmissionTest(unittest.TestCase):
    def test_second_hit_admits_on_second_offer(self):
        rule = SecondHitAdmit(capacity_blocks=2, threshold=2, history_factor=1.0)
        self.assertFalse(rule.admit("a"))
        self.assertTrue(rule.admit("a"))
        # History holds two keys: a third offer pushes out the oldest.
        rule.admit("b")
        rule.admit("c")
        rule.admit("d")
        self.assertFalse(rule.admit("b"))  # b was forgotten, first offer again

    def test_always(self):
        self.assertTrue(make_admission_rule("always", 1).admit("x"))

    def test_write_budget_refills_at_dwpd_rate(self):
        # 1 DWPD of 86,400 blocks is one block per second; 2 s of burst.
        budget = WriteBudget(dwpd=1.0, capacity_bytes=86_400, block_bytes=1, burst_s=2)
        self.assertEqual(budget.size, 2.0)
        self.assertTrue(budget.take(0.0))
        self.assertTrue(budget.take(0.0))
        self.assertFalse(budget.take(0.0))
        self.assertTrue(budget.take(1.0))
        self.assertEqual((budget.granted, budget.denied), (3, 1))


def store(**options):
    config = parse_mooncake_config(
        {
            "memory_capacity_blocks": 1,
            "offload": {
                "backend": "tokensim_hbf:HBFBackend",
                "name": "hbf",
                "config": {
                    "capacity_bytes": 3 * 64,
                    "seq_read_bandwidth_bytes_per_s": 64,
                    "seq_write_bandwidth_bytes_per_s": 64,
                    "random_4k_read_bandwidth_bytes_per_s": 64,
                    "random_4k_write_bandwidth_bytes_per_s": 64,
                    "read_latency_us": 0,
                    "write_latency_us": 0,
                },
            },
            **options,
        }
    )
    return MooncakeStore(config, block_bytes=64)


def key(name):
    return PoolKey(KeyMetadata("test"), name)


class StoreIntegrationTest(unittest.TestCase):
    def metrics(self, s):
        return s.stats.as_dict()["storage_metrics"]["default"]["hbf"]

    def test_default_writes_every_block(self):
        s = store()
        for name in "ab":
            s.put([key(name)], now=10.0)
        self.assertEqual(self.metrics(s)["write_blocks"], 2)

    def test_second_hit_writes_only_reused_blocks(self):
        # One DRAM block: every put pushes the previous block out of DRAM.
        # A refused block must be dropped, not offered to flash again.
        s = store(offload_admission_policy="second_hit")
        for name in "abc":
            s.put([key(name)], now=10.0)
        metrics = self.metrics(s)
        self.assertEqual(metrics["write_blocks"], 0)
        self.assertEqual(metrics["admission_rejected_blocks"], 3)
        self.assertNotIn(key("a").to_string(), s.objects)
        s.put([key("a")], now=20.0)  # second offer of a
        self.assertEqual(self.metrics(s)["write_blocks"], 1)

    def test_offload_eviction_policy_picks_victim(self):
        s = store(offload_eviction_policy="fifo")
        for step, name in enumerate("abc"):
            s.put([key(name)], now=10.0 * (step + 1))  # each write completes
        s.get([key("a")], s.objects[key("a").to_string()].tier, now=40.0)
        s.put([key("d")], now=50.0)  # flash holds 3 blocks: FIFO evicts a
        self.assertFalse(s.offload.contains(key("a").to_string()))
        metrics = self.metrics(s)
        self.assertEqual(metrics["evicted_blocks"], 1)
        self.assertEqual(metrics["evicted_unread_blocks"], 0)

    def test_write_budget_refuses_past_the_bucket(self):
        # 3 blocks of capacity at 1 DWPD: 3 / 86,400 blocks per second, so the
        # bucket holds one token for any burst under a day.
        s = store(write_budget_dwpd=1.0, write_budget_burst_s=1.0)
        for name in "abc":
            s.put([key(name)], now=10.0)
        metrics = self.metrics(s)
        self.assertEqual(metrics["write_blocks"], 1)
        self.assertEqual(metrics["budget_denied_blocks"], 2)

    def test_media_queue_serializes_writes(self):
        # Each write is 64 B at 64 B/s: one second of service.
        free = store()
        shared = store(media_queue="shared")
        for s in (free, shared):
            s.put([key("a")], now=0.0, channel=0)
            s.put([key("b")], now=0.0, channel=1)
        self.assertAlmostEqual(self.metrics(free)["queue_wait_seconds"], 0.0)
        self.assertAlmostEqual(self.metrics(shared)["queue_wait_seconds"], 1.0)
        per_rank = store(media_queue="per_rank")
        per_rank.put([key("a")], now=0.0, channel=0)
        per_rank.put([key("b")], now=0.0, channel=1)
        self.assertAlmostEqual(self.metrics(per_rank)["queue_wait_seconds"], 0.0)

    def test_memory_policy_none_never_evicts(self):
        # TokenSim's "none" host policy admits without tracking an order.
        s = store(eviction_policy="none", memory_capacity_blocks=4)
        s.put([key("a")], now=0.0)
        self.assertIn(key("a").to_string(), s.objects)


class BatchIOTest(unittest.TestCase):
    def test_batch_pays_fixed_latency_once(self):
        # Four 64 B blocks at 64 B/s with 1 s fixed write latency:
        # one at a time 4 x (1 + 1) = 8 s; batched 1 + 4 = 5 s.
        def build(batch):
            config = parse_mooncake_config(
                {
                    "memory_capacity_blocks": 1,
                    "batch_io": batch,
                    "offload": {
                        "backend": "tokensim_hbf:HBFBackend",
                        "name": "hbf",
                        "config": {
                            "capacity_bytes": 64 * 64,
                            "seq_read_bandwidth_bytes_per_s": 64,
                            "seq_write_bandwidth_bytes_per_s": 64,
                            "random_4k_read_bandwidth_bytes_per_s": 64,
                            "random_4k_write_bandwidth_bytes_per_s": 64,
                            "read_latency_us": 1e6,
                            "write_latency_us": 1e6,
                        },
                    },
                }
            )
            return MooncakeStore(config, block_bytes=64)

        for batch, expected in ((False, 8.0), (True, 5.0)):
            s = build(batch)
            timing = s.put_with_timing([key(n) for n in "abcd"], now=0.0)
            with self.subTest(batch=batch):
                self.assertAlmostEqual(timing.blocking_latency, expected)


def device_tier(media=None, **options):
    """An offload tier of 64 B blocks on a 64 B/s device with 1 s latencies."""
    media_config = {
        "capacity_bytes": 64 * 64,
        "seq_read_bandwidth_bytes_per_s": 64,
        "seq_write_bandwidth_bytes_per_s": 64,
        "random_4k_read_bandwidth_bytes_per_s": 64,
        "random_4k_write_bandwidth_bytes_per_s": 64,
        "read_latency_us": 1e6,
        "write_latency_us": 1e6,
        **(media or {}),
    }
    config = parse_mooncake_config(
        {
            "memory_capacity_blocks": 1,
            "media_queue": "shared",
            "offload": {
                "backend": "tokensim_hbf:HBFBackend",
                "name": "hbf",
                "config": media_config,
            },
            **options,
        }
    )
    return MooncakeStore(config, block_bytes=64).offload


class DeviceModelTest(unittest.TestCase):
    def test_queue_depth_overlaps_fixed_latency(self):
        # Two 1-block reads at t=0, each 1 s fixed + 1 s transfer. In turn the
        # second takes 2 s queued + 2 s; with 32 outstanding its fixed latency
        # overlaps the first read and only the transfers serialize.
        for depth, expected in ((1, 4.0), (32, 2.0)):
            t = device_tier(media_queue_depth=depth)
            for name in "ab":
                t.write(name, 1, now=0.0)
            t.read("a", now=100.0)
            with self.subTest(depth=depth):
                self.assertAlmostEqual(t.read("b", now=100.0).latency, expected)

    def test_read_waits_for_program_in_service(self):
        # A 2 s write (1 s program + 1 s transfer) issued at 10 s holds the
        # medium until 12 s. A read at 10.5 s: split lanes never wait, a shared
        # lane waits for the whole write, read priority waits out one program.
        for rw, wait in (("split", 0.0), ("shared", 1.5), ("read_priority", 0.5)):
            t = device_tier(media_rw=rw)
            t.write("old", 1, now=0.0)
            t.write("new", 1, now=10.0)
            with self.subTest(rw=rw):
                self.assertAlmostEqual(t.read("old", now=10.5).queue_wait, wait)

    GEOMETRY = {"capacity_bytes": 12 * 64, "planes": 2, "pages_per_block": 1, "page_bytes": 64}

    def test_erase_unit_reclaim(self):
        # 6 erase units of 2 blocks; 1 unit of slack plus 2 working units
        # leave 6 live blocks. Reading a, c and e keeps one live block in each
        # of the first three units while LRU evicts b, d and f. When fewer than
        # two units are free, the emptiest unit is reclaimed: "copy" rewrites
        # its live block, "drop" evicts it.
        for mode in ("copy", "drop"):
            t = device_tier(self.GEOMETRY, gc_mode=mode, gc_reserve=0.0)
            for name in "abcdef":
                t.write(name, 1, now=0.0)
            for name in "ace":
                t.read(name, now=1.0)
            ops = [t.write(name, 1, now=2.0) for name in "ghi"]
            with self.subTest(mode=mode):
                self.assertEqual(sum(op.gc_segments for op in ops), 1)
                self.assertEqual(sum(op.gc_copied for op in ops), mode == "copy")
                self.assertEqual(sum(op.gc_dropped for op in ops), mode == "drop")
                kept = sum(t.contains(name) for name in "ace")
                self.assertEqual(kept, 3 if mode == "copy" else 2)
                self.assertFalse(any(t.contains(name) for name in "bdf"))

    def test_fifo_needs_no_copies(self):
        # With FIFO eviction whole erase units die together: write
        # amplification stays at 1.
        geometry = self.GEOMETRY
        t = device_tier(geometry, gc_mode="copy", gc_reserve=0.0, offload_eviction_policy="fifo")
        copied = sum(t.write(f"k{i}", 1, now=float(i)).gc_copied for i in range(40))
        self.assertEqual(copied, 0)

    def test_read_reclaim_bytes(self):
        # A 100-page block rewritten every 1e6 page reads: each byte read
        # causes 1e-4 bytes of reclaim writes.
        t = device_tier({"pages_per_block": 100}, read_reclaim_threshold=1e6)
        t.write("a", 1, now=0.0)
        self.assertAlmostEqual(t.read("a", now=10.0).reclaim_bytes, 64 * 1e-4)


class PresetTest(unittest.TestCase):
    def test_mbzuai_stack_and_scaling(self):
        from tokensim_hbf.backend import HBFBackend

        one = HBFBackend({"preset": "hbfsim_mbzuai"}).config
        self.assertEqual(one.capacity_bytes, 512 << 30)
        self.assertEqual(one.seq_read_bandwidth_bytes_per_s, 262e9)
        self.assertEqual(one.seq_write_bandwidth_bytes_per_s, 14e9)
        four = HBFBackend({"preset": "hbfsim_mbzuai", "stacks": 4}).config
        self.assertEqual(four.capacity_bytes, 4 * (512 << 30))
        self.assertEqual(four.seq_read_bandwidth_bytes_per_s, 4 * 262e9)
        self.assertEqual(four.read_latency_us, 4.0)

    def test_thermal_cap(self):
        from tokensim_hbf.backend import HBFBackend

        # 1 TB/s stack under a 20 W budget with 2 W idle at 8 pJ/bit reads:
        # 18 W / 64 pJ per byte = 281.25 GB/s.
        capped = HBFBackend(
            {"preset": "consensus_1tbps", "power_budget_w": 20.0, "thermal_cap": True}
        ).config
        self.assertAlmostEqual(capped.seq_read_bandwidth_bytes_per_s, 281.25e9)


class WeightTest(unittest.TestCase):
    """Weights in HBF: capacity moves to KV, time follows distinct experts."""

    @classmethod
    def setUpClass(cls):
        from pathlib import Path

        from TokenSim.hardware import HardwareContext

        root = Path(__file__).resolve().parents[1]
        cls.hardware = HardwareContext.load(root / "data")
        cls.dense = cls.hardware.models.resolve(
            str(root / "data/models/qwen3-32b.yaml")
        )
        cls.moe = cls.hardware.models.resolve(
            str(root / "data/models/qwen3-235b-a22b.yaml")
        )

    def cache(self, device, model, placement=None, ep=False):
        from TokenSim.config.cache_config import CacheConfig
        from TokenSim.config.parallel_config import ParallelConfig
        from TokenSim.moe.placement import build_expert_placement

        parallel = ParallelConfig(
            tensor_parallel_size=8,
            enable_expert_parallel=ep,
            expert_parallel_size=8 if ep else None,
        )
        experts = (
            build_expert_placement(model.moe, parallel, model.num_layers)
            if model.is_moe
            else None
        )
        return CacheConfig(
            16,
            self.hardware.device(device),
            model,
            parallel_config=parallel,
            expert_placement=experts,
            hbf_weights=placement,
        )

    def test_dense_capacity_moves_to_kv(self):
        from TokenSim.hbfplus.weights import HBFWeightPlacement

        base = self.cache("b200_sxm_4hbm", self.dense)
        placement = HBFWeightPlacement(fraction=1.0, read_bandwidth_bytes_per_s=1e12)
        moved = self.cache("b200_sxm_4hbm", self.dense, placement)
        # All FFN weights of Qwen3-32B on one TP8 rank:
        # 64 layers x 3 x 5120 x 25600 / 8 params x 2 bytes.
        ffn = 64 * 3 * 5120 * 25600 / 8 * 2
        self.assertAlmostEqual(moved.hbf_offloaded_weights.total_bytes, ffn)
        self.assertAlmostEqual(base.model_param_size - moved.model_param_size, ffn)
        self.assertGreater(moved.num_gpu_blocks, base.num_gpu_blocks)

    def test_moe_without_offload_does_not_fit_two_hbm_stacks(self):
        from TokenSim.errors import ConfigurationError
        from TokenSim.hbfplus.weights import HBFWeightPlacement

        # Qwen3-235B on 8 GPUs is about 59 GB of weights per GPU; two stacks
        # hold 48 GiB. Only moving experts to HBF makes it fit, and the
        # attention weights and KV cache must still fit in HBM.
        with self.assertRaises(ConfigurationError):
            self.cache("b200_sxm_2hbm", self.moe, ep=True)
        placement = HBFWeightPlacement(fraction=1.0, read_bandwidth_bytes_per_s=1e12)
        fits = self.cache("b200_sxm_2hbm", self.moe, placement, ep=True)
        self.assertGreater(fits.num_gpu_blocks * 16, 8192)

    def test_experts_counted_once_per_step(self):
        from TokenSim.hbfplus.weights import (
            HBFWeightPlacement,
            HBFWeightStreamingBackend,
        )

        placement = HBFWeightPlacement(fraction=1.0, read_bandwidth_bytes_per_s=1e12)
        cache = self.cache("b200_sxm_4hbm", self.moe, placement, ep=True)
        info = cache.hbf_offloaded_weights
        self.assertEqual(info.units_per_layer, 16)  # 128 experts / EP8, all in HBF
        backend = HBFWeightStreamingBackend(
            None,
            device=self.hardware.device("b200_sxm_4hbm"),
            model=self.moe,
            placement=placement,
            offloaded=info,
        )
        # One token picks 8 of 128 experts: 8 x 16/128 = 1.0 of the 16 local.
        # 16 tokens touch 1 - (1 - 1/16)^16 = 64.4% of local experts, not 100%.
        touched = lambda tokens: sum(
            1 - (1 - p) ** tokens for p in info.unit_probabilities
        )  # noqa: E731
        self.assertAlmostEqual(touched(1), 1.0)
        self.assertAlmostEqual(touched(16) / 16, 1 - (15 / 16) ** 16)
        self.assertGreater(backend.extra_seconds(16), backend.extra_seconds(1))


class BandwidthAndUnitsTest(unittest.TestCase):
    def test_binding_bound_is_reported(self):
        from tokensim_hbf.backend import HBFBackend

        mbzuai = HBFBackend({"preset": "hbfsim_mbzuai", "stacks": 4}).config
        # read: array 4 x 262 GB/s < power 4 x 281.25 GB/s < link 4 x 1.536 TB/s
        self.assertEqual(mbzuai.binding_bounds["read"]["binding"], "array")
        self.assertAlmostEqual(mbzuai.binding_bounds["read"]["power"], 4 * 281.25e9)
        self.assertAlmostEqual(mbzuai.binding_bounds["read"]["link"], 4 * 1.536e12)
        # write: array 14 GB/s < power 18 W / 1.2 nJ per byte = 15 GB/s
        self.assertEqual(mbzuai.binding_bounds["write"]["binding"], "array")
        fast = HBFBackend(
            {"preset": "consensus_1tbps", "stacks": 1, "power_budget_w": 20}
        ).config
        self.assertEqual(fast.binding_bounds["read"]["binding"], "power")

    def test_upstream_moe_distinct_expert_fix(self):
        from TokenSim.operator_data.workload import moe_work

        # 16 tokens, top-8 of 128 experts, EP8: 16 local experts, each touched
        # with probability 1 - (15/16)^16 = 0.644, so about 10.3 are read.
        work = moe_work(16, 4096, 1536, 8, 128, 1, 8, "bf16")
        self.assertAlmostEqual(
            work.details["active_local_experts"], 16 * (1 - (15 / 16) ** 16)
        )


class EPLBTest(unittest.TestCase):
    def test_eplb_balances_zipf_load(self):
        from TokenSim.hbfplus.moe import eplb_rank_to_experts, routing_weights
        from TokenSim.moe.config import RoutingConfig

        weights = routing_weights(RoutingConfig(distribution="zipf", zipf_s=1.0), 16)
        mapping = eplb_rank_to_experts(weights, 4, 4)
        self.assertEqual(
            sorted({e for es in mapping.values() for e in es}), list(range(16))
        )
        copies = {}
        for experts in mapping.values():
            for e in experts:
                copies[e] = copies.get(e, 0) + 1
        loads = [
            sum(weights[e] / copies[e] for e in experts) for experts in mapping.values()
        ]
        linear = [sum(weights[4 * r : 4 * r + 4]) for r in range(4)]
        self.assertLess(max(loads), max(linear))
        self.assertEqual([len(v) for v in mapping.values()], [5, 5, 5, 5])

    def test_expected_histogram_sums(self):
        from TokenSim.hbfplus.moe import expected_histogram

        self.assertEqual(sum(expected_histogram([0.5, 0.3, 0.2], 7).values()), 7)


if __name__ == "__main__":
    unittest.main()
