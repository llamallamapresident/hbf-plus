"""Known-answer tests for the hbf-plus device model and KV write path.

DeviceModelTest drives the offload tier directly (TokenSim/mooncake/ssd.py).
The other tests drive MooncakeStoreConnector through one scheduler step
(TokenSim/kv_transfer/connectors/block_store/core.py). Each case is small
enough to check by hand.
"""

import random
import unittest
from types import SimpleNamespace

from TokenSim.block.prefix_cache import build_prefix_keys
from TokenSim.config.kv_transfer_config import KVTransferConfig
from TokenSim.kv_transfer.connectors.factory import KVConnectorFactory
from TokenSim.llm.llm_request import Request
from TokenSim.mooncake import Segment
from TokenSim.mooncake.config import parse_mooncake_config
from TokenSim.mooncake.store import MooncakeStore

# A 64 B/s device with 1 s fixed read and write latencies: one 64 B block
# takes 1 s of latency plus 1 s of transfer.
SLOW_MEDIA = {
    "capacity_bytes": 64 * 64,
    "seq_read_bandwidth_bytes_per_s": 64,
    "seq_write_bandwidth_bytes_per_s": 64,
    "random_4k_read_bandwidth_bytes_per_s": 64,
    "random_4k_write_bandwidth_bytes_per_s": 64,
    "read_latency_us": 1e6,
    "write_latency_us": 1e6,
}


def device_tier(media=None, **options):
    """An offload tier of 64 B blocks on SLOW_MEDIA with a shared media queue."""
    config = parse_mooncake_config(
        {
            "memory_capacity_blocks": 1,
            "media_queue": "shared",
            "offload": {
                "backend": "tokensim_hbf:HBFBackend",
                "name": "hbf",
                "config": {**SLOW_MEDIA, **(media or {})},
            },
            **options,
        }
    )
    return MooncakeStore(config, block_bytes=64).offload


class DeviceModelTest(unittest.TestCase):
    def test_queue_depth_overlaps_fixed_latency(self):
        # Two 1-block reads at t=100, each 1 s fixed + 1 s transfer. In turn
        # the second takes 2 s queued + 2 s. With 32 outstanding both fixed
        # latencies run from 100 to 101, the first transfer from 101 to 102
        # and the second from 102 to 103.
        for depth, expected in ((1, 4.0), (32, 3.0)):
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

    def test_batch_waits_for_program_once(self):
        # Programs of 1.5 s fixed + 1 s transfer, four issued at 10 s, keep
        # the program lane busy until 20 s. A batch of three reads at 10.5 s
        # waits once for the program in service (until 11 s), then its three
        # 1 s transfers run back to back and the last ends at 15 s.
        t = device_tier(
            {"write_latency_us": 1.5e6}, media_rw="read_priority", batch_io=True
        )
        for name in "abc":
            t.write(name, 1, now=0.0)
        for i in range(4):
            t.write(f"new{i}", 1, now=10.0)
        with t.batch():
            ops = [t.read(name, now=10.5) for name in "abc"]
        self.assertAlmostEqual(ops[0].queue_wait, 0.5)
        self.assertAlmostEqual(ops[-1].latency, 4.5)

    GEOMETRY = {
        "capacity_bytes": 12 * 64,
        "planes": 2,
        "pages_per_block": 1,
        "page_bytes": 64,
    }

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
        t = device_tier(
            geometry, gc_mode="copy", gc_reserve=0.0, offload_eviction_policy="fifo"
        )
        copied = sum(t.write(f"k{i}", 1, now=float(i)).gc_copied for i in range(40))
        self.assertEqual(copied, 0)

    def test_multi_block_keys_terminate(self):
        # 5-block units and keys of 2, 3 and 1 blocks strand unit tails, and
        # this access pattern reaches a reclaim pass that gains no space.
        # Without the fallback to dropping, reclaim then loops forever.
        geometry = {**self.GEOMETRY, "capacity_bytes": 30 * 64, "planes": 5}
        t = device_tier(geometry, gc_mode="copy", gc_reserve=0.0)
        rng = random.Random(8)
        for i in range(100):
            t.write(f"k{i}", (2, 3, 1)[i % 3], now=float(i))
            t.read(f"k{rng.randrange(i + 1)}", now=i + 0.5)
        self.assertLessEqual(t.used_blocks, t.logical_capacity)

    def test_read_reclaim_bytes(self):
        # A 100-page block rewritten every 1e6 page reads: each byte read
        # causes 1e-4 bytes of reclaim writes.
        t = device_tier({"pages_per_block": 100}, read_reclaim_threshold=1e6)
        t.write("a", 1, now=0.0)
        self.assertAlmostEqual(t.read("a", now=10.0).reclaim_bytes, 64 * 1e-4)


# 64 B blocks: 16 tokens of 4 bytes each.
CACHE = SimpleNamespace(block_size=16, size_per_token=4, model="test", rank_info=None)
# A host PCIe link with 1 s latency at 16 B/s: a 64 B block takes 4 s of bytes.
HOST_LINK = SimpleNamespace(latency_us=1e6, bandwidth_per_direction_bytes_per_s=16)


def connector(role=None, host_link=None, **options):
    """A store connector whose flash tier is SLOW_MEDIA.

    The host-memory tier holds no blocks, so every put writes flash. The
    store transfer has no fixed latency and near-infinite bandwidth unless
    an option sets them, so only the media and the host link take time.
    """
    extra = {
        "mode": "standalone-store",
        "memory_capacity_blocks": 0,
        "fixed_latency_us": 0,
        "bandwidth_bytes_per_s": 64e15,
        "offload": {
            "backend": "tokensim_hbf:HBFBackend",
            "name": "hbf",
            "config": SLOW_MEDIA,
        },
        **options,
    }
    c = KVConnectorFactory.create_connector(
        KVTransferConfig(
            kv_connector="MooncakeStoreConnector",
            kv_role=role,
            kv_connector_extra_config=extra,
        ),
        CACHE,
    )
    if host_link is not None:
        # What bind_runtime takes from the worker's hardware links.
        c._storage.host_link = host_link
        c._storage.network_link = SimpleNamespace(
            bandwidth_per_direction_bytes_per_s=64e15
        )
    return c


def request(request_id, hash_ids):
    """A request with one 16-token block per hash id and its GPU cache keys."""
    r = Request(request_id, 16 * len(hash_ids), 2, 16, hash_ids=list(hash_ids))
    r.input_cache_keys = build_prefix_keys(
        hash_ids, "test", cache_salt=r.cache_salt, reuse_group=r.reuse_group
    )
    return r


def step(c, requests):
    """Plan one scheduler step for ``requests`` and bind it to the connector."""
    meta = c.build_connector_meta(SimpleNamespace(running=requests, preempted=[]))
    c.bind_connector_metadata(meta)
    return meta


class AccessPathTest(unittest.TestCase):
    def test_offload_path_prices_each_path(self):
        # A 64 B store transfer: 1 s fixed (x1.5 across nodes) plus 1 s at
        # 64 B/s. The host link adds 1 s plus 4 s of bytes.
        cases = {
            # (path, offload traffic): (plan latency, host-link byte time)
            ("store", True): (1.5 + 1 + 1 + 4, 0.0),
            ("local", True): (1.0, 4.0),  # the bytes overlap the media instead
            ("local", False): (1 + 4, 0.0),
            ("package", True): (0.5, 0.0),  # the package link's latency only
            ("package", False): (1 + 4, 0.0),
        }
        for (path, offload), (latency, link) in cases.items():
            c = connector(
                host_link=HOST_LINK,
                offload_path=path,
                package_link_latency_us=5e5,
                fixed_latency_us=1e6,
                bandwidth_bytes_per_s=64,
            )
            c.network_link.bandwidth_per_direction_bytes_per_s = 64
            transfer = c.transfer_engine.create_transfer(
                source_segment=Segment(name="worker-0", tier="vram"),
                target_segment=Segment(name="store-memory", tier="dram"),
                blocks=1,
                bytes_=64,
                kind="store",
                topology="cross_node",
            )
            with self.subTest(path=path, offload=offload):
                self.assertAlmostEqual(c._link_seconds(transfer, offload=offload), link)
                self.assertAlmostEqual(
                    c._transfer_latency(transfer, offload=offload), latency
                )

    def test_local_path_overlaps_link_bytes_with_media(self):
        # One flash block: 2 s of media. The store path pays the host link's
        # 1 + 4 s and then the media. The local path pays the link latency,
        # then the longer of the 4 s of link bytes and the 2 s of media.
        for path, expected in (("store", 7.0), ("local", 5.0)):
            c = connector("kv_consumer", host_link=HOST_LINK, offload_path=path)
            r = request(1, [1, 2])
            c.service.store.put(c._keys_for_request(r)[:1], now=0.0)
            c.set_simulation_time(100.0)
            c.update_state_after_alloc(r, [], c.get_num_new_matched_tokens(r, 0))
            step(c, [r])
            with self.subTest(path=path):
                self.assertAlmostEqual(c.start_load_kv(), expected)


class OverlapLoadsTest(unittest.TestCase):
    def load_step(self, **options):
        """Step latency of two requests that each load one 2 s flash block."""
        c = connector("kv_consumer", **options)
        requests = [request(i, [10 * i, 10 * i + 1]) for i in (1, 2)]
        for r in requests:
            c.service.store.put(c._keys_for_request(r)[:1], now=0.0)
        c.set_simulation_time(100.0)
        for r in requests:
            c.update_state_after_alloc(r, [], c.get_num_new_matched_tokens(r, 0))
        self.assertEqual(len(step(c, requests).loads), 2)
        return c.start_load_kv()

    def test_loads_in_turn_or_together(self):
        # In turn: 2 + 2 s. Together: the slower of the two. A shared media
        # queue still serializes them, and 32 outstanding I/Os overlap only
        # the fixed latency (1 s), not the transfers.
        together = {"overlap_loads": True}
        queued = {**together, "media_queue": "shared"}
        cases = (
            ({}, 4.0),
            (together, 2.0),
            (queued, 4.0),
            ({**queued, "media_queue_depth": 32}, 3.0),
        )
        for options, expected in cases:
            with self.subTest(**options):
                self.assertAlmostEqual(self.load_step(**options), expected)


class WritePathTest(unittest.TestCase):
    def test_save_async_moves_the_write_off_the_step(self):
        # Two blocks written in turn at 2 s each: the step waits 4 s, or
        # nothing with save_async. Either way a block becomes readable only
        # when its write completes (at 102 s and 104 s).
        for save_async, wait in ((False, 4.0), (True, 0.0)):
            c = connector(save_async=save_async)
            r = request(1, [1, 2])
            r.scheduled_tokens = 32
            c.set_simulation_time(100.0)
            self.assertEqual(sum(plan.blocks for plan in step(c, [r]).saves), 2)
            with self.subTest(save_async=save_async):
                self.assertAlmostEqual(c.wait_for_save(), wait)
                self.assertAlmostEqual(
                    c.mooncake_stats.save_seconds_off_critical_path,
                    4.0 - wait,
                )
                keys = c._keys_for_request(r)
                store = c.service.store
                self.assertEqual(store.lookup(keys, now=103.0).hit_blocks, 1)
                self.assertEqual(store.lookup(keys, now=104.0).hit_blocks, 2)

    def test_write_back_writes_evicted_blocks_with_enough_hits(self):
        # Write-back saves nothing at prefill. The GPU cache then evicts the
        # shared first block (hit once, by the second request) and each
        # request's second block (never hit). Written blocks take 2 s each,
        # in turn.
        for min_hits, written in ((0, 3), (1, 1)):
            c = connector(write_policy="write_back", write_back_min_hits=min_hits)
            gpu_cache = SimpleNamespace()
            c.attach_kv_cache_manager(gpu_cache)
            first, second = request(1, [1, 2]), request(2, [1, 3])
            c.get_num_new_matched_tokens(first, 0)
            c.get_num_new_matched_tokens(second, 16)  # the GPU holds block 1
            first.scheduled_tokens = second.scheduled_tokens = 32
            self.assertEqual(step(c, [first, second]).saves, [])
            for gpu_key in (*first.input_cache_keys, second.input_cache_keys[1]):
                gpu_cache.on_evict(gpu_key)
            with self.subTest(write_back_min_hits=min_hits):
                self.assertAlmostEqual(c.wait_for_save(), 2.0 * written)
                path = c.mooncake_stats.as_dict()["hbfplus_write_path"]
                self.assertEqual(path["write_back_offered_blocks"], 3)
                self.assertEqual(path["write_back_skipped_cold_blocks"], 3 - written)
                self.assertEqual(path["write_back_written_blocks"], written)


if __name__ == "__main__":
    unittest.main()
