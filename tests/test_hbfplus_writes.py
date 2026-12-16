"""Known answers for the asynchronous write buffer and weights in HBF stacks.

The flash tier is SLOW_MEDIA from test_hbfplus_device.py: one 64 B block
takes 1 s of latency plus 1 s of transfer to read or write.
"""

import unittest
from types import SimpleNamespace

from TokenSim.config.kv_transfer_config import KVTransferConfig
from TokenSim.errors import ConfigurationError
from TokenSim.hbfplus.shared_stacks import KVTierReadLane, store_config_with_weights
from TokenSim.hbfplus.weights import (
    HBFWeightPlacement,
    HBFWeightStreamingBackend,
    OffloadedWeights,
)
from TokenSim.hbfplus.write_buffer import AsyncWriteBuffer
from TokenSim.kv_transfer.connectors.factory import KVConnectorFactory
from TokenSim.mooncake.config import parse_mooncake_config
from TokenSim.mooncake.metrics import MooncakeStats
from TokenSim.storage import BackendSpec, StorageBackendFactory

from tests.test_hbfplus_device import CACHE, SLOW_MEDIA, connector, request, step


class AsyncWriteBufferTest(unittest.TestCase):
    def test_unbounded_never_waits_and_tracks_the_peak(self):
        buffer = AsyncWriteBuffer(None)
        for now in (0.0, 0.5, 1.0):
            self.assertEqual(buffer.admit(now, [(10.0, 100)]), now)
        self.assertEqual(buffer.bytes_in_flight, 300)
        self.assertEqual(buffer.admit(20.0, [(21.0, 50)]), 20.0)
        self.assertEqual((buffer.bytes_in_flight, buffer.peak_bytes), (50, 300))

    def test_zero_waits_for_every_write(self):
        buffer = AsyncWriteBuffer(0)
        self.assertEqual(buffer.admit(0.0, [(1.0, 50), (2.0, 50)]), 2.0)
        self.assertEqual(buffer.admit(2.0, [(4.0, 100)]), 4.0)
        self.assertEqual(buffer.peak_bytes, 0)

    def test_bound_waits_for_the_oldest_blocks_only(self):
        # 250 B of room: the third 100 B write must wait for the first.
        buffer = AsyncWriteBuffer(250)
        self.assertEqual(buffer.admit(0.0, [(2.0, 100)]), 0.0)
        self.assertEqual(buffer.admit(0.0, [(4.0, 100)]), 0.0)
        self.assertEqual(buffer.admit(1.0, [(6.0, 100)]), 2.0)
        self.assertEqual(buffer.bytes_in_flight, 200)
        # A 400 B write of four blocks waits until all but 250 B are written.
        blocks = [(11.0, 100), (12.0, 100), (13.0, 100), (14.0, 100)]
        self.assertEqual(buffer.admit(10.0, blocks), 12.0)

    def test_finished_writes_free_their_bytes(self):
        buffer = AsyncWriteBuffer(100)
        buffer.admit(0.0, [(1.0, 100)])
        self.assertEqual(buffer.admit(1.0, [(3.0, 100)]), 1.0)
        self.assertEqual(buffer.admit(0.5, [(9.0, 0), (0.2, 100)]), 0.5)


def run_saves(times, **options):
    """Waits of single-block saves made at ``times``, and the connector."""
    c = connector(save_async=True, media_queue="shared", **options)
    waits = []
    for i, now in enumerate(times):
        r = request(i, [100 + i])
        r.scheduled_tokens = 16
        c.set_simulation_time(now)
        step(c, [r])
        waits.append(c.wait_for_save())
    return waits, c


def save_step(requests, **options):
    """Wait of one step that saves two blocks for each request."""
    c = connector(**options)
    rs = [request(i, [10 * i, 10 * i + 1]) for i in range(requests)]
    for r in rs:
        r.scheduled_tokens = 32
    c.set_simulation_time(100.0)
    step(c, rs)
    wait = c.wait_for_save()
    keys = [key for r in rs for key in c._keys_for_request(r)]
    ready = [c.service.store.objects[key.to_string()].ready_at for key in keys]
    return wait, ready, c


class WriteBufferConnectorTest(unittest.TestCase):
    def test_unbounded_buffer_keeps_the_old_timing(self):
        # Unset and None are the same: the step never waits, and blocks still
        # become readable when their writes complete.
        for options in ({}, {"async_write_buffer_bytes": None}):
            wait, ready, c = save_step(2, save_async=True, **options)
            with self.subTest(**options):
                self.assertEqual(wait, 0.0)
                self.assertEqual(ready, [102.0, 104.0, 102.0, 104.0])
                path = c.mooncake_stats.as_dict()["hbfplus_write_path"]
                self.assertAlmostEqual(path["save_seconds_off_critical_path"], 8.0)
                self.assertEqual(path["write_buffer_wait_seconds"], 0.0)
                self.assertEqual(path["write_buffer_waits"], 0)
                self.assertEqual(path["async_write_peak_bytes"], 256)

    def test_zero_buffer_behaves_like_blocking_saves(self):
        # In turn or together, with or without a media queue, a buffer of 0
        # makes each save wait as long as a blocking save does.
        for overlap in (False, True):
            for queue in ("none", "shared"):
                options = {"overlap_loads": overlap, "media_queue": queue}
                blocking = save_step(2, **options)
                bounded = save_step(
                    2, save_async=True, async_write_buffer_bytes=0, **options
                )
                with self.subTest(**options):
                    self.assertAlmostEqual(bounded[0], blocking[0])
                    self.assertEqual(bounded[1], blocking[1])
                    stats = bounded[2].mooncake_stats
                    self.assertAlmostEqual(stats.save_seconds_off_critical_path, 0.0)
                    self.assertAlmostEqual(stats.write_buffer_wait_seconds, bounded[0])

    def test_bound_stalls_only_bursts(self):
        # Room for two 64 B blocks. Writes queue on the medium for 2 s each
        # and complete at 102, 104 and 106 s. The third arrives at 101 s with
        # two writes in flight and waits for the first (1 s). The fourth comes
        # after the burst has drained.
        waits, c = run_saves([100.0, 100.5, 101.0, 120.0], async_write_buffer_bytes=128)
        for wait, expected in zip(waits, (0.0, 0.0, 1.0, 0.0)):
            self.assertAlmostEqual(wait, expected)
        path = c.mooncake_stats.as_dict()["hbfplus_write_path"]
        self.assertAlmostEqual(path["write_buffer_wait_seconds"], 1.0)
        self.assertEqual(path["write_buffer_waits"], 1)
        self.assertEqual(path["async_write_peak_bytes"], 128)
        # Unbounded, the same writes never wait and peak at three blocks.
        waits, c = run_saves([100.0, 100.5, 101.0, 120.0])
        self.assertEqual(waits, [0.0] * 4)
        self.assertEqual(c.mooncake_stats.async_write_peak_bytes, 192)

    def test_write_larger_than_the_bound_waits_for_its_excess(self):
        # Two blocks written in turn are readable at 102 and 104 s. Room for
        # one block: the step waits for the first (2 s), not the whole write.
        for bound, wait in ((64, 2.0), (0, 4.0), (128, 0.0)):
            got = save_step(
                1, save_async=True, media_queue="shared", async_write_buffer_bytes=bound
            )[0]
            with self.subTest(bound=bound):
                self.assertAlmostEqual(got, wait)

    def test_write_back_demotions_use_the_buffer(self):
        # Three evicted blocks at 2 s each: 6 s blocking, 6 s with a buffer
        # of 0, and nothing with an unbounded buffer.
        cases = (
            ({}, 6.0),
            ({"save_async": True, "async_write_buffer_bytes": 0}, 6.0),
            ({"save_async": True}, 0.0),
        )
        for options, expected in cases:
            c = connector(write_policy="write_back", **options)
            gpu_cache = SimpleNamespace()
            c.attach_kv_cache_manager(gpu_cache)
            first, second = request(1, [1, 2]), request(2, [1, 3])
            c.get_num_new_matched_tokens(first, 0)
            c.get_num_new_matched_tokens(second, 16)
            first.scheduled_tokens = second.scheduled_tokens = 32
            c.set_simulation_time(100.0)
            step(c, [first, second])
            for gpu_key in (*first.input_cache_keys, second.input_cache_keys[1]):
                gpu_cache.on_evict(gpu_key)
            with self.subTest(**options):
                self.assertAlmostEqual(c.wait_for_save(), expected)

    def test_option_validation(self):
        bad = (
            {"save_async": True, "async_write_buffer_bytes": -1},
            {"save_async": True, "async_write_buffer_bytes": True},
            {"save_async": True, "async_write_buffer_bytes": 1.5},
            {"async_write_buffer_bytes": 64},  # needs save_async
        )
        for options in bad:
            with self.subTest(**options), self.assertRaises(ConfigurationError):
                parse_mooncake_config(options)
        parse_mooncake_config({"save_async": True, "async_write_buffer_bytes": 0})

    def test_peak_aggregates_as_a_maximum(self):
        left = MooncakeStats(async_write_peak_bytes=5, write_buffer_waits=1)
        total = left.aggregate(MooncakeStats(async_write_peak_bytes=3))
        self.assertEqual(total.async_write_peak_bytes, 5)
        self.assertEqual(total.write_buffer_waits, 1)


# A device with 1,000 B/s of HBM at 50% efficiency and compute too fast to
# matter. Two layers each keep a 100 B dense FFN in HBF read at 100 B/s.
DEVICE = SimpleNamespace(
    analytical={"memory_efficiency": 0.5},
    memory_bandwidth_bytes_per_s=SimpleNamespace(value=1000.0),
    peak_compute_for=lambda dtype: SimpleNamespace(value=1e30),
)
MODEL = SimpleNamespace(dtype="bf16")


def weights(share_stacks=False):
    return OffloadedWeights(
        kind="dense_ffn",
        layers=2,
        bytes_per_unit=100.0,
        params_per_unit=1.0,
        units_per_layer=1.0,
        share_stacks=share_stacks,
    )


def streaming(base=None, **options):
    placement = HBFWeightPlacement(
        fraction=1.0, read_bandwidth_bytes_per_s=100.0, **options
    )
    return HBFWeightStreamingBackend(
        base,
        device=DEVICE,
        model=MODEL,
        placement=placement,
        offloaded=weights(placement.share_stacks),
    )


class WeightsShareStacksTest(unittest.TestCase):
    def test_derate_applies_memory_efficiency_to_hbf(self):
        # HBM reads a layer in 100 / (1000 x 0.5) = 0.2 s. HBF reads it in
        # 1 s at its peak, or 2 s derated: 2 x (1 - 0.2) or 2 x (2 - 0.2).
        for derate, extra, reads in ((False, 1.6, 2.0), (True, 3.6, 4.0)):
            backend = streaming(derate=derate)
            with self.subTest(derate=derate):
                self.assertAlmostEqual(backend.extra_seconds(1), extra)
                self.assertAlmostEqual(backend.step_cost(1)[1], reads)

    def test_placement_options(self):
        placement = HBFWeightPlacement.from_value(
            {
                "fraction": 0.5,
                "read_bandwidth_bytes_per_s": 1.0,
                "derate": True,
                "share_stacks": True,
            }
        )
        self.assertTrue(placement.derate and placement.share_stacks)
        default = HBFWeightPlacement.from_value(
            {"fraction": 0.5, "read_bandwidth_bytes_per_s": 1.0}
        )
        self.assertFalse(default.derate or default.share_stacks)
        for name in ("derate", "share_stacks"):
            with self.subTest(name=name), self.assertRaises(ConfigurationError):
                HBFWeightPlacement.from_value(
                    {"fraction": 0.5, "read_bandwidth_bytes_per_s": 1.0, name: 1}
                )

    def test_step_adds_the_lane_wait(self):
        base = SimpleNamespace(
            estimate_step_latency=lambda requests: 10.0, describe=lambda: {}
        )
        charged = []

        class Lane:
            def charge(self, seconds, fixed):
                charged.append((seconds, fixed))
                return 0.25

        requests = [SimpleNamespace(step_tokens=1)]
        plain = streaming(base)
        self.assertAlmostEqual(plain.estimate_step_latency(requests), 11.6)
        shared = streaming(base, share_stacks=True)
        shared.lane = Lane()
        self.assertAlmostEqual(shared.estimate_step_latency(requests), 11.85)
        self.assertEqual(charged, [(2.0, 4e-6)])
        self.assertAlmostEqual(shared.lane_wait_seconds, 0.25)
        info = shared.describe()["hbf_weights"]
        self.assertEqual(info["kv_tier_reserved_bytes"], 200.0)
        self.assertAlmostEqual(info["lane_wait_seconds"], 0.25)

    def test_weight_reads_and_kv_reads_share_the_read_lane(self):
        # A KV read holds the lane from 100 to 102 s. Weight reads of 3 s
        # that start at 101 s wait 1 s and hold it until 105 s, so a KV read
        # at 103 s waits 2 s behind them. Later, an idle lane adds nothing.
        c = connector(media_queue="shared")
        tier = c.service.store.offload
        tier.write("kv", 1, now=0.0)
        env = SimpleNamespace(now=101.0)
        lane = KVTierReadLane(env, c)
        self.assertAlmostEqual(tier.read("kv", now=100.0).latency, 2.0)
        self.assertAlmostEqual(lane.charge(3.0), 1.0)
        read = tier.read("kv", now=103.0)
        self.assertAlmostEqual((read.latency, read.queue_wait), (4.0, 2.0))
        env.now = 200.0
        self.assertEqual(lane.charge(3.0), 0.0)

    def test_weights_read_every_plane_of_a_plane_model(self):
        # A lane model that books planes gets the weights as one striped read.
        calls = []

        class Planes:
            def _queued(self, op, cost, issue_at, channel, planes=None):
                calls.append(("planes", planes))
                return cost[0] + cost[1], 0.5

        class Lanes:  # a tier without planes ignores the argument, as OffloadTier does
            def _queued(self, op, cost, issue_at, channel, planes=None):
                calls.append(("lanes", planes))
                return cost[0] + cost[1], 0.25

        for tier, wait in ((Planes(), 0.5), (Lanes(), 0.25)):
            c = SimpleNamespace(
                service=SimpleNamespace(store=SimpleNamespace(offload=tier)),
                config=SimpleNamespace(kv_rank=0),
            )
            lane = KVTierReadLane(SimpleNamespace(now=1.0), c)
            self.assertEqual(lane.charge(2.0, 0.1), wait)
        self.assertEqual(calls, [("planes", "all"), ("lanes", "all")])

    def test_lane_needs_an_offload_tier(self):
        c = connector()
        c.service.store.offload = None
        with self.assertRaises(ConfigurationError):
            KVTierReadLane(SimpleNamespace(now=0.0), c)


def weights_connector(offloaded, **options):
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
    cache = SimpleNamespace(**vars(CACHE), hbf_offloaded_weights=offloaded)
    return KVConnectorFactory.create_connector(
        KVTransferConfig(
            kv_connector="MooncakeStoreConnector", kv_connector_extra_config=extra
        ),
        cache,
    )


class WeightsCapacityTest(unittest.TestCase):
    def test_weights_take_the_tier_capacity(self):
        # 4,096 B of flash in 64 B blocks; 1,280 B of weights leave 44 blocks.
        held = SimpleNamespace(share_stacks=True, total_bytes=1280.0)
        apart = SimpleNamespace(share_stacks=False, total_bytes=1280.0)
        for offloaded, blocks in ((None, 64), (apart, 64), (held, 44)):
            tier = weights_connector(offloaded).service.store.offload
            with self.subTest(offloaded=offloaded):
                self.assertEqual(tier.capacity_blocks, blocks)
                self.assertEqual(
                    tier.describe()["profile"].get("reserved_bytes", 0),
                    4096 - 64 * blocks,
                )

    def test_reservation_errors(self):
        held = SimpleNamespace(share_stacks=True, total_bytes=4096.0)
        with self.assertRaises(ConfigurationError):
            weights_connector(held)  # nothing left for KV
        with self.assertRaises(ConfigurationError):
            store_config_with_weights({"mode": "embedded"}, held)  # no tier
        with self.assertRaises(ConfigurationError):
            BackendSpec(backend="ssd", reserved_bytes=-1)

    def test_reserved_backend_keeps_the_device_timing(self):
        from TokenSim.storage import IORequest

        spec = {"backend": "tokensim_hbf:HBFBackend", "config": SLOW_MEDIA}
        plain = StorageBackendFactory.create(BackendSpec(**spec))
        reserved = StorageBackendFactory.create(
            BackendSpec(**spec, reserved_bytes=1024)
        )
        self.assertEqual(reserved.capacity_bytes, plain.capacity_bytes - 1024)
        request_ = IORequest("read", 64)
        self.assertEqual(reserved.estimate_io(request_), plain.estimate_io(request_))
        spec_with_object = store_config_with_weights(
            {"offload": BackendSpec(**spec)},
            SimpleNamespace(share_stacks=True, total_bytes=64.0),
        )
        self.assertEqual(spec_with_object["offload"].reserved_bytes, 64)


if __name__ == "__main__":
    unittest.main()
