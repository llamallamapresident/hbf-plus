"""Known-answer tests for the hbf-plus flash timing after HBFSim and HBF-EventLab.

The tier tests drive the offload tier directly (TokenSim/mooncake/ssd.py,
flash_planes.py and flash_log.py) on a slow device whose times are easy to
add by hand. A 64 B key takes 1 s of fixed read latency, 10 s of program
latency and 1 s of transfer each way.
"""

import random
import unittest

from TokenSim.errors import ConfigurationError
from TokenSim.mooncake.config import MooncakeConfig, parse_mooncake_config
from TokenSim.mooncake.store import MooncakeStore
from tokensim_hbf.backend import HBFBackend
from tokensim_hbf.presets import PRESETS
from TokenSim.storage import IORequest

GIB = 1 << 30

# Four planes of 2-page erase blocks and 64 B pages, so one 64 B key is one
# page and consecutive keys take planes 0, 1, 2, 3, 0, ...
PLANE_MEDIA = {
    "capacity_bytes": 64 * 4 * 2 * 8,
    "seq_read_bandwidth_bytes_per_s": 64,
    "seq_write_bandwidth_bytes_per_s": 64,
    "random_4k_read_bandwidth_bytes_per_s": 64,
    "random_4k_write_bandwidth_bytes_per_s": 64,
    "read_latency_us": 1e6,
    "write_latency_us": 10e6,
    "planes": 4,
    "pages_per_block": 2,
    "page_bytes": 64,
    "erase_latency_us": 5e6,
}


def flash_tier(media=None, block_bytes=64, base=PLANE_MEDIA, **options):
    """An offload tier of PLANE_MEDIA with a shared media queue."""
    config = parse_mooncake_config(
        {
            "memory_capacity_blocks": 1,
            "media_queue": "shared",
            "offload": {
                "backend": "tokensim_hbf:HBFBackend",
                "name": "hbf",
                "config": {**base, **(media or {})},
            },
            **options,
        }
    )
    return MooncakeStore(config, block_bytes=block_bytes).offload


def hbfsim_tier(**options):
    """Rank 0's share of 4H+4F, four HBFSim stacks, with 512 KiB keys."""
    stacks = {"preset": "hbfsim_mbzuai", "stacks": 4}
    return flash_tier(block_bytes=512 * 1024, base=stacks, **options)


class PlaneQueueTest(unittest.TestCase):
    def booked(self, rw):
        # Writes run back to back on the program lane, 11 s each (10 s
        # program + 1 s transfer), and each program holds its plane for the
        # last 10 s. a, b, x and y fill planes 0-3 by 44 s. From 100 s, c, d,
        # e, f and g take planes 0, 1, 2, 3 and 0: plane 0 is booked over
        # 101-111 s (c) and 145-155 s (g), plane 1 over 112-122 s (d).
        t = flash_tier(media_rw=rw)
        for name in "abxy":
            t.write(name, 1, now=0.0)
        for name in "cdefg":
            t.write(name, 1, now=100.0)
        return t

    def test_read_waits_for_every_program_on_its_plane(self):
        # A read of a (plane 0) at 105 s waits for c and g, until 155 s, then
        # takes 2 s. Read priority waits only for the rest of the program in
        # service on the tier's program lane, (155 - 105) mod 10 = 0 s.
        plane = self.booked("plane").read("a", now=105.0)
        self.assertAlmostEqual(plane.latency, 52.0)
        self.assertAlmostEqual(plane.queue_wait, 50.0)
        priority = self.booked("read_priority").read("a", now=105.0)
        self.assertAlmostEqual(priority.queue_wait, 0.0)

    def test_read_of_an_idle_plane_does_not_wait(self):
        # b (plane 1) at 150 s: d ended at 122 s, so the read takes 2 s even
        # though g still programs plane 0. Read priority makes it wait out
        # the program in service on the lane, (155 - 150) mod 10 = 5 s.
        plane = self.booked("plane").read("b", now=150.0)
        self.assertAlmostEqual(plane.queue_wait, 0.0)
        self.assertAlmostEqual(plane.latency, 2.0)
        priority = self.booked("read_priority").read("b", now=150.0)
        self.assertAlmostEqual(priority.queue_wait, 5.0)

    def test_waiting_read_does_not_hold_other_reads(self):
        # The read of a waits on plane 0 until 155 s; a read of b right after
        # it uses the read lane at once.
        t = self.booked("plane")
        t.read("a", now=105.0)
        self.assertAlmostEqual(t.read("b", now=150.0).latency, 2.0)

    def test_read_of_every_plane(self):
        # A read striped over every plane (weights held in HBF) waits for the
        # last booked program on any plane, g on plane 0 until 155 s, then
        # one more sense: 105 + 2 s on the lane, 155 + 1 s on the planes.
        t = self.booked("plane")
        latency, wait = t._queued("read", (1.0, 1.0), 105.0, None, "all")
        self.assertAlmostEqual(latency, 51.0)
        self.assertAlmostEqual(wait, 49.0)

    def test_keys_stripe_over_planes(self):
        # Each 64 B key is one page; a 256 B key covers all four planes.
        t = flash_tier(media_rw="plane")
        starts = []
        for name in "abcde":
            t.write(name, 1, now=0.0)
            starts.append(t._placement(name))
        self.assertEqual(starts, [(0, 1), (1, 1), (2, 1), (3, 1), (0, 1)])
        wide = flash_tier(block_bytes=256, media_rw="plane")
        wide.write("w", 1, now=0.0)
        self.assertEqual(wide._placement("w"), (0, 4))


class HBFSimScenarioTest(unittest.TestCase):
    """One HBFSim stack and 4 KiB keys, times worked out from HBFSim's code.

    HBFSim opens a page's 75 us program window about 0.36 us after issue and
    reads an idle plane in about 4.36 us (sense 4 us, ECC 0.25 us, transfers).
    The fork gives 75.29 us and 4.27 us: its lane model charges the program
    rate's 0.29 us transfer and the 262 GB/s read rate's 0.02 us.
    """

    def scenario(self):
        t = flash_tier(
            base={"preset": "hbfsim_mbzuai", "stacks": 1},
            block_bytes=4096,
            media_rw="plane",
            media_queue_depth=1024,
        )
        for i in range(256):
            t.write(f"k{i}", 1, now=0.5)  # one page on each of the 256 planes
        return t

    def test_read_behind_a_program_on_its_plane(self):
        # A program on plane 0 at 1 s; reads at 1 s + 10 us. HBFSim gives
        # 69.72 us on plane 0 and 4.36 us on plane 1.
        t = self.scenario()
        self.assertAlmostEqual(t.write("p", 1, now=1.0).latency * 1e6, 75.29, 2)
        same = t.read("k0", now=1.0 + 10e-6).latency * 1e6
        other = t.read("k1", now=1.0 + 10e-6).latency * 1e6
        self.assertAlmostEqual(same, 75.29 + 4.27 - 10, 1)
        # The second read's bytes follow the first one's on the read lane.
        self.assertAlmostEqual(other, 4.28, 2)

    def test_read_behind_two_programs_on_its_plane(self):
        # 257 programs at 1 s book plane 0 twice; HBFSim's read of plane 0 at
        # 1 s + 10 us ends after the second window, 144.72 us later.
        t = self.scenario()
        for i in range(257):
            t.write(f"p{i}", 1, now=1.0)
        self.assertAlmostEqual(t.read("k0", now=1.0 + 10e-6).latency * 1e6, 144.56, 1)

    def test_even_groups_book_like_single_planes(self):
        # Keys that cover a whole group keep one state for its planes; the
        # per-plane arrays give the same times.
        from TokenSim.mooncake.flash_planes import FlashPlanes

        fast = FlashPlanes(16, 4, 2, 64, 10.0, 5.0)
        slow = FlashPlanes(16, 4, 2, 64, 10.0, 5.0)
        for group in range(4):
            slow._split(group)
        rng = random.Random(5)
        now = 0.0
        for i in range(400):
            now += rng.random() * 4
            starts = fast.claim(i % 4, 8), slow.claim(i % 4, 8)
            done = now + 11 + rng.random()
            self.assertEqual(
                fast.program(starts[0], 8, now, done),
                slow.program(starts[1], 8, now, done),
            )
            self.assertEqual(fast.ready(starts[0], 8), slow.ready(starts[1], 8))
        self.assertEqual(fast.erases, slow.erases)


class EraseTest(unittest.TestCase):
    def test_block_erase_precedes_its_first_program(self):
        # Writes 20 s apart never queue. The first page of each plane's
        # 2-page block erases it for 5 s first, then programs for 10 s: 15 s
        # instead of 11 s. k4 is plane 0's second page (11 s), and j3 its
        # third, which opens the next block (15 s).
        t = flash_tier(media_erase=True)
        latencies = [t.write(f"k{i}", 1, now=20.0 * i).latency for i in range(5)]
        expected = [15.0, 15.0, 15.0, 15.0, 11.0]
        self.assertEqual([round(x, 6) for x in latencies], expected)
        self.assertEqual(t._planes.erases, 4)
        latencies = [t.write(f"j{i}", 1, now=200.0 + 20 * i).latency for i in range(4)]
        self.assertEqual([round(x, 6) for x in latencies], [11.0, 11.0, 11.0, 15.0])

    def test_read_waits_for_an_erase(self):
        # k8 is plane 0's third page and opens its second block: the erase
        # runs over 160-165 s and the program until 175 s. A read of k0
        # (plane 0) at 161 s waits until 175 s and takes 2 s more.
        t = flash_tier(media_erase=True, media_rw="plane")
        for i in range(9):
            t.write(f"k{i}", 1, now=20.0 * i)
        self.assertAlmostEqual(t.read("k0", now=161.0).latency, 16.0)

    def test_erase_needs_the_preset_time(self):
        # Without erase_latency_us the plane books no erase.
        t = flash_tier({"erase_latency_us": None}, media_erase=True)
        self.assertAlmostEqual(t.write("a", 1, now=0.0).latency, 11.0)


class QueueDepthTest(unittest.TestCase):
    def test_read_behind_program_pays_its_own_fixed_latency(self):
        # A 1 s program + 1 s transfer write at 10 s holds the program lane
        # until 12 s. A read at 10.5 s waits out the program in service until
        # 11 s, then needs its 1 s fixed latency and 1 s transfer: 13 s, also
        # with 32 outstanding I/Os (no overlap of the fixed latency with the wait,
        # which would end it at 12.5 s).
        for depth in (1, 32):
            t = flash_tier({"write_latency_us": 1e6}, media_rw="read_priority")
            t.config.media_queue_depth = depth
            t.write("old", 1, now=0.0)
            t.write("new", 1, now=10.0)
            op = t.read("old", now=10.5)
            with self.subTest(depth=depth):
                self.assertAlmostEqual(op.latency, 2.5)
                self.assertAlmostEqual(op.queue_wait, 0.5)

    def test_batched_read_behind_a_busy_plane(self):
        # The bookings of PlaneQueueTest. A batch reads b (plane 1, idle) at
        # 150 s in 2 s, then a at 152 s for the marginal 1 s transfer. a's
        # plane programs until 155 s, so a pays a full read after it: 157 s.
        t = flash_tier(media_rw="plane", batch_io=True)
        for name in "abxy":
            t.write(name, 1, now=0.0)
        for name in "cdefg":
            t.write(name, 1, now=100.0)
        with t.batch():
            first = t.read("b", now=150.0)
            second = t.read("a", now=152.0)
        self.assertAlmostEqual(first.latency, 2.0)
        self.assertAlmostEqual(second.latency, 5.0)
        self.assertAlmostEqual(second.queue_wait, 4.0)


class ReclaimTest(unittest.TestCase):
    GEOMETRY = {
        "capacity_bytes": 12 * 64,
        "planes": 2,
        "pages_per_block": 1,
        "page_bytes": 64,
        "read_latency_us": 5e6,
        "write_latency_us": 1e6,
    }

    def test_copy_reads_then_programs(self):
        # The test_erase_unit_reclaim scenario of test_hbfplus_device.py with
        # writes 10 s apart: i at 120 s reclaims the unit holding a and copies
        # a. The copy reads a over 120-126 s (5 s fixed + 1 s transfer), then
        # programs it over 126-128 s, after i's own write (120-122 s).
        t = flash_tier(self.GEOMETRY, gc_mode="copy", gc_reserve=0.0)
        for i, name in enumerate("abcdef"):
            t.write(name, 1, now=10.0 * i)
        for name in "ace":
            t.read(name, now=70.0)
        ops = [t.write(name, 1, now=100.0 + 10 * i) for i, name in enumerate("ghi")]
        self.assertEqual(sum(op.gc_copied for op in ops), 1)
        self.assertAlmostEqual(t._busy_until[("read", None)], 126.0)
        self.assertAlmostEqual(t._busy_until[("write", None)], 128.0)

    def test_hbfsim_unit_and_reserve(self):
        # 4 HBFSim stacks: 1,024 planes of 2,048 blocks of 1 MiB. A 512 KiB
        # key is 128 pages, so 8 groups of 128 planes; a unit is one block on
        # each plane of a group (128 MiB, 256 keys). Two blocks per plane of
        # reserve plus two working units leave 2,044 of 2,048 rows: 99.80%.
        block = hbfsim_tier(gc_mode="drop", gc_unit="block", gc_reserve_blocks=2)
        self.assertEqual(
            (block.groups, block.seg_blocks, block.seg_rows), (8, 256, 2048)
        )
        self.assertEqual(block.logical_capacity, 8 * 2044 * 256)
        # The stripe unit is one block on all 1,024 planes (1 GiB, 2,048 keys)
        # with 5% (103 units) of reserve: 94.87%.
        stripe = hbfsim_tier(gc_mode="drop")
        self.assertEqual((stripe.groups, stripe.seg_blocks), (1, 2048))
        self.assertEqual(stripe.logical_capacity, (2048 - 103 - 2) * 2048)
        reserved = hbfsim_tier(gc_mode="drop", gc_reserve_blocks=2)
        self.assertEqual(reserved.logical_capacity, (2048 - 4) * 2048)

    def test_block_units_take_keys_in_turn(self):
        # 2-page keys on 4 planes: 2 groups of 2 planes; a unit holds 2 keys.
        t = flash_tier(
            block_bytes=128, gc_mode="drop", gc_unit="block", gc_reserve_blocks=2
        )
        self.assertEqual((t.groups, t.seg_blocks, t.seg_rows), (2, 2, 8))
        self.assertEqual(t.logical_capacity, 2 * (8 - 2 - 2) * 2)
        for i in range(4):
            t.write(f"k{i}", 1, now=float(i))
        groups = [t._seg_of[f"k{i}"] // t.seg_rows for i in range(4)]
        self.assertEqual(groups, [0, 1, 0, 1])

    def test_block_units_fifo_needs_no_copies(self):
        t = flash_tier(
            block_bytes=128,
            gc_mode="copy",
            gc_unit="block",
            gc_reserve_blocks=1,
            offload_eviction_policy="fifo",
        )
        copied = sum(t.write(f"k{i}", 1, now=float(i)).gc_copied for i in range(80))
        self.assertEqual(copied, 0)

    def test_block_units_terminate_and_stay_within_capacity(self):
        t = flash_tier(
            block_bytes=128,
            gc_mode="copy",
            gc_unit="block",
            gc_reserve_blocks=1,
            media_rw="plane",
            media_erase=True,
        )
        rng = random.Random(3)
        for i in range(300):
            t.write(f"k{i}", 1, now=float(i))
            t.read(f"k{rng.randrange(i + 1)}", now=i + 0.5)
        self.assertLessEqual(t.used_blocks, t.logical_capacity)


class DeviceFieldTest(unittest.TestCase):
    def test_ecc_adds_to_every_read(self):
        # HBFSim's 4 us sense plus its 250 ns ECC decode; programs unchanged.
        backend = HBFBackend({"preset": "hbfsim_mbzuai", "stacks": 1})
        read = backend.estimate_io(IORequest("read", 4096)).service_seconds
        write = backend.estimate_io(IORequest("write", 4096)).service_seconds
        self.assertAlmostEqual(read, 4.25e-6 + 4096 / 262e9, places=15)
        self.assertAlmostEqual(write, 75e-6 + 4096 / 14e9, places=15)

    def test_command_credits_bound(self):
        # 4 stacks x 16 channels x 1,024 credits of one 4 KiB page: 256 MiB in
        # flight, far above what 4.25 us reads or 75 us programs need.
        pages = HBFBackend(
            {"preset": "hbfsim_mbzuai", "stacks": 4, "command_credits": 1024}
        ).config
        in_flight = 4 * 16 * 1024 * 4096
        self.assertAlmostEqual(
            pages.binding_bounds["read"]["credits"], in_flight / 4.25e-6
        )
        self.assertEqual(pages.binding_bounds["read"]["binding"], "array")
        # HBF-EventLab's 64 B commands hold 1 MiB per stack: reads at
        # 1 MiB / 4.25 us = 246.7 GB/s per stack, below the 262 GB/s array.
        fragments = HBFBackend(
            {
                "preset": "hbfsim_mbzuai",
                "stacks": 4,
                "command_credits": 1024,
                "command_bytes": 64,
            }
        ).config
        self.assertEqual(fragments.binding_bounds["read"]["binding"], "credits")
        self.assertAlmostEqual(
            fragments.seq_read_bandwidth_bytes_per_s, 4 * (1 << 20) / 4.25e-6
        )
        self.assertAlmostEqual(
            fragments.seq_write_bandwidth_bytes_per_s, 4 * (1 << 20) / 75e-6
        )

    def test_credits_need_channels(self):
        config = HBFBackend(
            {"preset": "hbf_sucks", "stacks": 1, "command_credits": 1024}
        ).config
        self.assertNotIn("credits", config.binding_bounds["read"])


class DefaultsTest(unittest.TestCase):
    def test_defaults_keep_tokensim_timing(self):
        config = MooncakeConfig()
        self.assertEqual(
            (config.media_rw, config.gc_unit, config.gc_reserve_blocks),
            ("split", "stripe", None),
        )
        self.assertFalse(config.media_erase)
        t = flash_tier()
        self.assertIsNone(t._planes)
        self.assertEqual(t.groups, 1)
        # Without a preset the plugin keeps TokenSim's HBF timing: no ECC
        # term and no credit bound.
        backend = HBFBackend({"capacity_bytes": GIB})
        read = backend.estimate_io(IORequest("read", 4096)).service_seconds
        self.assertAlmostEqual(read, 12e-6 + 4096 / (0.8 * 128 * GIB), places=15)
        self.assertNotIn("credits", backend.config.binding_bounds["read"])
        self.assertNotIn("ecc_decode_latency_us", PRESETS["hbf_sucks"])

    def test_invalid_options(self):
        for options in (
            {"gc_unit": "plane"},
            {"gc_reserve_blocks": 0},
            {"media_erase": 1},
            {"media_rw": "plane", "media_queue": "per_rank", "media_channels": 2},
        ):
            with self.subTest(options=options), self.assertRaises(ConfigurationError):
                flash_tier(**options)


if __name__ == "__main__":
    unittest.main()
