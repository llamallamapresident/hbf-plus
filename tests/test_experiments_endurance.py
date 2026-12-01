"""Known-answer tests for the flash endurance columns (experiments/summarize.py).

KIOXIA rates the CM7-V for 3 drive writes per day (DWPD) of its 3.2 TB over
5 years, and the experiments model 3 TB of each drive as cache. Writing
3 x 3.2 TB a day to each drive must therefore last exactly 5 years.
"""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import summarize  # noqa: E402
from TokenSim.errors import ConfigurationError  # noqa: E402
from tokensim_hbf.backend import HBFBackend  # noqa: E402

TB = 10**12


class DwpdBudgetTest(unittest.TestCase):
    def test_rating_is_spread_from_rated_to_modeled_capacity(self):
        # 3 x 365 x 5 = 5,475 cycles of 3.2 TB are 5,840 cycles of 3 TB.
        pe = summarize.dwpd_pe_cycles(3.0, 3 * TB, 3.2 * TB)
        self.assertAlmostEqual(pe, 5_840.0)

    def test_rating_without_rated_capacity_uses_modeled_capacity(self):
        self.assertEqual(summarize.dwpd_pe_cycles(3.0, 3 * TB), 5_475.0)

    def test_writing_the_rated_dwpd_lasts_the_rated_five_years(self):
        pe = summarize.dwpd_pe_cycles(3.0, 3 * TB, 3.2 * TB)
        self.assertAlmostEqual(summarize.wear_life_years(pe, 3 * TB, 9.6 * TB), 5.0)
        # The rating applied to the 3 TB cache gives 5 x 3 / 3.2 = 4.6875 years.
        old = summarize.wear_life_years(5_475.0, 3 * TB, 9.6 * TB)
        self.assertAlmostEqual(old, 4.6875)

    def test_no_writes_never_wear_out(self):
        self.assertEqual(summarize.wear_life_years(5_840.0, 3 * TB, 0.0), math.inf)


class RatedCapacityTest(unittest.TestCase):
    def test_profile_value_comes_first(self):
        media = {"dwpd_capacity_bytes": 7.0, "preset": "kioxia_cm7v", "stacks": 0.5}
        self.assertEqual(summarize.rated_capacity_bytes(media), 7.0)

    def test_profiles_without_the_field_take_the_preset_per_device(self):
        # 4 drives shared by 8 ranks: each rank sees half a drive.
        media = {"preset": "kioxia_cm7v", "stacks": 0.5}
        self.assertAlmostEqual(summarize.rated_capacity_bytes(media) / TB, 1.6)

    def test_devices_rated_on_their_modeled_capacity_have_none(self):
        for media in (
            {"preset": "micron_9550", "stacks": 1.0},
            {"preset": "hbfsim_mbzuai", "stacks": 4.0},
            {},
        ):
            self.assertIsNone(summarize.rated_capacity_bytes(media))

    def test_backend_scales_rated_capacity_with_the_drive_count(self):
        profile = HBFBackend({"preset": "kioxia_cm7v", "stacks": 4}).describe()
        self.assertEqual(profile["capacity_bytes"], 12 * TB)
        self.assertAlmostEqual(profile["dwpd_capacity_bytes"] / TB, 12.8)

    def test_backend_rejects_a_zero_rated_capacity(self):
        with self.assertRaises(ConfigurationError):
            HBFBackend({"preset": "kioxia_cm7v", "dwpd_capacity_bytes": 0})


def cm7v_cell(directory, *, as_printed, stacks, capacity_blocks, media_extra=None):
    """A finished 8-GPU cell whose node writes 38.4 TB a day to 4 CM7-V drives.

    A block is 16 tokens of 1,000 bytes, so 1.5 TB per rank (rank-scoped,
    half a drive) is 93,750,000 blocks and the whole 12 TB tier is
    750,000,000. Rank 0 writes 4.8 TB in one simulated day, and the node
    writes 8 times that, 3 x 12.8 TB.
    """
    cell = {
        "experiment": "T",
        "id": "t",
        "model": "m",
        "trace": "t",
        "window": "full",
        "load": 1.0,
        "system": "8H+SSD4",
        "policy_name": "dropin",
        "gpus": 8,
        "as_printed": as_printed,
    }
    media = {"preset": "kioxia_cm7v", "stacks": stacks, "dwpd_rating": 3.0}
    media.update(media_extra or {})
    result = {
        "hbfplus_request_latencies": {"e2e_s": [1.0], "ttft_s": [0.1], "tbt_s": [0.01]},
        "duration": 86_400.0,
        "output_qps": 1.0,
        "output_token_ps": 1.0,
        "prefix_cache_hit_rate": 0.0,
        "mooncake_disk_hit_tokens": 0,
        "kv_cache_capacity_tokens_per_dp_rank": 1,
        "connector_save_wait_time": 0.0,
        "connector_load_wait_time": 0.0,
        "preemption_count": 0,
        "kv_cache_bytes_per_token_per_rank": 1_000,
        "kv_cache_block_size": 16,
        "storage_metrics": {"ssd": {"0": {"write_bytes": 4.8 * TB, "read_bytes": 0}}},
        "mooncake_offload_profiles": [
            {
                "capacity_blocks": capacity_blocks,
                "profile": media,
                "hbfplus": {"media_channels": 1},
            }
        ],
    }
    (directory / "cell.json").write_text(json.dumps(cell))
    (directory / "result.json").write_text(json.dumps(result))
    return summarize.row_for(directory)


class SummaryRowTest(unittest.TestCase):
    def check_rated_life(self, row):
        self.assertAlmostEqual(row["flash_capacity_bytes"] / TB, 12.0)
        self.assertAlmostEqual(row["dwpd"], 3.2)  # per modeled capacity
        self.assertAlmostEqual(row["pe_cycles"], 5_840.0)
        self.assertAlmostEqual(row["life_years"], 5.0)
        self.assertAlmostEqual(row["life_years"], row["pe_cycles"] / 365 / row["dwpd"])

    def test_rank_scoped_tier(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = cm7v_cell(
                Path(tmp), as_printed=False, stacks=0.5, capacity_blocks=93_750_000
            )
        self.check_rated_life(row)

    def test_rank_scoped_tier_with_the_rated_capacity_in_its_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = cm7v_cell(
                Path(tmp),
                as_printed=False,
                stacks=0.5,
                capacity_blocks=93_750_000,
                media_extra={"dwpd_capacity_bytes": 1.6 * TB},
            )
        self.check_rated_life(row)

    def test_as_printed_tier(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = cm7v_cell(
                Path(tmp), as_printed=True, stacks=4.0, capacity_blocks=750_000_000
            )
        self.check_rated_life(row)


if __name__ == "__main__":
    unittest.main()
