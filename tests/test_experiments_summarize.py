"""Known answers for the cell folder layouts: run.py writes inputs to settings/, summarize.py reads both.

No case runs the simulator.
"""

import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "examples/storage/hbf", ROOT / "experiments"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run  # noqa: E402
import summarize  # noqa: E402
from cells import cell as make_cell  # noqa: E402
from systems import PAPER  # noqa: E402

CELL = {
    "experiment": "E2",
    "id": "qwen3-32b_traceA_w0_x1_4Hp4F_dropin",
    "model": "qwen3-32b",
    "trace": "traceA",
    "window": 0,
    "load": 1.0,
    "system": "4H+4F",
    "policy_name": "dropin",
    "label": None,
    "gpus": 8,
    "as_printed": False,
}
# Rank 0's flash counters and one HBF profile: 16 kB blocks, 1,000 blocks per rank, two channels.
RESULT = {
    "hbfplus_request_latencies": {
        "e2e_s": [1.0, 3.0],
        "ttft_s": [0.5, 2.5],
        "tbt_s": [0.1, 0.1],
    },
    "duration": 100.0,
    "output_qps": 0.02,
    "output_token_ps": 2.0,
    "prefix_cache_hit_rate": 0.5,
    "mooncake_disk_hit_tokens": 64,
    "kv_cache_capacity_tokens_per_dp_rank": 1000,
    "kv_cache_bytes_per_token_per_rank": 1000,
    "kv_cache_block_size": 16,
    "connector_save_wait_time": 0.0,
    "connector_load_wait_time": 0.0,
    "preemption_count": 0,
    "storage_metrics": {
        "store": {"rank0": {"write_bytes": 1e6, "read_bytes": 3e6, "gc_copied_blocks": 10}}
    },
    "mooncake_offload_profiles": [
        {
            "capacity_blocks": 1000,
            "hbfplus": {"media_channels": 2},
            "profile": {
                "kind": "hbf",
                "pe_cycles": 100_000,
                "stacks": 1,
                "read_energy_pj_per_bit": 1.0,
                "write_energy_pj_per_bit": 2.0,
                "idle_power_w": 0.5,
            },
        }
    ],
}
# Worked by hand: node bytes = 8 GPUs x rank bytes; 10 copied blocks x 16,000 B x 8 GPUs = 1.28 MB
# added to 8 MB written; per day = 9.28 MB / 100 s x 86,400 s; capacity = 1,000 x 16,000 x 8.
KNOWN = {
    "requests": 2,
    "slo_pct": 50.0,
    "flash_kind": "hbf",
    "flash_write_bytes": 8e6,
    "flash_read_bytes": 24e6,
    "reads_per_write": 3.0,
    "flash_capacity_bytes": 128e6,
    "gc_copied_bytes": 1.28e6,
    "waf": 1.16,
    "flash_bytes_written_per_day": 8.01792e9,
    "dwpd": 62.64,
    "life_years": 100_000 * 128e6 / (8.01792e9 * 365),  # 4.37 years
    "flash_devices": 16,
    # (24 MB x 8 x 1 pJ + 9.28 MB x 8 x 2 pJ) / 100 s / 16 devices + 0.5 W idle
    "flash_power_w_per_device": 0.5000002128,
    "sim_wall_s": 12.3,
}


def scratch(test: unittest.TestCase) -> Path:
    """A temporary directory that the test removes when it ends."""
    path = Path(tempfile.mkdtemp())
    test.addCleanup(shutil.rmtree, path)
    return path


def write_cell(folder: Path, settings_subfolder: bool) -> Path:
    """A finished cell folder with cell.json in settings/ (new layout) or at the top (old)."""
    inputs = folder / summarize.SETTINGS if settings_subfolder else folder
    inputs.mkdir(parents=True)
    (inputs / "cell.json").write_text(json.dumps(CELL))
    (folder / "result.json").write_text(json.dumps(RESULT))
    (folder / "status.json").write_text(json.dumps({"wall_s": 12.3}))
    return folder


class LayoutTest(unittest.TestCase):
    def setUp(self):
        self.tmp = scratch(self)

    def assert_known(self, row):
        for key, value in KNOWN.items():
            with self.subTest(key=key):
                if isinstance(value, str):
                    self.assertEqual(row[key], value)
                else:
                    self.assertTrue(math.isclose(row[key], value, rel_tol=1e-9), row[key])

    def test_old_layout_gives_the_known_row(self):
        self.assert_known(summarize.row_for(write_cell(self.tmp / "old", False)))

    def test_settings_layout_gives_the_same_row(self):
        old = summarize.row_for(write_cell(self.tmp / "old", False))
        new = summarize.row_for(write_cell(self.tmp / "new", True))
        self.assert_known(new)
        self.assertEqual(list(new), list(old))
        self.assertEqual(json.dumps(new), json.dumps(old))

    def test_unfinished_cell_has_no_row(self):
        folder = write_cell(self.tmp / "cell", True)
        (folder / "result.json").unlink()
        self.assertIsNone(summarize.row_for(folder))


class PrepareTest(unittest.TestCase):
    def test_inputs_go_to_settings(self):
        tmp = scratch(self)
        trace = tmp / "trace.jsonl"
        trace.write_text("{}\n{}\n{}\n")
        cell = make_cell("E2", PAPER["paper-HBF2"], window=0, load=2.0)
        version = {"commit": "abc", "dirty": False}
        with mock.patch.object(run, "trace_path", return_value=trace), mock.patch.object(
            run, "code_version", return_value=version
        ):
            args = run.prepare(cell, tmp)
        folder = run.cell_dir(cell, tmp)
        settings = folder / summarize.SETTINGS
        self.assertEqual(
            sorted(p.name for p in settings.iterdir()),
            ["cell.json", "cluster.json", "cmd.txt", "kv_transfer.json"],
        )
        self.assertEqual(sorted(p.name for p in folder.iterdir()), [summarize.SETTINGS])
        self.assertEqual(args[args.index("--cluster") + 1], str(settings / "cluster.json"))
        self.assertEqual(
            args[args.index("--kv_transfer_config") + 1], str(settings / "kv_transfer.json")
        )
        self.assertEqual(args[args.index("--results_path") + 1], str(folder / "res"))
        self.assertEqual(args[args.index("--request_count") + 1], "3")
        self.assertEqual(args[args.index("--trace_timestamp_scale") + 1], "0.5")
        self.assertEqual((settings / "cmd.txt").read_text(), " ".join(args))
        recorded = json.loads((settings / "cell.json").read_text())
        self.assertEqual(
            (recorded["system"], recorded["gpus"], recorded["code_version"]),
            ("paper-HBF2", 8, version),
        )
        self.assertEqual(
            summarize.settings_file(folder, "cell.json"), settings / "cell.json"
        )


if __name__ == "__main__":
    unittest.main()
