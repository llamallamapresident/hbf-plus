"""Known-answer tests for the calibration's comparison and simulator inputs.

They check the registered rule (keeps up, 15% gaps, saturated loads), that both
sides use Russell's nearest-rank percentiles, the noise floor from the repeated
load, the measured-link bandwidth, and the cluster file's KV capacity.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "experiments", ROOT / "experiments" / "calibration"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import compare  # noqa: E402
import simulate  # noqa: E402


def side(completed, requests, duration, ttft, tbt):
    return compare.stats(ttft, tbt, requests, duration) | {"completed": completed}


class RuleTest(unittest.TestCase):
    def test_medians_use_nearest_rank_percentiles(self):
        out = compare.stats([1.0, 2.0, 3.0, 4.0], [0.1, 0.1, 0.3, 0.1], 4, 2.0)
        self.assertEqual(out["ttft_p50_s"], 2.0)  # nearest rank, not 2.5
        self.assertEqual(out["slo_share"], 0.5)  # 3.0 s and 4.0 s miss the 2 s limit
        self.assertEqual(out["served_req_s"], 2.0)

    def test_rate_test_needs_every_request_and_ninety_percent_of_the_rate(self):
        full = side(10, 10, 10.0, [1] * 10, [0.1] * 10)
        self.assertTrue(compare.keeps_up(full, 1.1, "rate"))
        self.assertFalse(compare.keeps_up(full, 1.2, "rate"))
        short = side(9, 10, 9.0, [1] * 9, [0.1] * 9)
        self.assertFalse(compare.keeps_up(short, 1.0, "rate"))

    def test_keeps_up_is_the_hbf_plus_sustained_rule_by_default(self):
        # 19 of 20 within 2 s and 0.2 s is exactly 95%, summarize.py's slo_ok.
        ttft = [0.5] * 19 + [3.0]
        self.assertTrue(
            compare.keeps_up(compare.stats(ttft, [0.05] * 20, 20, 9.0), 9.0)
        )
        ttft = [0.5] * 18 + [3.0, 3.0]
        self.assertFalse(
            compare.keeps_up(compare.stats(ttft, [0.05] * 20, 20, 9.0), 1.0)
        )
        self.assertEqual(compare.KEEPS_UP_RULE, "slo")

    def test_verdicts_at_the_fifteen_percent_bar(self):
        self.assertEqual(compare.verdict(True, 0.15), "within 15%")
        self.assertEqual(compare.verdict(True, -0.151), "outside 15%")
        self.assertEqual(compare.verdict(False, 0.01), "saturated")
        self.assertAlmostEqual(compare.gap(0.06, 0.05), 0.2)

    def test_noise_is_the_repeat_gap_of_the_measured_medians(self):
        first = {"ttft_p50_s": 1.0, "tpot_p50_s": 0.05}
        repeat = {"ttft_p50_s": 1.02, "tpot_p50_s": 0.049}
        out = compare.noise(first, repeat)
        self.assertAlmostEqual(out["ttft"], 0.02)
        self.assertAlmostEqual(out["tpot"], 0.02)

    def test_row_reports_both_gaps_and_the_slo_share(self):
        m = compare.stats([1.0, 1.0], [0.05, 0.05], 2, 2.0)
        s = compare.stats([1.2, 1.2], [0.04, 0.04], 2, 2.0)
        r = compare.row(0.1, 1.0, m, s, {"ttft": 0.01, "tpot": 0.01})
        self.assertEqual(r["ttft_verdict"], "outside 15%")
        self.assertEqual(r["tpot_verdict"], "outside 15%")
        self.assertAlmostEqual(r["tpot_gap"], -0.2)
        self.assertEqual(r["slo_share_measured"], 1.0)


class SimulatorInputTest(unittest.TestCase):
    def test_link_bandwidth_reproduces_the_measured_bus_bandwidth(self):
        topology = {"levels": [{"oversubscription": 2.0}]}
        link = {"collective_efficiency": 0.7}
        bandwidth = simulate.link_bandwidth(10e9, topology, link)
        self.assertAlmostEqual(bandwidth * 1 * 0.7 / 2.0, 10e9)

    def test_link_data_root_changes_only_the_pcie_link(self):
        import yaml

        with tempfile.TemporaryDirectory() as folder:
            root = simulate.link_data_root(10e9, Path(folder))
            links = yaml.safe_load((root / "topologies/links.yaml").read_text())
            stock = yaml.safe_load((ROOT / "data/topologies/links.yaml").read_text())
            for name, entry in stock["links"].items():
                if name != simulate.LINK:
                    self.assertEqual(links["links"][name], entry)
            self.assertAlmostEqual(
                links["links"][simulate.LINK]["bandwidth_per_direction_bytes_per_s"],
                10e9 * 2.0 / 0.7,
            )
            self.assertTrue((root / "devices").is_symlink())

    def test_cluster_file_carries_the_servers_kv_capacity(self):
        with tempfile.TemporaryDirectory() as folder:
            path = simulate.cluster_file("4gpu", 380_000, Path(folder))
            cluster = json.loads(path.read_text())
            self.assertEqual(cluster["kv_cache_capacity_tokens_per_dp_rank"], 380_000)
            self.assertEqual(cluster["parallel_config"]["tensor_parallel_size"], 4)
            self.assertEqual(cluster["topology"], "pcie_8x_gen4")

    def test_command_uses_russells_settings_and_the_subset_size(self):
        with tempfile.TemporaryDirectory() as folder:
            subset = Path(folder) / "s.jsonl"
            subset.write_text('{"timestamp": 0}\n{"timestamp": 1}\n')
            args = simulate.command("1gpu", "formula", subset, 0.25, Path(folder))
        joined = " ".join(args)
        for flag in ("--max_num_seqs 256", "--max_num_batched_tokens 8192"):
            self.assertIn(flag, joined)
        self.assertIn("--request_count 2", joined)
        self.assertIn("--trace_timestamp_scale 4.0", joined)
        self.assertIn("--latency_backend analytical", joined)


class ControlTest(unittest.TestCase):
    """Planted shifts through compare.row: the rule must see a 16% gap and pass 14%."""

    def measured(self):
        tpot = [0.040 + 0.0001 * i for i in range(200)]
        return compare.stats([0.5] * 200, tpot, 200, 600.0)

    def test_planted_shift_across_the_bar_is_caught(self):
        m = self.measured()
        for factor, expected in ((1.16, "outside 15%"), (1.14, "within 15%")):
            tpot = [t * factor for t in [0.040 + 0.0001 * i for i in range(200)]]
            s = compare.stats([0.5] * 200, tpot, 200, 600.0)
            r = compare.row(0.1, 0.3, m, s, {"ttft": None, "tpot": None})
            self.assertEqual(r["tpot_verdict"], expected, factor)

    def test_ttft_rule_ignores_the_drain_and_catches_queueing(self):
        light = compare.stats([0.1] * 10, [0.05] * 10, 10, 100.0)
        self.assertFalse(compare.keeps_up(light, 1.0, "rate"))  # drain-stretched
        self.assertTrue(compare.keeps_up(light, 1.0, "ttft"))
        queued = compare.stats([30.0] * 10, [0.05] * 10, 10, 100.0)
        self.assertFalse(compare.keeps_up(queued, 0.05, "ttft"))

    def test_median_ttft_alone_would_pass_a_long_tail_the_slo_rule_catches(self):
        # Codex's case: 49 of 100 requests wait 30 s, the median stays at 0.1 s.
        tail = compare.stats([0.1] * 51 + [30.0] * 49, [0.05] * 100, 100, 100.0)
        self.assertTrue(compare.keeps_up(tail, 0.9, "ttft"))
        self.assertFalse(compare.keeps_up(tail, 0.9))

    def test_short_or_failed_requests_are_invalid_and_late_sends_flagged(self):
        good = {"ttft_s": 0.1, "tbt_s": 0.05, "send_lag_s": 0.001, "status": 200}
        run = {
            "duration_s": 10.0,
            "requests": [
                good
                | {
                    "tokens": 5,
                    "output_length": 5,
                    "prompt_tokens": 9,
                    "input_length": 9,
                },
                good
                | {
                    "tokens": 4,
                    "output_length": 5,
                    "prompt_tokens": 9,
                    "input_length": 9,
                },
                good
                | {
                    "tokens": 5,
                    "output_length": 5,
                    "prompt_tokens": 8,
                    "input_length": 9,
                },
                good
                | {
                    "tokens": 5,
                    "output_length": 5,
                    "input_length": 9,
                    "status": 500,
                    "send_lag_s": 0.2,
                },
            ],
        }
        m = compare.measured_stats(run)
        self.assertEqual(m["invalid_requests"], 3)  # short, wrong prompt, HTTP 500
        self.assertEqual((m["completed"], m["requests"]), (1, 4))
        self.assertFalse(compare.keeps_up(m, 0.1))
        self.assertGreater(m["late_p99_s"], compare.LATE_P99_S)

    def test_prefix_hit_rate_from_vllm_counters(self):
        before = (
            "vllm:prefix_cache_queries_total 100\nvllm:prefix_cache_hits_total 40\n"
        )
        after = (
            "vllm:prefix_cache_queries_total 300\nvllm:prefix_cache_hits_total 100\n"
        )
        self.assertAlmostEqual(compare.prefix_hit_rate(before, after), 0.3)
        self.assertIsNone(compare.prefix_hit_rate(before, before))

    def test_bootstrap_interval_brackets_the_median(self):
        values = [float(i) for i in range(101)]
        low, high = compare.interval(values)
        self.assertLessEqual(low, 50.0)
        self.assertGreaterEqual(high, 50.0)


class ValidityTest(unittest.TestCase):
    """Codex's round 1 cases: incomplete or missing runs never get a verdict."""

    def test_incomplete_simulator_run_is_invalid_not_within(self):
        m = compare.stats([0.5] * 100, [0.05] * 100, 100, 600.0)
        s = compare.stats([0.5], [0.05], 100, 600.0)  # 1 of 100 finished
        r = compare.row(0.1, 0.3, m, s, {"ttft": None, "tpot": None})
        self.assertFalse(r["valid"])
        self.assertEqual(r["simulated_unfinished"], 99)
        self.assertEqual((r["ttft_verdict"], r["tpot_verdict"]), ("invalid", "invalid"))

    def test_short_measured_request_makes_the_load_invalid(self):
        m = compare.stats([0.5] * 99, [0.05] * 99, 100, 600.0)  # one invalid request
        s = compare.stats([0.5] * 100, [0.05] * 100, 100, 600.0)
        r = compare.row(0.1, 0.3, m, s, {"ttft": None, "tpot": None})
        self.assertEqual(r["tpot_verdict"], "invalid")
        self.assertFalse(r["keeps_up"])

    def test_gap_near_the_bar_within_the_repeat_gap_is_unresolved(self):
        self.assertEqual(compare.verdict(True, 0.16, 0.02), "outside 15% (unresolved)")
        self.assertEqual(compare.verdict(True, -0.14, 0.02), "within 15% (unresolved)")
        self.assertEqual(compare.verdict(True, 0.10, 0.02), "within 15%")
        self.assertEqual(compare.verdict(True, 0.30, 0.02), "outside 15%")

    def test_summary_is_inconclusive_without_a_judged_load(self):
        rows = [
            {"ttft_verdict": "saturated", "tpot_verdict": "saturated"},
            {"ttft_verdict": "invalid", "tpot_verdict": "missing simulated run"},
        ]
        self.assertEqual(compare.summary(rows)["tpot"]["outcome"], "inconclusive")
        rows.append({"ttft_verdict": "within 15%", "tpot_verdict": "outside 15%"})
        out = compare.summary(rows)
        self.assertEqual(out["tpot"]["outcome"], "judged")
        self.assertEqual(out["tpot"]["counts"]["outside 15%"], 1)

    def test_every_registered_load_gets_a_row_even_when_a_run_is_missing(self):
        request = {
            "status": 200,
            "ttft_s": 0.2,
            "tbt_s": 0.05,
            "tokens": 3,
            "output_length": 3,
            "input_length": 9,
            "prompt_tokens": 9,
            "send_lag_s": 0.001,
        }
        manifest = [
            {"load": 0.1, "requests": 1, "offered_req_s": 0.5},
            {"load": 0.2, "requests": 1, "offered_req_s": 1.0},
            {"load": 0.3, "requests": 1, "offered_req_s": 1.5},
        ]
        result = {
            "duration": 10.0,
            "hbfplus_request_latencies": {"ttft_s": [0.2], "tbt_s": [0.05]},
        }
        with tempfile.TemporaryDirectory() as folder:
            measured, simulated = Path(folder) / "m", Path(folder) / "s"
            measured.mkdir()
            for load in (0.1, 0.2):  # no measured run at 0.3
                run = {"duration_s": 10.0, "requests": [request]}
                (measured / f"run_x{load:g}.json").write_text(json.dumps(run))
            for load in (0.1, 0.3):  # no simulated run at 0.2
                cell = simulated / f"4gpu_formula_x{load:g}" / "res"
                cell.mkdir(parents=True)
                (cell / "result_1.json").write_text(json.dumps(result))
            rows = compare.compare(manifest, measured, simulated, "4gpu", "formula")
            only = compare.compare(
                manifest, measured, simulated, "4gpu", "formula", [0.1]
            )
            with self.assertRaises(SystemExit):
                compare.compare(manifest, measured, simulated, "4gpu", "formula", [0.4])
        self.assertEqual([r["load"] for r in rows], [0.1, 0.2, 0.3])
        self.assertEqual(rows[0]["tpot_verdict"], "within 15%")
        self.assertEqual(rows[1]["tpot_verdict"], "missing simulated run")
        self.assertEqual(rows[2]["tpot_verdict"], "missing measured run")
        self.assertEqual([r["load"] for r in only], [0.1])


if __name__ == "__main__":
    unittest.main()


class CsvTest(unittest.TestCase):
    def test_rows_with_plain_line_endings(self):
        rows = [{"load": 0.1, "ttft_gap": -0.3}, {"load": 0.2, "tpot_gap": 0.02}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.csv"
            compare.write_csv(rows, path)
            data = path.read_bytes()
        self.assertNotIn(b"\r", data)
        self.assertEqual(
            data.decode().splitlines(),
            ["load,ttft_gap,tpot_gap", "0.1,-0.3,", "0.2,,0.02"],
        )
