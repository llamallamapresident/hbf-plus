"""Known answers for the fixed per-step cost profiles (TokenSim/hbfplus/step_cost.py).

Qwen3-32B on TP8 runs, per decode step on one GPU, 257 GEMMs (four per layer
over 64 layers and the LM head), 64 attention kernels and 385 elementwise
operators: per layer two RMSNorms, two residual adds, RoPE and SwiGLU, plus
the final RMSNorm. The step has 128 all-reduces, two per layer.
"""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import step_breakdown  # noqa: E402
from TokenSim.config.simulation import SimulationConfig  # noqa: E402
from TokenSim.errors import ConfigurationError  # noqa: E402
from TokenSim.hbfplus.step_cost import (  # noqa: E402
    StepCostProfile,
    load_step_costs,
    step_cost_allreduce,
)
from TokenSim.operator_data.analytical import Calibration  # noqa: E402
from TokenSim.operator_data.analytical.gpu import GPURooflineModel  # noqa: E402

GEMMS, ATTENTION, CALLS = 257, 64, 128
UNFUSED = 64 * 2  # RoPE and SwiGLU, the elementwise kernels practice keeps


def profile(**analytical):
    return StepCostProfile.from_mapping({"profile_id": "t", "analytical": analytical})


class ProfileFileTest(unittest.TestCase):
    def test_the_shipped_profiles_load_with_their_sources(self):
        profiles = load_step_costs(ROOT / "data/step_costs")
        self.assertEqual(set(profiles), {"nofixed", "practice", "ragged", "sota"})
        practice, sota = profiles["practice"], profiles["sota"]
        # The snapshot control: no launch time, and every all-reduce costs 0 s.
        nofixed = profiles["nofixed"].analytical
        self.assertEqual(nofixed["gemm_launch_us"] + nofixed["attention_launch_us"], 0.0)
        adjust = step_cost_allreduce(nofixed)
        self.assertEqual([adjust(s) for s in (5e-6, 1e-3, 1.0)], [0.0, 0.0, 0.0])
        # The control changes the attention launch accounting and nothing else.
        self.assertEqual(dict(profiles["ragged"].analytical), {"ragged_attention": 1})
        self.assertIsNone(profiles["ragged"].allreduce)
        self.assertEqual(practice.analytical["rmsnorm_launch_us"], 0.0)
        self.assertEqual(practice.allreduce.table, "b200_sxm/sglang")
        self.assertEqual(sota.analytical["elementwise_launch_us"], 0.0)
        self.assertEqual(sota.analytical["allreduce_saving_us"], 3.0)
        self.assertNotIn("source_id", practice.analytical)
        self.assertIn("b200-measured-kernel-fit", practice.sources)

    def test_bad_profiles_are_refused(self):
        for analytical in (
            {"kernel_lunch_us": 1.0},  # a typo is not a parameter
            {"moe_launch_us": 1.0},  # nothing reads it
            {"gemm_launch_us": -1.0},
            {"memory_efficiency": 1.5},
            {"allreduce_exposed_fraction": 0.0},
            {"gemm_launch_us": "fast"},
            {"source_id": "undeclared"},
        ):
            with self.subTest(analytical=analytical):
                with self.assertRaises(ConfigurationError):
                    profile(**analytical)
        for raw in (
            {"profile_id": "t", "analytic": {"gemm_launch_us": 1.0}},
            {"profile_id": "t", "all_reduce": {}},
            {"profile_id": "t", "sources": {"a": "not a mapping"}},
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(ConfigurationError):
                    StepCostProfile.from_mapping(raw)

    def test_profiles_price_only_the_gpu_roofline_model(self):
        hw = step_breakdown.HardwareContext.load(ROOT / "data")
        groq = next(d for d in hw.devices if d.family == "groq_tsp")
        with self.assertRaisesRegex(ConfigurationError, "groq_tsp"):
            profile(gemm_launch_us=1.0).apply_device(groq)

    def test_profiles_load_only_when_a_run_asks_for_one(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "broken.yaml").write_text("profile_id: broken\nanalytic: {}\n")
            hw = step_breakdown.HardwareContext.load(ROOT / "data")
            hw.step_cost_root = Path(folder)
            hw.device("b200_sxm_8hbm")  # a run without a profile is unaffected
            with self.assertRaisesRegex(ConfigurationError, "unknown fields"):
                hw.step_cost("broken")

    def test_a_profile_needs_the_analytical_backend(self):
        SimulationConfig(latency_backend_type="analytical", step_cost_profile="sota")
        with self.assertRaises(ConfigurationError):
            SimulationConfig(step_cost_profile="sota")

    def test_an_unknown_profile_names_the_known_ones(self):
        hw = step_breakdown.HardwareContext.load(ROOT / "data")
        with self.assertRaisesRegex(ConfigurationError, "practice"):
            hw.step_cost("fastest")


class AllReduceAdjustTest(unittest.TestCase):
    def test_no_keys_means_no_adjustment(self):
        self.assertIsNone(step_cost_allreduce({"kernel_launch_us": 3.0}))

    def test_saving_floor_and_exposure(self):
        adjust = step_cost_allreduce(
            {"allreduce_saving_us": 3.0, "allreduce_floor_us": 1.404}
        )
        self.assertAlmostEqual(adjust(5.45e-6), 2.45e-6, places=15)
        self.assertAlmostEqual(adjust(4.0e-6), 1.404e-6, places=15)  # floored
        self.assertAlmostEqual(adjust(1.0e-6), 1.0e-6, places=15)  # under the floor
        half = step_cost_allreduce({"allreduce_exposed_fraction": 0.5})
        self.assertAlmostEqual(half(8.0e-6), 4.0e-6, places=15)


class LaunchOverrideTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        hw = step_breakdown.HardwareContext.load(ROOT / "data")
        cls.device = hw.device("b200_sxm_8hbm")
        cls.model = GPURooflineModel()

    def estimate(self, device, table, key):
        return self.model.estimate(table, key, device, Calibration())

    def test_the_device_alone_keeps_one_launch_for_every_kernel(self):
        gemm = {"dtype": "bf16", "m": 1, "n": 1280, "k": 5120}
        norm = {
            "op_name": "rmsnorm",
            "dtype": "bf16",
            "num_tokens": 1,
            "hidden_size": 5120,
        }
        self.assertEqual(self.estimate(self.device, "gemm", gemm).overhead_us, 3.0)
        self.assertEqual(
            self.estimate(self.device, "elementwise", norm).overhead_us, 3.0
        )

    def test_per_table_and_per_operator_launches(self):
        device = profile(
            gemm_launch_us=3.61,
            elementwise_launch_us=1.7,
            rmsnorm_launch_us=0.0,
        ).apply_device(self.device)
        gemm = {"dtype": "bf16", "m": 1, "n": 1280, "k": 5120}
        self.assertEqual(self.estimate(device, "gemm", gemm).overhead_us, 3.61)
        key = {"dtype": "bf16", "num_tokens": 1, "hidden_size": 5120}
        fused = self.estimate(device, "elementwise", {**key, "op_name": "rmsnorm"})
        kept = self.estimate(device, "elementwise", {**key, "op_name": "rope"})
        self.assertEqual(fused.overhead_us, 0.0)
        self.assertEqual(kept.overhead_us, 1.7)
        # A fused operator keeps its bytes: only the launch goes.
        plain = self.estimate(self.device, "elementwise", {**key, "op_name": "rmsnorm"})
        self.assertEqual(fused.memory_time_us, plain.memory_time_us)
        self.assertAlmostEqual(
            fused.latency_us, plain.latency_us - plain.overhead_us, places=12
        )

    def test_the_profile_marks_the_device_source(self):
        device = profile(gemm_launch_us=1.0).apply_device(self.device)
        self.assertTrue(device.analytical_source_id.endswith("+step_cost:t"))
        self.assertEqual(device.analytical["kernel_launch_us"], 3.0)


class ProfileStepTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hw = step_breakdown.HardwareContext.load(ROOT / "data")

    def parts(self, profile, package="full", batch=1, context=1024):
        backend = step_breakdown.decode_backend(
            self.hw, "opt-in", package, profile=profile
        )
        return step_breakdown.step_parts(backend, batch, context)

    def test_practice_launches_by_hand(self):
        parts = self.parts("practice")
        expected = GEMMS * 3.61 + ATTENTION * 11.60 + UNFUSED * 1.7077
        self.assertAlmostEqual(parts["launches"], expected, places=6)
        # SGLang's measured all-reduce: 5.31 us at 8 KiB, 5.62 us at 16 KiB.
        self.assertGreater(parts["allreduce_each"], 5.31)
        self.assertLess(parts["allreduce_each"], 5.63)

    def test_sota_launches_and_all_reduce_by_hand(self):
        practice, sota = self.parts("practice"), self.parts("sota")
        self.assertAlmostEqual(
            sota["launches"], GEMMS * 1.805 + ATTENTION * 5.80, places=6
        )
        self.assertAlmostEqual(
            sota["allreduce_each"], practice["allreduce_each"] - 3.0, places=9
        )

    def test_profiles_read_weights_at_the_measured_efficiency(self):
        base = self.parts(None)
        for name in ("practice", "sota"):
            parts = self.parts(name)
            # The same bytes, at 0.8361 of peak instead of the device's 0.8.
            self.assertAlmostEqual(
                parts["weights"], base["weights"] * 0.8 / 0.8361, places=6
            )

    def test_without_a_profile_all_reduces_are_the_communicators_estimate(self):
        backend = step_breakdown.decode_backend(self.hw, "opt-in", "full")
        mine = backend.tp_allreduce_seconds(10240, 128)
        theirs = backend.communicator.estimate_tp_collective(10240, count=128)
        self.assertEqual(mine, theirs)  # bitwise, not approximately

    def test_a_profile_records_the_all_reduce_time_it_charges(self):
        backend = step_breakdown.decode_backend(self.hw, "opt-in", "full", "sota")
        stats = backend.communicator.stats
        before = stats.tp_collective_latency
        charged = backend.tp_allreduce_seconds(10240, 128)
        self.assertAlmostEqual(stats.tp_collective_latency - before, charged, places=15)
        # 128 calls of SGLang's ~5.4 us less the 3 us saving, not one raw call.
        self.assertGreater(charged, 128 * 2.3e-6)

    def test_less_fixed_cost_means_a_larger_half_hbm_penalty(self):
        ratios = []
        for name in (None, "practice", "sota"):
            ratio = self.parts(name, "half")["total"] / self.parts(name)["total"]
            ratios.append(ratio)
        self.assertEqual(ratios, sorted(ratios))
        self.assertLess(ratios[-1], 2.0)

    def test_ragged_attention_pays_one_launch_per_phase(self):
        def step(ragged):
            self.hw.step_costs["t"] = profile(
                attention_launch_us=11.6, ragged_attention=ragged
            )
            backend = step_breakdown.decode_backend(self.hw, "opt-in", "full", "t")
            # Three decode requests in three 128-token context buckets.
            requests = []
            for context in (100, 1000, 3000):
                (request,) = step_breakdown.decode_requests(1, context)
                requests.append(request)
            return backend.estimate_step_latency(requests) * 1e6

        try:
            saved = step(0) - step(1)
        finally:
            del self.hw.step_costs["t"]
        self.assertAlmostEqual(saved, 2 * 11.6 * 64, places=6)

    def test_a_prefix_hit_chunk_pays_one_attention_launch(self):
        def chunk(ragged):
            self.hw.step_costs["t"] = profile(
                attention_launch_us=11.6, ragged_attention=ragged
            )
            backend = step_breakdown.decode_backend(self.hw, "opt-in", "full", "t")
            # 512 new tokens on a 30,000-token cached prefix, and alone.
            return (
                backend._attention_prefill(1, 512, 30_000),
                backend._attention_prefill(1, 512, 512),
            )

        try:
            (scaled, alone), (once, alone_ragged) = chunk(0), chunk(1)
        finally:
            del self.hw.step_costs["t"]
        self.assertEqual(alone, alone_ragged)
        ratio = scaled / alone  # TokenSim scales the launch with the work
        self.assertGreater(ratio, 100)
        self.assertAlmostEqual(once, 11.6 + (alone - 11.6) * ratio, places=6)

    def test_without_the_flag_prefix_hits_scale_as_in_tokensim(self):
        plain = step_breakdown.decode_backend(self.hw, "opt-in", "full")
        self.hw.step_costs["t"] = profile(ragged_attention=0)
        try:
            flagged = step_breakdown.decode_backend(self.hw, "opt-in", "full", "t")
        finally:
            del self.hw.step_costs["t"]
        for q_len, kv_len in ((512, 30_000), (64, 1_000), (2_048, 2_049)):
            self.assertEqual(  # bitwise, not approximately
                plain._attention_prefill(1, q_len, kv_len),
                flagged._attention_prefill(1, q_len, kv_len),
            )

    def test_a_mixed_step_pays_one_attention_launch_per_phase(self):
        def prefill(tokens):
            return SimpleNamespace(
                step_tokens=tokens,
                num_computed_tokens=0,
                generation_idx=0,
                needs_recompute=False,
                context_len=tokens,
                is_context_build=True,
                query_tokens=tokens,
                decode_graph_eligible=False,
            )

        def step(ragged):
            self.hw.step_costs["t"] = profile(
                attention_launch_us=11.6, ragged_attention=ragged
            )
            backend = step_breakdown.decode_backend(self.hw, "opt-in", "full", "t")
            # Two prefill shapes without a cached prefix, three decode buckets.
            requests = [prefill(256), prefill(512)]
            for context in (100, 1000, 3000):
                (request,) = step_breakdown.decode_requests(1, context)
                requests.append(request)
            return backend.estimate_step_latency(requests) * 1e6

        try:
            saved = step(0) - step(1)
        finally:
            del self.hw.step_costs["t"]
        # (2 - 1) prefill launches and (3 - 1) decode launches per layer.
        self.assertAlmostEqual(saved, 3 * 11.6 * 64, places=6)

    def test_ragged_attention_is_a_flag(self):
        with self.assertRaises(ConfigurationError):
            profile(ragged_attention=0.5)

    def test_without_a_profile_nothing_changes(self):
        plain = step_breakdown.decode_backend(self.hw, "opt-in", "full")
        device = replace(plain.device)
        self.assertNotIn("gemm_launch_us", device.analytical)
        self.assertIsNone(step_cost_allreduce(device.analytical))


class StepCostRunTest(unittest.TestCase):
    """The worker applies the profile in a whole run, as the experiments use it."""

    def run_main(self, *extra):
        from TokenSim.cli import build_parser, main

        with tempfile.TemporaryDirectory() as directory:
            args = build_parser().parse_args(
                [
                    "--latency_backend",
                    "analytical",
                    "--verbose",
                    "none",
                    "--distribution",
                    "burst",
                    "--request_count",
                    "8",
                    "--prefill_mean_len",
                    "16",
                    "--decode_mean_len",
                    "3",
                    "--max_num_seqs",
                    "2",
                    "--results_path",
                    directory,
                    *extra,
                ]
            )
            with redirect_stdout(io.StringIO()):
                engine = main(args)
            result = json.loads((Path(directory) / "result_inf.json").read_text())
        return engine, result

    def test_the_worker_applies_the_profile(self):
        plain_engine, plain = self.run_main()
        engine, result = self.run_main("--step_cost_profile", "sota")
        self.assertEqual(engine.workers[0].device.analytical["gemm_launch_us"], 1.805)
        self.assertNotIn("gemm_launch_us", plain_engine.workers[0].device.analytical)
        # Shorter fixed costs finish the same burst sooner.
        self.assertLess(result["duration"], plain["duration"])
        (described,) = result["latency_backends"].values()
        self.assertEqual(described["step_cost_profile"], "sota")
        (plain_described,) = plain["latency_backends"].values()
        self.assertNotIn("step_cost_profile", plain_described)


if __name__ == "__main__":
    unittest.main()
