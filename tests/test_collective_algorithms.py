"""Known-answer tests for the one-shot all-reduce and the custom_allreduce choice.

One 8-GPU switched level at 100 GB/s per direction, collective efficiency 0.5
(50 GB/s, so M bytes take M / 5e4 us), no message-size ramp, 1 us per round
and a 2 us launch. Every expected value below is that arithmetic by hand.
"""

import unittest
from dataclasses import replace

from TokenSim.comm.collective_types import CollectiveQuery, _rounds
from TokenSim.comm.collectives import CollectiveModel
from TokenSim.errors import ConfigurationError
from TokenSim.hardware.links import LinkCatalog, LinkClass
from TokenSim.hardware.topology import TopologyLevel, TopologySpec

LAUNCH_US = 2.0


def model(algorithm: str) -> CollectiveModel:
    link = LinkClass(
        "switch-test",
        "test switch",
        100.0e9,
        1.0,
        half_bandwidth_bytes=0,
        collective_efficiency=0.5,
    )
    topology = TopologySpec(
        topology_id="switch-test",
        levels=(
            TopologyLevel("node", 8, "switch-test", collective_algorithm=algorithm),
        ),
        source_id="test-fixture",
    )
    return CollectiveModel(
        topology, LinkCatalog([link]), launch_us=LAUNCH_US, fallback="analytical_only"
    )


def estimate(collectives: CollectiveModel, operation: str, size: float, **kw):
    layout = collectives.topology.group_layout(list(range(8)))
    return collectives.estimate(CollectiveQuery(operation, size, layout, **kw))


class OneShotRoundsTest(unittest.TestCase):
    def test_one_shot_reads_every_peer_once(self):
        self.assertEqual(_rounds("all_reduce", "one_shot", 8, 1000.0), (1, 7000.0))

    def test_other_operations_treat_one_shot_as_direct(self):
        for operation in ("all_gather", "reduce_scatter", "all_to_all"):
            with self.subTest(operation=operation):
                self.assertEqual(
                    _rounds(operation, "one_shot", 8, 1000.0),
                    _rounds(operation, "direct", 8, 1000.0),
                )

    def test_selector_is_not_a_round_model(self):
        with self.assertRaises(ConfigurationError):
            _rounds("all_reduce", "custom_allreduce", 8, 1000.0)


class CustomAllReduceTest(unittest.TestCase):
    def setUp(self):
        self.collectives = model("custom_allreduce")

    def test_small_message_takes_one_shot(self):
        # one-shot 2 + 1 + 7 * 4096 / 5e4 = 3.57344 us
        # two-shot 2 + 2 + 1.75 * 4096 / 5e4 = 4.14336 us
        result = estimate(self.collectives, "all_reduce", 4096)
        self.assertEqual(result.levels[0].algorithm, "one_shot")
        self.assertAlmostEqual(result.latency_us, 3.57344, places=9)

    def test_large_message_takes_two_shot(self):
        # one-shot 3 + 7e6 / 5e4 = 143 us, two-shot 4 + 1.75e6 / 5e4 = 39 us
        result = estimate(self.collectives, "all_reduce", 1.0e6)
        self.assertEqual(result.levels[0].algorithm, "direct")
        self.assertEqual(result.levels[0].steps, 2)
        self.assertAlmostEqual(result.latency_us, 39.0, places=9)

    def test_switch_point(self):
        # 1 + 7 M / 5e4 = 2 + 1.75 M / 5e4 at M = 5e4 / 5.25 = 9,523.8 bytes
        below = estimate(self.collectives, "all_reduce", 9523)
        above = estimate(self.collectives, "all_reduce", 9524)
        self.assertEqual(below.levels[0].algorithm, "one_shot")
        self.assertEqual(above.levels[0].algorithm, "direct")

    def test_other_operations_follow_auto(self):
        auto = model("auto")
        for operation in ("all_gather", "reduce_scatter", "all_to_all", "broadcast"):
            for size in (4096, 1.0e6):
                with self.subTest(operation=operation, size=size):
                    ours = estimate(self.collectives, operation, size)
                    theirs = estimate(auto, operation, size)
                    self.assertEqual(ours.latency_us, theirs.latency_us)
                    self.assertEqual(ours.levels, theirs.levels)

    def test_query_can_ask_for_one_shot_on_an_auto_level(self):
        result = estimate(model("auto"), "all_reduce", 1.0e6, algorithm="one_shot")
        self.assertEqual(result.levels[0].steps, 1)
        self.assertAlmostEqual(result.latency_us, 143.0, places=9)


class TopologyLaunchTest(unittest.TestCase):
    def test_topology_launch_replaces_the_device_launch(self):
        base = model("custom_allreduce")
        topology = replace(base.topology, collective_launch_us=0.25)
        collectives = CollectiveModel(
            topology, base.links, launch_us=LAUNCH_US, fallback="analytical_only"
        )
        # one-shot 0.25 + 1 + 7 * 4096 / 5e4 = 1.82344 us
        result = estimate(collectives, "all_reduce", 4096)
        self.assertAlmostEqual(result.latency_us, 1.82344, places=9)
        self.assertEqual(result.launch_us, 0.25)
        self.assertEqual(topology.to_dict()["collective_launch_us"], 0.25)

    def test_without_a_topology_launch_the_device_launch_stays(self):
        collectives = model("custom_allreduce")
        self.assertIsNone(collectives.topology.collective_launch_us)
        self.assertEqual(collectives.launch_us, LAUNCH_US)
        self.assertNotIn("collective_launch_us", collectives.topology.to_dict())

    def test_negative_topology_launch_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            replace(model("auto").topology, collective_launch_us=-1.0)


if __name__ == "__main__":
    unittest.main()
