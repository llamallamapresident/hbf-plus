"""Tests for the AWS launcher's instance request (experiments/aws/launch.py).

Nothing here calls AWS: the launcher's ``aws`` helper is replaced by a fake
that records the command and returns an instance id.
"""

import argparse
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/aws"))

import launch  # noqa: E402

SETUP = {
    "bucket": "bucket",
    "key_pair": "key",
    "security_group": "sg-1",
    "instance_profile": "box",
    "ubuntu_ami": "ami-1",
}


def launch_one(setup, match=""):
    """Run ``up`` for shard 0 of 2 and return (user data, tags)."""
    calls = []

    def fake_aws(*args, capture=False):
        calls.append(args)
        return "i-0\n"

    args = argparse.Namespace(
        experiments=["MEAS", "MEASA"],
        machines=2,
        instance_type="m7a.16xlarge",
        workers=60,
        cap_min=60,
        tag="smoke",
        match=match,
        indices=[0],
    )
    with (
        mock.patch.dict(launch.SETUP, setup, clear=True),
        mock.patch.object(launch, "aws", fake_aws),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        launch.up(args)
    (command,) = calls
    user_data = command[command.index("--user-data") + 1].removeprefix("file://")
    spec = json.loads(command[command.index("--tag-specifications") + 1])
    tags = {t["Key"]: t["Value"] for t in spec[0]["Tags"]}
    return Path(user_data).read_text(), tags


class LaunchTest(unittest.TestCase):
    def test_match_reaches_run_py(self):
        user_data, _ = launch_one(SETUP, match="_vllm")
        self.assertIn(
            "experiments/run.py MEAS MEASA --shard 0/2 --workers 60 --match _vllm >",
            user_data,
        )

    def test_no_match_leaves_run_py_unfiltered(self):
        user_data, _ = launch_one(SETUP)
        self.assertIn("--workers 60 > run.log", user_data)
        self.assertNotIn("--match", user_data)

    def test_project_tag_comes_from_setup(self):
        _, tags = launch_one({**SETUP, "project_tag": "cs2430"})
        self.assertEqual(tags["project"], "cs2430")
        self.assertEqual(tags["Name"], "hbfplus-shardsmoke0")

    def test_project_tag_default(self):
        _, tags = launch_one(SETUP)
        self.assertEqual(tags["project"], "hbfplus")


if __name__ == "__main__":
    unittest.main()
