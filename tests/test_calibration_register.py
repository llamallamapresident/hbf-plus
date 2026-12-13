"""Known-answer tests for the frozen load selection and the launcher's guards.

register.py turns the smoke probe into the full run's loads by one fixed rule
and checks that the request sets on disk are the registered ones. launch.sh is
run against a stand-in ``aws`` command first on PATH, which refuses any real
launch, so these tests never reach AWS.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "experiments", ROOT / "experiments" / "calibration"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import loads  # noqa: E402
import register  # noqa: E402

LAUNCH = ROOT / "experiments" / "calibration" / "launch.sh"


def request(ttft=0.2, tokens=3, status=200, lag=0.001):
    return {
        "status": status,
        "ttft_s": ttft,
        "tbt_s": 0.05,
        "tokens": tokens,
        "output_length": 3,
        "input_length": 9,
        "prompt_tokens": 9,
        "send_lag_s": lag,
    }


def run(requests):
    return {"duration_s": 180.0, "requests": requests}


def window(path: Path, rows: int = 40) -> Path:
    path.write_text(
        "".join(
            json.dumps(
                {
                    "timestamp": 3.0 * i,
                    "input_length": 100,
                    "output_length": 10,
                    "hash_ids": [i],
                }
            )
            + "\n"
            for i in range(rows)
        )
    )
    return path


class ProbeTest(unittest.TestCase):
    def test_probe_verdicts(self):
        self.assertEqual(register.probe_verdict(run([request()] * 20)), "keeps up")
        slow = [request()] * 18 + [request(ttft=5.0)] * 2  # 90% within the SLO
        self.assertEqual(register.probe_verdict(run(slow)), "saturated")
        short = [request()] * 19 + [request(tokens=2)]
        self.assertEqual(register.probe_verdict(run(short)), "unusable")
        late = [request()] * 19 + [request(lag=0.5)]
        self.assertEqual(register.probe_verdict(run(late)), "unusable")
        failed = [request()] * 19 + [request(status=500)]
        self.assertEqual(register.probe_verdict(run(failed)), "unusable")

    def test_capacity_is_the_top_of_the_unbroken_run_of_kept_up_loads(self):
        verdicts = {0.1: "keeps up", 0.2: "keeps up", 0.3: "saturated"}
        self.assertEqual(register.capacity(verdicts), 0.2)
        # A higher load that happens to pass after a failure does not count.
        verdicts[0.4] = "keeps up"
        self.assertEqual(register.capacity(verdicts), 0.2)
        self.assertIsNone(register.capacity({0.1: "saturated", 0.2: "keeps up"}))
        self.assertIsNone(register.capacity({0.1: "unusable"}))

    def test_full_loads_are_quarters_of_capacity(self):
        self.assertEqual(register.full_loads(0.2, [0.1, 0.2]), [0.05, 0.1, 0.15, 0.2])
        self.assertEqual(register.full_loads(0.3, [0.1]), [0.075, 0.15, 0.225, 0.3])
        # No probe kept up: quarters of the lowest probe.
        self.assertEqual(
            register.full_loads(None, [0.2, 0.1]), [0.025, 0.05, 0.075, 0.1]
        )

    def test_kv_tokens_from_the_server_log(self):
        line = "INFO 12-01 10:00:00 [kv_cache_utils.py:1] GPU KV cache size: 365,312 tokens"
        self.assertEqual(register.kv_tokens(line), 365_312)
        self.assertIsNone(register.kv_tokens("no such line"))

    def test_choose_reads_a_collected_smoke_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            smoke = Path(folder)
            (smoke / "probe_x0.1.json").write_text(json.dumps(run([request()] * 20)))
            slow = [request(ttft=9.0)] * 20
            (smoke / "probe_x0.2.json").write_text(json.dumps(run(slow)))
            (smoke / "server_kv.txt").write_text("GPU KV cache size: 68,000 tokens\n")
            out = register.choose(smoke)
        self.assertEqual(out["capacity"], 0.1)
        self.assertEqual(out["loads"], [0.025, 0.05, 0.075, 0.1])
        self.assertEqual(out["kv_tokens"], 68_000)
        self.assertEqual(out["verdicts"], {"0.1": "keeps up", "0.2": "saturated"})


class RegistrationTest(unittest.TestCase):
    def test_verify_catches_a_changed_or_missing_request_set(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "subsets"
            loads.write_subsets(
                window(Path(folder) / "traceA_w0.jsonl"), [1.0, 2.0], out
            )
            manifest = out / "traceA_w0_manifest.json"
            self.assertEqual(register.verify(manifest, [1.0, 2.0]), [])
            self.assertTrue(register.verify(manifest, [3.0]))  # not in the manifest
            target = out / "traceA_w0_x2.jsonl"
            target.write_text(target.read_text() + "\n")
            problems = register.verify(manifest, [1.0, 2.0])
            self.assertEqual(len(problems), 1)
            self.assertIn("does not match", problems[0])
            target.unlink()
            self.assertIn("missing", register.verify(manifest, [2.0])[0])

    def test_write_freezes_loads_and_hashes_that_verify_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "subsets"
            loads.write_subsets(
                window(Path(folder) / "traceA_w0.jsonl"), [0.5, 1.0, 2.0], out
            )
            manifest = out / "traceA_w0_manifest.json"
            box = {
                "box": "4gpu",
                "capacity": 2.0,
                "kv_tokens": 1000,
                "loads": [2.0, 0.5],
            }
            registration = register.write(manifest, [box], Path(folder) / "reg.json")
            registered = registration["boxes"]["4gpu"]
            self.assertEqual(registration["rule"], "slo")
            self.assertEqual(registered["loads"], [0.5, 2.0])
            self.assertEqual(register.verify(manifest, [0.5, 2.0], registered), [])
            self.assertTrue(register.verify(manifest, [0.5, 1.0], registered))
            (out / "traceA_w0_x2.jsonl").write_text("{}\n")
            with self.assertRaises(SystemExit):
                register.write(manifest, [box], Path(folder) / "again.json")


class LaunchGuardTest(unittest.TestCase):
    """launch.sh against a stand-in aws: refuses without a profile, puts the stop
    first in the user data, fails check on a zero quota, and bounds spend."""

    STAND_IN = """#!/bin/bash
args="$*"
case "$args" in
  "sts get-caller-identity --query Account --output text") echo 000000000000 ;;
  sts*) echo "stand-in identity" ;;
  ssm*) echo ami-STANDIN ;;
  "ec2 describe-spot-price-history"*) ;;
  "ec2 describe-instances"*) echo terminated ;;
  "ec2 run-instances"*--dry-run*)
    for a in "$@"; do case "$a" in file://*) cp "${a#file://}" "$CAPTURE/user_data_$RANDOM.txt" ;; esac; done
    echo "An error occurred (DryRunOperation)" >&2; exit 254 ;;
  "ec2 run-instances"*) echo "stand-in refuses a real launch" >&2; exit 99 ;;
  "s3 cp --only-show-errors "*s3://*" "/*) cp "$STORE/object" "${@: -1}" ;;
  "s3 cp --only-show-errors "*" s3://"*) cp "${@: -2:1}" "$STORE/object" ;;
  "s3 rm"*) ;;
  "service-quotas"*)
    printf 'Running On-Demand G and VT instances\\t%s\\n' "$QUOTA"
    printf 'All G and VT Spot Instance Requests\\t%s\\n' "$QUOTA" ;;
  *) echo "stand-in: unexpected aws $args" >&2; exit 98 ;;
esac
"""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        base = Path(self.folder.name)
        self.bin, self.capture, self.store = base / "bin", base / "cap", base / "store"
        for d in (self.bin, self.capture, self.store):
            d.mkdir()
        stand_in = self.bin / "aws"
        stand_in.write_text(self.STAND_IN)
        stand_in.chmod(0o755)
        self.subsets = base / "subsets"
        probe = sorted({0.1, 0.2, 0.3, 0.4, 0.6, 0.05, 0.25, 0.5, 0.8})
        loads.write_subsets(window(base / "traceA_w0.jsonl"), probe, self.subsets)

    def tearDown(self):
        self.folder.cleanup()

    def launch(self, *args, quota="64", profile="stand-in", extra=None):
        env = {
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "HOME": os.environ.get("HOME", "/tmp"),
            "CAPTURE": str(self.capture),
            "STORE": str(self.store),
            "QUOTA": quota,
            "SUBSETS": str(self.subsets),
            "BUCKET": "stand-in-bucket",
        }
        if profile:
            env["AWS_PROFILE"] = profile
        env.update(extra or {})
        return subprocess.run(
            ["bash", str(LAUNCH), *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_refuses_without_an_aws_profile(self):
        out = self.launch("check", profile=None)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("AWS_PROFILE", out.stderr)

    def test_check_passes_and_the_stop_is_the_first_command_at_boot(self):
        out = self.launch("check")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("preflight: 0 FAIL", out.stdout)
        captured = sorted(self.capture.glob("user_data_*.txt"))
        self.assertEqual(len(captured), 2)  # one dry run per box
        for path in captured:
            lines = path.read_text().splitlines()
            self.assertEqual(lines[0], "#!/bin/bash")
            self.assertRegex(
                lines[1], r"^shutdown -h \+60$"
            )  # smoke stop, before the kit
            self.assertIn("aws s3 cp --recursive", lines[3])

    def test_check_exits_nonzero_on_a_failed_preflight(self):
        out = self.launch("check", quota="0")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("preflight: 2 FAIL", out.stdout)

    def test_check_fails_when_a_request_set_changed(self):
        target = self.subsets / "traceA_w0_x0.1.jsonl"
        target.write_text(target.read_text() + "\n")
        out = self.launch("check")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("FAIL  subsets 1gpu", out.stdout)

    def test_status_bounds_spend_from_the_ledger(self):
        long_ago = int(time.time()) - 6 * 3600
        ledger = self.subsets / "launches.tsv"
        ledger.write_text(
            f"{long_ago}\ti-a\tg6e.12xlarge\t4gpu\tsmoke\t60\t10.49264\n"
            f"{long_ago}\ti-b\tg6e.xlarge\t1gpu\tsmoke\t60\t1.861\n"
        )
        out = self.launch("status")
        self.assertEqual(out.returncode, 0, out.stderr)
        # Both ran past their 60-minute stops: 10.49 + 1.86 = 12.35 dollars at most.
        self.assertIn("total at most 12.35 of 50 dollars", out.stdout)


if __name__ == "__main__":
    unittest.main()
