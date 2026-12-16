"""Run experiment shards on AWS spot instances and collect the results into experiments/results.
Each instance runs ``run.py --shard i/n``, syncs results to S3 every two minutes, writes DONE and terminates;
``--cap-min`` is a hard shutdown timer. The package adds CODE_VERSION, which run.py copies into cell.json.

    python experiments/aws/launch.py up E1 E2 --machines 3     # package code, launch 3 shards
    python experiments/aws/launch.py status                    # DONE markers and cell counts
    python experiments/aws/launch.py pull                      # copy results into experiments/results
    python experiments/aws/launch.py data                      # upload dataset/external traces
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SETUP: dict = {}  # experiments/aws/setup.json, loaded by main()
PREFIX = ""  # s3://<bucket>/<prefix>
TRACE_URL = (
    "https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/"
    "5f7439c51ec248a0c585f7d90a41a6f57773b912/qwen_{t}_blksz_16.jsonl"
)
EXCLUDE = (
    ".venv",
    ".git",
    "dataset",
    "experiments/results",
    "references",
    "overleaf",
    "__pycache__",
)


def aws(*args, capture=False):
    """Run an AWS CLI command; with ``capture``, return its output and stop on failure."""
    command = ["aws", *args]
    if capture:
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode:
            print(done.stderr.strip())
            done.check_returncode()
        return done.stdout
    subprocess.run(command, check=True)


def package() -> Path:
    """Tar the checkout without data, results or .git, plus CODE_VERSION."""
    sys.path.insert(0, str(ROOT / "experiments"))
    from run import git_version

    path = Path(tempfile.gettempdir()) / "hbfplus-code.tar.gz"
    version = git_version(ROOT) or {"commit": None, "dirty": None}
    version_bytes = json.dumps(version).encode()
    print("code version", version)

    def keep(info):
        """The tar entry, or None for paths under EXCLUDE."""
        name = info.name
        return None if any(f"/{part}" in f"/{name}" for part in EXCLUDE) else info

    with tarfile.open(path, "w:gz") as tar:
        for item in ROOT.iterdir():
            if (
                item.name not in {p.split("/")[0] for p in EXCLUDE}
                or item.name == "experiments"
            ):
                tar.add(item, arcname=item.name, filter=keep)
        info = tarfile.TarInfo("CODE_VERSION")
        info.size = len(version_bytes)
        tar.addfile(info, io.BytesIO(version_bytes))
    return path


USER_DATA = """#!/bin/bash
exec > /var/log/hbfplus.log 2>&1
set -x
shutdown -h +{cap_min}
export HOME=/root
snap install aws-cli --classic || apt-get install -y awscli
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=/root/.local/bin:/snap/bin:$PATH
mkdir -p /opt/hbf && cd /opt/hbf
aws s3 cp {prefix}/code.tar.gz . && tar xzf code.tar.gz
# Cells finished by an earlier launch are skipped (run.py checks result.json).
# Only result.json comes down: a failed cell's other files would otherwise be
# synced back up by every shard over the files of the shard that reruns it.
aws s3 sync --only-show-errors --exclude "*" --include "*/result.json" {prefix}/results/ experiments/results/
mkdir -p dataset/bailian
for t in traceA traceB coder thinking; do
  curl -sSL -o dataset/bailian/qwen_${{t}}_blksz_16.jsonl "{trace_url}"
done
sha256sum dataset/bailian/*.jsonl > dataset/sha256.txt
# Converted public traces (experiments/traces/), uploaded by `launch.py data`.
aws s3 sync --only-show-errors {prefix}/dataset/external/ dataset/external/
uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python -e . -e examples/storage/hbf
uv pip install -q --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python experiments/traces/prepare_windows.py
# One pass of the shard on $1 workers; run.py skips cells that have a result.
run_pass() {{
  .venv/bin/python experiments/run.py {experiments} --shard {shard} --workers "$1"{match} >> run.log 2>&1 &
  RUN=$!
  while kill -0 $RUN 2>/dev/null; do
    aws s3 sync --only-show-errors experiments/results {prefix}/results/
    aws s3 cp --only-show-errors run.log {prefix}/logs/shard{tag}{index}.log
    sleep 120
  done
}}
run_pass {workers}
{retry}
aws s3 sync --only-show-errors experiments/results {prefix}/results/
aws s3 cp run.log {prefix}/logs/shard{tag}{index}.log
aws s3 cp /var/log/hbfplus.log {prefix}/logs/boot{tag}{index}.log
echo done | aws s3 cp - {prefix}/DONE/shard{tag}{index}
shutdown -h now
"""


def up(args):
    """Upload the code package and launch one spot instance per shard."""
    if not args.indices:
        code = package()
        aws("s3", "cp", str(code), f"{PREFIX}/code.tar.gz")
    for index in args.indices or range(args.machines):
        script = USER_DATA.format(
            cap_min=args.cap_min,
            prefix=PREFIX,
            trace_url=TRACE_URL.replace("{t}", "${t}"),
            experiments=" ".join(args.experiments),
            shard=f"{index}/{args.machines}",
            index=index,
            tag=args.tag,
            workers=args.workers,
            match=f" --match {shlex.quote(args.match)}" if args.match else "",
            retry=(
                f"# A second pass reruns cells the first did not finish (memory kills).\n"
                f"run_pass {args.retry_workers}"
                if args.retry_workers
                else ""
            ),
        )
        with tempfile.NamedTemporaryFile(
            "w", suffix=".sh", delete=False, newline="\n"
        ) as f:
            f.write(script)
        market = json.dumps(
            {"MarketType": "spot", "SpotOptions": {"SpotInstanceType": "one-time"}}
        )
        out = aws(
            "ec2",
            "run-instances",
            "--image-id",
            SETUP["ubuntu_ami"],
            "--instance-type",
            args.instance_type,
            "--key-name",
            SETUP["key_pair"],
            "--security-group-ids",
            SETUP["security_group"],
            "--iam-instance-profile",
            f"Name={SETUP['instance_profile']}",
            "--instance-initiated-shutdown-behavior",
            "terminate",
            "--block-device-mappings",
            json.dumps(
                [
                    {
                        "DeviceName": "/dev/sda1",
                        "Ebs": {"VolumeSize": 60, "VolumeType": "gp3"},
                    }
                ]
            ),
            "--instance-market-options",
            market,
            "--user-data",
            f"file://{f.name}",
            "--tag-specifications",
            json.dumps(
                [
                    {
                        "ResourceType": "instance",
                        "Tags": [
                            {"Key": "Name", "Value": f"hbfplus-shard{args.tag}{index}"},
                            {"Key": "project", "Value": project_tag()},
                        ],
                    }
                ]
            ),
            "--query",
            "Instances[0].InstanceId",
            "--output",
            "text",
            capture=True,
        )
        print(f"shard {index}/{args.machines}: {out.strip()}")


def status(_args):
    """Print the project's instances and each shard's DONE marker and cell count."""
    print(
        aws(
            "ec2",
            "describe-instances",
            "--filters",
            f"Name=tag:project,Values={project_tag()}",
            "Name=instance-state-name,Values=pending,running,shutting-down",
            "--query",
            "Reservations[].Instances[].[InstanceId,InstanceType,State.Name,LaunchTime]",
            "--output",
            "text",
            capture=True,
        )
    )
    try:
        print(aws("s3", "ls", f"{PREFIX}/DONE/", capture=True))
    except subprocess.CalledProcessError:
        print("no shard finished yet")
    listing = aws("s3", "ls", "--recursive", f"{PREFIX}/results/", capture=True)
    print(
        sum(line.endswith("result.json") for line in listing.splitlines()),
        "cells with results on S3",
    )


def pull(_args):
    """Copy the shards' results from S3 into experiments/results."""
    aws(
        "s3",
        "sync",
        "--only-show-errors",
        f"{PREFIX}/results/",
        str(ROOT / "experiments/results"),
    )
    aws(
        "s3",
        "sync",
        "--only-show-errors",
        f"{PREFIX}/logs/",
        str(ROOT / "experiments/results/aws-logs"),
    )


def data(_args):
    """Upload the converted traces the experiment matrix uses to S3."""
    sys.path.insert(0, str(ROOT / "experiments"))
    sys.path.insert(0, str(ROOT / "examples/storage/hbf"))
    import matrix

    files = sorted(
        {
            cell["external"]
            for build in matrix.EXPERIMENTS.values()
            for cell in build()
            if cell.get("external")
        }
    )
    for name in files:
        aws(
            "s3",
            "cp",
            "--only-show-errors",
            str(ROOT / "dataset/external" / name),
            f"{PREFIX}/dataset/external/{name}",
        )
        print("uploaded", name)


def project_tag() -> str:
    """The project tag on every instance; an account's policy may require one."""
    return SETUP.get("project_tag", "hbfplus")


def load_setup() -> None:
    """Read setup.json (see setup.example.json) and set the S3 prefix."""
    global PREFIX
    path = os.environ.get("HBFPLUS_AWS_SETUP", ROOT / "experiments/aws/setup.json")
    SETUP.update(json.loads(Path(path).read_text()))
    PREFIX = f"s3://{SETUP['bucket']}/{SETUP.get('prefix', 'hbfplus')}"
    if SETUP.get("region"):
        os.environ.setdefault("AWS_DEFAULT_REGION", SETUP["region"])


def main():
    """Run the subcommand named on the command line."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("data").set_defaults(func=data)
    p = sub.add_parser("up")
    p.add_argument("experiments", nargs="+")
    p.add_argument("--machines", type=int, default=3)
    p.add_argument("--instance-type", default="m7a.16xlarge")
    p.add_argument("--workers", type=int, default=60)
    p.add_argument(
        "--retry-workers",
        type=int,
        default=0,
        help="after the first pass, rerun unfinished cells on this many workers",
    )
    p.add_argument("--cap-min", type=int, default=360)
    p.add_argument(
        "--tag", default="", help="names this launch's logs and DONE markers"
    )
    p.add_argument(
        "--match", default="", help="run only cells whose id contains this text"
    )
    p.add_argument(
        "--indices",
        type=int,
        nargs="*",
        help="relaunch only these shards of an earlier launch (reuses its code)",
    )
    p.set_defaults(func=up)
    sub.add_parser("status").set_defaults(func=status)
    sub.add_parser("pull").set_defaults(func=pull)
    args = parser.parse_args()
    load_setup()
    args.func(args)


if __name__ == "__main__":
    main()
