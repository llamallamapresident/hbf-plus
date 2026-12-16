"""Run experiment cells in parallel; each cell folder keeps its inputs in settings/ and its outputs beside them.

    python experiments/run.py --list                      # experiments and cell counts
    python experiments/run.py E2 E3 --workers 12          # run (skips finished cells)
    python experiments/run.py E2 --shard 0/2              # half of E2 (for a second machine)
    python experiments/run.py E2 --match coder_wfull_x0.5 # only cells whose id contains this

A cell folder experiments/results/<experiment>/<cell>/ holds settings/ (cluster.json and
kv_transfer.json, TokenSim's inputs; cell.json, the cell's settings and code revision; cmd.txt, the
TokenSim command), then log.txt, status.json and result.json (TokenSim's result), plus
missing_shapes.json when an operator-table backend met shapes its tables lack. Cells run before
settings/ existed keep the four input files at the folder's top. A cell is finished when
result.json exists.
"""

from __future__ import annotations

import argparse
import functools
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Import this checkout's TokenSim, HBF plugin and experiment modules ahead
# of an editable install of another checkout.
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "examples/storage/hbf"))
sys.path.insert(0, str(ROOT))

import matrix  # noqa: E402
from summarize import SETTINGS  # noqa: E402
from systems import cluster_config, kv_transfer_config, topology_for  # noqa: E402

RESULTS = ROOT / "experiments/results"
CODE_VERSION = ROOT / "CODE_VERSION"  # written by aws/launch.py into its package
MODELS = {
    "qwen3-32b": ("data/models/qwen3-32b.yaml", False),
    "qwen3-235b": ("data/models/qwen3-235b-a22b.yaml", True),
}
# Held fixed in every cell (only the named knob changes between arms): TokenSim's analytical
# rooflines (the only backend that sees a change of HBM bandwidth, with the measured all-reduce of
# the hgx_b200_8x_xdr_measured node), the same scheduler limits, and
# open-loop arrivals at the trace's own timestamps scaled by the load. The robustness cells of
# matrix_robust.py override the latency model or the workload through extra arguments after these.
COMMON_ARGS = [
    "--batching",
    "paged-attn",
    "--block_size",
    "16",
    "--max_num_seqs",
    "256",
    "--max_num_batched_tokens",
    "8192",
    "--latency_backend",
    "analytical",
    "--workload_type",
    "qwen_jsonl",
    "--verbose",
    "none",
]


def git_version(root: Path = ROOT) -> dict | None:
    """The checkout's commit and whether its files differ from it (None without git).

    Results under experiments/results are data, so they do not count as changes.
    """
    if not (root / ".git").exists():
        return None
    try:
        commit, changes = (
            subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, check=True
            ).stdout.strip()
            for args in (
                ["rev-parse", "HEAD"],
                ["status", "--porcelain", "--", ".", ":!experiments/results"],
            )
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"commit": commit, "dirty": bool(changes)}


@functools.cache
def code_version() -> dict:
    """The code revision recorded in every cell.json.

    The git commit and whether files outside the results differ (``dirty``), or, in a checkout
    without .git, the CODE_VERSION file that experiments/aws/launch.py writes into its package.
    """
    version = git_version()
    if version is None and CODE_VERSION.exists():
        version = json.loads(CODE_VERSION.read_text())
    return version or {"commit": None, "dirty": None}


def cell_dir(cell: dict, results: Path = RESULTS) -> Path:
    """The cell's folder: ``results``/<experiment>/<id>/."""
    return results / cell["experiment"] / cell["id"]


def trace_path(cell: dict) -> Path:
    """The trace file the cell replays."""
    if cell.get("external"):
        # Converted public traces (experiments/traces/), one file per trace
        # and block granularity under dataset/external/<name>/.
        return ROOT / "dataset/external" / cell["external"]
    if cell.get("full_trace"):
        return ROOT / f"dataset/bailian/qwen_{cell['trace']}_blksz_16.jsonl"
    return ROOT / f"dataset/windows/{cell['trace']}_w{cell['window']}.jsonl"


def cell_record(cell: dict) -> dict:
    """The cell's settings as stored in cell.json, with node size and code revision."""
    meta = {k: v for k, v in cell.items() if k != "system"}
    meta["system"] = cell["system"].name
    # TokenSim simulates the TP group through rank 0 (systems.py): node-level
    # write volume is GPUS x the rank's, and an as-printed tier is node-wide.
    meta["gpus"] = 8
    meta["as_printed"] = cell["system"].as_printed
    meta["code_version"] = code_version()
    return meta


def write_settings(cell: dict, settings: Path) -> None:
    """Write TokenSim's cluster.json and kv_transfer.json and the cell's cell.json."""
    _, is_moe = MODELS[cell["model"]]
    cluster = cluster_config(
        cell["system"],
        model_is_moe=is_moe,
        hbf_weights=cell.get("hbf_weights"),
        topology=topology_for(cell.get("extra_args", [])),
    )
    kv = kv_transfer_config(cell["system"], cell["policy"])
    (settings / "cluster.json").write_text(json.dumps(cluster, indent=1))
    (settings / "kv_transfer.json").write_text(json.dumps(kv, indent=1))
    (settings / "cell.json").write_text(
        json.dumps(cell_record(cell), indent=1, default=str)
    )


def tokensim_command(cell: dict, settings: Path, out: Path) -> list[str]:
    """The benchmark.py command that replays the cell's trace at its load into out/res/."""
    model_path, _ = MODELS[cell["model"]]
    trace = trace_path(cell)
    return [
        sys.executable,
        str(ROOT / "benchmark.py"),
        "--model",
        str(ROOT / model_path),
        "--cluster",
        str(settings / "cluster.json"),
        "--kv_transfer_config",
        str(settings / "kv_transfer.json"),
        "--dataset_path",
        str(trace),
        # Exactly the file's requests: TokenSim repeats a trace to reach a
        # larger --request_count.
        "--request_count",
        str(sum(1 for _ in open(trace))),
        "--trace_timestamp_scale",
        repr(1.0 / cell["load"]),
        "--results_path",
        str(out / "res"),
        *COMMON_ARGS,
        *cell.get("extra_args", []),
    ]


def prepare(cell: dict, results: Path = RESULTS) -> list[str]:
    """Create the cell folder, write its settings/ and return the TokenSim command."""
    out = cell_dir(cell, results)
    settings = out / SETTINGS
    settings.mkdir(parents=True, exist_ok=True)
    write_settings(cell, settings)
    args = tokensim_command(cell, settings, out)
    (settings / "cmd.txt").write_text(" ".join(args))
    return args


def simulate(args: list[str], out: Path) -> tuple[int, float]:
    """Run the TokenSim command with its output in out/log.txt; return exit code and wall seconds."""
    env = dict(
        os.environ, PYTHONPATH=str(ROOT / "examples/storage/hbf"), OMP_NUM_THREADS="1"
    )
    start = time.time()
    with open(out / "log.txt", "w") as log:
        code = subprocess.call(
            args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env
        )
    return code, time.time() - start


def collect_result(out: Path, code: int) -> str:
    """Move TokenSim's result file to out/result.json and drop out/res/; return the status."""
    # Open-loop runs write result_<qps>.json, AgentX replays agentx_c<n>.json.
    results = glob.glob(str(out / "res" / "result_*.json"))
    results += glob.glob(str(out / "res" / "agentx_c*.json"))
    if code != 0 or not results:
        return f"exit {code}"
    shutil.move(results[0], out / "result.json")
    # Shapes an operator-table backend could not answer from measurements.
    for missing in glob.glob(str(out / "res" / "missing_shapes_*.json")):
        shutil.move(missing, out / "missing_shapes.json")
    shutil.rmtree(out / "res", ignore_errors=True)
    return "ok"


def run_cell(cell: dict, results: Path = RESULTS) -> tuple[str, str, float]:
    """Run one cell into ``results``/<experiment>/<id>/ unless it is finished."""
    out = cell_dir(cell, results)
    if (out / "result.json").exists():
        return cell["id"], "skip", 0.0
    code, wall = simulate(prepare(cell, results), out)
    status = collect_result(out, code)
    (out / "status.json").write_text(
        json.dumps({"status": status, "wall_s": round(wall, 1)})
    )
    return cell["id"], status, wall



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiments", nargs="*")
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2)
    )
    parser.add_argument(
        "--shard", default="0/1", help="i/n: run every n-th cell starting at i"
    )
    parser.add_argument(
        "--match", default="", help="run only cells whose id contains this text"
    )
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list or not args.experiments:
        for name, build in matrix.EXPERIMENTS.items():
            cells = build()
            done = sum((cell_dir(c) / "result.json").exists() for c in cells)
            print(
                f"{name}: {len(cells)} cells, {done} done -- {build.__doc__.strip().splitlines()[0]}"
            )
        return
    index, count = (int(x) for x in args.shard.split("/"))
    cells = [c for name in args.experiments for c in matrix.EXPERIMENTS[name]()]
    cells = [c for c in cells if args.match in c["id"]][index::count]
    code_version()  # once, before the worker threads
    # Longest first: full traces and high loads.
    cells.sort(key=lambda c: (not c.get("full_trace"), -c["load"]))
    print(f"{len(cells)} cells on {args.workers} workers", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_cell, c) for c in cells]
        for future in as_completed(futures):
            name, status, wall = future.result()
            print(
                f"[{time.strftime('%H:%M:%S')}] {status:8s} {wall:7.0f}s {name}",
                flush=True,
            )


if __name__ == "__main__":
    main()
