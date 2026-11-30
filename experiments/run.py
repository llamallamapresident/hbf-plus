"""Run experiment cells in parallel and keep every input next to its output.

    python experiments/run.py --list                      # experiments and cell counts
    python experiments/run.py E2 E3 --workers 12          # run (skips finished cells)
    python experiments/run.py E2 --shard 0/2              # half of E2 (for a second machine)

Each cell writes experiments/results/<experiment>/<cell>/ with cluster.json,
kv_transfer.json, cell.json (the cell's settings), cmd.txt, log.txt and
result.json (TokenSim's result). A cell is finished when result.json exists.

Every cell uses the same latency model (TokenSim's analytical rooflines, the
only backend that sees a change of HBM bandwidth), the same scheduler limits
and open-loop arrivals at the trace's own timestamps, scaled by the load.
"""

from __future__ import annotations

import argparse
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
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "examples/storage/hbf"))

import matrix  # noqa: E402
from systems import cluster_config, kv_transfer_config  # noqa: E402

RESULTS = ROOT / "experiments/results"
MODELS = {
    "qwen3-32b": ("data/models/qwen3-32b.yaml", False),
    "qwen3-235b": ("data/models/qwen3-235b-a22b.yaml", True),
}
# Held fixed in every cell (only the named knob changes between arms).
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


def cell_dir(cell: dict) -> Path:
    return RESULTS / cell["experiment"] / cell["id"]


def prepare(cell: dict) -> list[str]:
    out = cell_dir(cell)
    out.mkdir(parents=True, exist_ok=True)
    model_path, is_moe = MODELS[cell["model"]]
    cluster = cluster_config(
        cell["system"], model_is_moe=is_moe, hbf_weights=cell.get("hbf_weights")
    )
    kv = kv_transfer_config(cell["system"], cell["policy"])
    (out / "cluster.json").write_text(json.dumps(cluster, indent=1))
    (out / "kv_transfer.json").write_text(json.dumps(kv, indent=1))
    meta = {k: v for k, v in cell.items() if k != "system"}
    meta["system"] = cell["system"].name
    # TokenSim simulates the TP group through rank 0 (systems.py): node-level
    # write volume is GPUS x the rank's, and an as-printed tier is node-wide.
    meta["gpus"] = 8
    meta["as_printed"] = cell["system"].as_printed
    (out / "cell.json").write_text(json.dumps(meta, indent=1, default=str))
    trace = ROOT / f"dataset/windows/{cell['trace']}_w{cell['window']}.jsonl"
    if cell.get("full_trace"):
        trace = ROOT / f"dataset/bailian/qwen_{cell['trace']}_blksz_16.jsonl"
    if cell.get("external"):
        # Converted public traces (experiments/traces/), one file per trace
        # and block granularity under dataset/external/<name>/.
        trace = ROOT / "dataset/external" / cell["external"]
    args = [
        sys.executable,
        str(ROOT / "benchmark.py"),
        "--model",
        str(ROOT / model_path),
        "--cluster",
        str(out / "cluster.json"),
        "--kv_transfer_config",
        str(out / "kv_transfer.json"),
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
    (out / "cmd.txt").write_text(" ".join(args))
    return args


def run_cell(cell: dict) -> tuple[str, str, float]:
    out = cell_dir(cell)
    if (out / "result.json").exists():
        return cell["id"], "skip", 0.0
    args = prepare(cell)
    env = dict(
        os.environ, PYTHONPATH=str(ROOT / "examples/storage/hbf"), OMP_NUM_THREADS="1"
    )
    start = time.time()
    with open(out / "log.txt", "w") as log:
        code = subprocess.call(
            args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env
        )
    wall = time.time() - start
    results = glob.glob(str(out / "res" / "result_*.json"))
    if code == 0 and results:
        shutil.move(results[0], out / "result.json")
        shutil.rmtree(out / "res", ignore_errors=True)
        status = "ok"
    else:
        status = f"exit {code}"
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
    cells = cells[index::count]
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
