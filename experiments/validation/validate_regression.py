"""Check that hbf-plus with default options reproduces upstream TokenSim (``ca65c0c``) exactly.
Runs 400 traceA requests with a GPU KV cache small enough to evict to the HBF tier and read back through
both, compares every shared result field, and writes experiments/validation/regression.txt.

    python experiments/validation/validate_regression.py --upstream PATH/TO/TokenSim@ca65c0c --upstream-python PY

Without the two options it uses tmp/upstream in this repository (git ignores tmp/). Create it once, from the
repository root, with network access (about a minute):

    mkdir -p tmp/upstream && git archive ca65c0c | tar -x -C tmp/upstream
    cd tmp/upstream && uv venv --python 3.12 && uv pip install -e . -e examples/storage/hbf \
        --extra-index-url https://download.pytorch.org/whl/cpu
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KV = {
    "kv_connector": "MooncakeStoreConnector",
    "kv_connector_extra_config": {
        "mode": "standalone-store",
        "protocol": "rdma",
        "global_segment_size_gb": 1,
        "local_buffer_size_gb": 1,
        "memory_capacity_blocks": 1,
        "replica_num": 1,
        "admission_policy": "always",
        "eviction_policy": "lru",
        "load_async": False,
        "transfer_overlap": False,
        "offload": {
            "backend": "tokensim_hbf:HBFBackend",
            "name": "hbf",
            "config": {
                "read_latency_us": 12,
                "write_latency_us": 120,
                "capacity_bytes": 26388279066624,
                "seq_read_bandwidth_bytes_per_s": 1200000000000,
                "seq_write_bandwidth_bytes_per_s": 1200000000000,
            },
        },
    },
}
CLUSTER = {
    "num_workers": 8,
    "topology": "hgx_b200_8x_xdr",
    "networks": {"netw1": "ethernet800Gb"},
    "kv_cache_capacity_tokens_total": 300000,
    "parallel_config": {
        "tensor_parallel_size": 8,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
    },
    "worker_groups": [
        {
            "role": "hybrid",
            "hardware": "b200_sxm_hbf2",
            "num_workers": 8,
            "network": "netw1",
        }
    ],
}


def run(python, cwd, work, tag):
    """Run the regression configuration with ``python`` in ``cwd``; return its result dictionary."""
    args = [
        python,
        "benchmark.py",
        "--model",
        str(work / "qwen3-32b.yaml"),
        "--cluster",
        str(work / "cluster.json"),
        "--kv_transfer_config",
        str(work / "kv.json"),
        "--dataset_path",
        str(work / "trace.jsonl"),
        "--request_count",
        "400",
        "--batching",
        "paged-attn",
        "--block_size",
        "16",
        "--max_num_seqs",
        "256",
        "--latency_backend",
        "analytical",
        "--workload_type",
        "qwen_jsonl",
        "--verbose",
        "none",
        "--results_path",
        str(work / tag),
    ]
    subprocess.run(args, cwd=cwd, check=True, capture_output=True)
    return json.loads(Path(glob.glob(str(work / tag / "result_*.json"))[0]).read_text())


# check upstream results despite extra fork metrics
def same_values(upstream, fork) -> bool:
    """Every upstream field and sub-field equals the fork's; the fork may add fields."""
    # compare every upstream key and allow extra fork metrics at any depth
    if isinstance(upstream, dict):
        return isinstance(fork, dict) and all(
            key in fork and same_values(value, fork[key])
            for key, value in upstream.items()
        )
    # preserve the list length and order when matching records
    if isinstance(upstream, list):
        return (
            isinstance(fork, list)
            and len(upstream) == len(fork)
            and all(same_values(a, b) for a, b in zip(upstream, fork))
        )
    return upstream == fork


def main():
    """Run both checkouts, compare their shared result fields and write the report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", default=str(ROOT / "tmp/upstream"))
    parser.add_argument("--upstream-python", help="default: the upstream checkout's .venv")
    parser.add_argument(
        "--moe",
        action="store_true",
        help="compare Qwen3-235B-A22B with expert parallelism 8 instead",
    )
    args = parser.parse_args()
    args.upstream_python = args.upstream_python or str(Path(args.upstream) / ".venv/bin/python")
    if not Path(args.upstream_python).exists():
        sys.exit(f"no upstream environment at {args.upstream_python}; see this file's docstring to create one")
    work = Path(tempfile.mkdtemp())
    (work / "kv.json").write_text(json.dumps(KV))
    cluster = json.loads(json.dumps(CLUSTER))
    model = "qwen3-235b-a22b.yaml" if args.moe else "qwen3-32b.yaml"
    if args.moe:
        cluster["parallel_config"].update(
            {"enable_expert_parallel": True, "expert_parallel_size": 8}
        )
    (work / "cluster.json").write_text(json.dumps(cluster))
    # The run reads the model under one fixed name in the work folder.
    shutil.copy(ROOT / "data/models" / model, work / "qwen3-32b.yaml")
    with (
        open(ROOT / "dataset/bailian/qwen_traceA_blksz_16.jsonl") as src,
        open(work / "trace.jsonl", "w") as dst,
    ):
        for index, line in enumerate(src):
            if index >= 400:
                break
            dst.write(line)
    upstream = run(args.upstream_python, args.upstream, work, "upstream")
    fork = run(sys.executable, ROOT, work, "fork")
    skipped = {"simulator_wall_time", "cluster", "latency_backends"}  # wall clock, and paths that differ between checkouts
    lines, same = [], True
    for key in sorted(upstream):
        if key in skipped:
            continue
        equal = key in fork and same_values(upstream[key], fork[key])
        same &= equal
        if not equal:
            lines.append(
                f"DIFF {key}: upstream={str(upstream[key])[:80]} fork={str(fork.get(key))[:80]}"
            )
    lines.append(
        f"{len(set(upstream) - skipped)} of {len(upstream)} upstream fields compared "
        f"(skipped: {', '.join(sorted(skipped & set(upstream)))}; fields the fork adds are ignored); "
        f"result: {'IDENTICAL' if same else 'DIFFERENT'}"
    )
    lines.append(
        f"duration {upstream['duration']:.3f} s, flash hit tokens {upstream['mooncake_disk_hit_tokens']}, "
        f"flash writes {upstream['storage_metrics']['default']['hbf']['write_blocks']} blocks"
    )
    name = "regression_moe.txt" if args.moe else "regression.txt"
    out = ROOT / "experiments/validation" / name
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
