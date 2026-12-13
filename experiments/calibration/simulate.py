"""Simulate a calibration load set with hbf-plus's TokenSim (README.md here).

Each run replays one subset file from loads.py with Russell's experiment settings
(experiments/run.py ``COMMON_ARGS``: paged attention, 16-token blocks, 256
sequences, 8,192 batched tokens) and his ``--trace_timestamp_scale 1/load``. Only
the measured box's physical facts are matched: the cluster file gets the KV
capacity the vLLM server logged (``kv_cache_capacity_tokens_per_dp_rank``), and
``--request_count`` is the subset's line count so no request is repeated.

Arms:

- ``formula``: TokenSim's analytical latency model, the one every hbf-plus cell uses.
- ``tables``: vLLM's measured L40S operator tables, formulas where a shape is missing.
- ``link``: the formula arm with the PCIe link set from nccl-tests' measured
  all-reduce bus bandwidth. A temporary data root links every data folder and
  replaces only ``pcie4_x16``'s bandwidth in links.yaml, so nothing else moves.

    python experiments/calibration/simulate.py --box 4gpu --arm formula \
      --manifest dataset/windows/calibration/traceA_w0_manifest.json \
      --kv-tokens 380000 --out experiments/results/calibration/sim
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
BOXES = {
    "1gpu": ("data/models/qwen3-14b.yaml", "data/clusters/1_l40s/tp1.json"),
    "4gpu": ("data/models/qwen3-32b.yaml", "data/clusters/4_l40s/tp4.json"),
}
# experiments/run.py COMMON_ARGS, without the latency backend (set per arm).
COMMON_ARGS = [
    "--batching",
    "paged-attn",
    "--block_size",
    "16",
    "--max_num_seqs",
    "256",
    "--max_num_batched_tokens",
    "8192",
    "--workload_type",
    "qwen_jsonl",
    "--verbose",
    "none",
]
ARMS = {
    "formula": ["--latency_backend", "analytical"],
    "link": ["--latency_backend", "analytical"],
    "tables": [
        "--latency_backend",
        "operator_table",
        "--operator_backend",
        "vllm",
        "--latency_fallback",
        "table_first",
    ],
}
LINK = "pcie4_x16"  # the node link of data/topologies/pcie_8x_gen4.yaml


def cluster_file(box: str, kv_tokens: int | None, out: Path) -> Path:
    """The box's cluster file, with the server's logged KV capacity if given."""
    cluster = json.loads((ROOT / BOXES[box][1]).read_text())
    if kv_tokens is not None:
        cluster["kv_cache_capacity_tokens_per_dp_rank"] = int(kv_tokens)
    path = out / "cluster.json"
    path.write_text(json.dumps(cluster, indent=1))
    return path


def link_bandwidth(busbw_bytes_per_s: float, topology: dict, link: dict) -> float:
    """Per-direction bandwidth that makes TokenSim's large-message all-reduce
    bandwidth (bandwidth x links per endpoint x collective efficiency /
    oversubscription, TokenSim/comm/collectives.py) equal the measured bus
    bandwidth, with the other terms kept as Russell set them."""
    node = topology["levels"][0]
    lanes = float(node.get("links_per_endpoint", 1))
    oversubscription = float(node.get("oversubscription", 1.0))
    efficiency = float(link["collective_efficiency"])
    return busbw_bytes_per_s * oversubscription / (lanes * efficiency)


def link_data_root(busbw_bytes_per_s: float, workdir: Path) -> Path:
    """A data root that matches ROOT/data except pcie4_x16's bandwidth."""
    source = ROOT / "data"
    root = workdir / "data"
    (root / "topologies").mkdir(parents=True)
    for child in source.iterdir():
        if child.name != "topologies":
            (root / child.name).symlink_to(child)
    for child in (source / "topologies").iterdir():
        if child.name != "links.yaml":
            (root / "topologies" / child.name).symlink_to(child)
    links = yaml.safe_load((source / "topologies/links.yaml").read_text())
    topology = yaml.safe_load((source / "topologies/pcie_8x_gen4.yaml").read_text())
    entry = links["links"][LINK]
    entry["bandwidth_per_direction_bytes_per_s"] = link_bandwidth(
        busbw_bytes_per_s, topology, entry
    )
    entry["notes"] = (
        f"calibration: set from measured bus bandwidth {busbw_bytes_per_s:.4g} B/s"
    )
    (root / "topologies/links.yaml").write_text(yaml.safe_dump(links, sort_keys=False))
    return root


def command(box: str, arm: str, subset: Path, load: float, out: Path) -> list[str]:
    requests = sum(1 for line in open(subset) if line.strip())
    return [
        sys.executable,
        str(ROOT / "benchmark.py"),
        "--model",
        str(ROOT / BOXES[box][0]),
        "--cluster",
        str(out / "cluster.json"),
        "--dataset_path",
        str(subset),
        "--request_count",
        str(requests),
        "--trace_timestamp_scale",
        repr(1.0 / load),
        "--random_seed",
        "0",
        "--results_path",
        str(out / "res"),
        *COMMON_ARGS,
        *ARMS[arm],
    ]


def simulate(
    box: str,
    arm: str,
    subset: Path,
    load: float,
    out: Path,
    kv_tokens: int | None = None,
    busbw: float | None = None,
) -> Path:
    """Run one cell and return its result JSON path."""
    out.mkdir(parents=True, exist_ok=True)
    cluster_file(box, kv_tokens, out)
    args = command(box, arm, subset, load, out)
    (out / "cmd.txt").write_text(" ".join(args))
    env = dict(os.environ, OMP_NUM_THREADS="1")
    with tempfile.TemporaryDirectory() as workdir:
        if arm == "link":
            if busbw is None:
                raise SystemExit("the link arm needs --busbw (bytes/s from nccl-tests)")
            env["TOKENSIM_DATA_ROOT"] = str(link_data_root(busbw, Path(workdir)))
        with open(out / "log.txt", "w") as log:
            subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=log, check=True)
    results = sorted((out / "res").rglob("result_*.json"))
    if not results:
        raise SystemExit(f"no result JSON under {out / 'res'}")
    return results[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--box", choices=sorted(BOXES), required=True)
    parser.add_argument("--arm", choices=sorted(ARMS), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--kv-tokens",
        type=int,
        required=True,
        help="the KV room the measured server logged (register.py choose prints it)",
    )
    parser.add_argument("--busbw", type=float, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--loads",
        type=float,
        nargs="+",
        default=None,
        help="simulate only these manifest loads (one box's registered loads)",
    )
    args = parser.parse_args()
    folder = args.manifest.parent
    for row in json.loads(args.manifest.read_text()):
        if args.loads is not None and row["load"] not in args.loads:
            continue
        cell = args.out / f"{args.box}_{args.arm}_x{row['load']:g}"
        result = simulate(
            args.box,
            args.arm,
            folder / row["file"],
            row["load"],
            cell,
            args.kv_tokens,
            args.busbw,
        )
        print(json.dumps({"load": row["load"], "result": str(result)}))


if __name__ == "__main__":
    main()
