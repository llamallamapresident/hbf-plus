"""Print the parts of one decode step of Qwen3-32B on one 8-GPU B200 node (TP8).

    python experiments/step_breakdown.py
    python experiments/step_breakdown.py --batches 1 16 64 --contexts 1024

Each block prices one decode step with the analytical compute model the main
cells use (``--latency_backend analytical``) on the full-HBM package (8 stacks,
8 TB/s) and the half-HBM package (4 stacks, 4 TB/s), under three all-reduce
settings:

    before    the settings before the B200 fit: link nvlink5 (1 us per round,
              4 MiB half-bandwidth point, efficiency 0.4), ring or tree, and a
              10 us collective launch
    fitted    the repository's settings (data/topologies/links.yaml,
              nvlink5_hgx, and the B200 device files)
    measured  the stock B200's measured vLLM custom all-reduce
              (data/operator_data/b200_sxm/vllm), as the MEAS cells read it

Only the all-reduce changes between settings. The measured GEMM and attention
tables come from the stock B200 alone, so they cannot price a package with
half the HBM bandwidth, and every setting keeps the analytical compute.

A sequence has ``context`` tokens in its KV cache before the step, so the step
attends to context + 1 keys, bucketed up to a multiple of 128 as the backend
does. The parts add up to the step the backend charges, and the script stops
if they do not:

    weight reads        GEMM weight bytes / (HBM bandwidth x efficiency)
    KV reads            attention KV bytes, the same way
    activation traffic  every operator's activation bytes, the same way
    compute above HBM   compute time beyond the HBM time (compute-bound kernels)
    kernel launches     the per-kernel launch cost (kernel_launch_us)
    all-reduces         two per layer, hidden size x batch x 2 bytes each
    step overhead       the device's step_overhead_us

The HBM parts scale with 1 / HBM bandwidth; the rest is the fixed cost of a
step, which the half-HBM package pays unchanged.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from TokenSim.comm.collectives import CollectiveModel  # noqa: E402
from TokenSim.config.parallel_config import ParallelConfig  # noqa: E402
from TokenSim.config.parallel_config import ParallelRankInfo  # noqa: E402
from TokenSim.hardware import HardwareContext  # noqa: E402
from TokenSim.hardware.links import LinkCatalog, LinkClass  # noqa: E402
from TokenSim.hardware.topology import TopologyPlacement  # noqa: E402
from TokenSim.latency import build_latency_backend  # noqa: E402
from TokenSim.latency.operator_table import collective_model_for  # noqa: E402
from TokenSim.operator_data.analytical import Calibration  # noqa: E402
from TokenSim.parallel import ParallelCommunicator  # noqa: E402

MODEL = "qwen3-32b.yaml"
TOPOLOGY = "hgx_b200_8x_xdr"
TP = 8
PACKAGES = {"full": "b200_sxm_8hbm", "half": "b200_sxm_4hbm"}
MEASURED_DEVICE = "b200_sxm"
SETTINGS = ("before", "fitted", "measured")
# The node link and launch before the fit (commit 15d5162).
BEFORE_LINK = LinkClass(
    "nvlink5_before_fit",
    "NVLink 5 settings before the B200 fit",
    900.0e9,
    1.0,
    half_bandwidth_bytes=4194304,
    collective_efficiency=0.4,
)
BEFORE_LAUNCH_US = 10.0
PARTS = {
    "weights": "weight reads (HBM)",
    "kv": "KV reads (HBM)",
    "activations": "activation traffic (HBM)",
    "compute": "compute above HBM",
    "launches": "kernel launches",
    "allreduce": "all-reduces",
    "overhead": "step overhead",
}
HBM_PARTS = ("weights", "kv", "activations")


def node_placement(topology) -> TopologyPlacement:
    """TP rank r on device r of the node."""
    return TopologyPlacement(
        topology=topology, device_index_by_worker={r: r for r in range(TP)}
    )


def collectives(hw: HardwareContext, setting: str, device_id: str):
    """The collective model and topology one TP8 worker uses under a setting."""
    topology = hw.topology(TOPOLOGY)
    device = hw.device(device_id)
    if setting == "before":
        node = replace(
            topology.levels[0],
            link=BEFORE_LINK.link_id,
            collective_algorithm="auto",
        )
        topology = replace(topology, levels=(node, *topology.levels[1:]))
        links = LinkCatalog(
            [BEFORE_LINK, *(hw.link(level.link) for level in topology.levels[1:])]
        )
        model = CollectiveModel(
            topology, links, launch_us=BEFORE_LAUNCH_US, fallback="analytical_only"
        )
        return model, topology
    placement = node_placement(topology)
    if setting == "fitted":
        model = collective_model_for(
            device, placement, hw.links, None, fallback="analytical_only"
        )
    elif setting == "measured":
        # table_only: a size the table cannot answer stops the script.
        package = hw.operator_package(MEASURED_DEVICE, "vllm")
        model = collective_model_for(
            device, placement, hw.links, package, fallback="table_only"
        )
    else:
        raise ValueError(f"unknown setting {setting!r}; expected one of {SETTINGS}")
    return model, topology


def decode_backend(hw: HardwareContext, setting: str, package: str):
    """The analytical latency backend of TP rank 0 with one all-reduce setting."""
    device_id = PACKAGES[package]
    model = hw.models.resolve(str(ROOT / "data/models" / MODEL))
    parallel = ParallelConfig(tensor_parallel_size=TP)
    collective, topology = collectives(hw, setting, device_id)
    placement = node_placement(topology)
    workers = [
        SimpleNamespace(id=rank, dp_rank=0, tp_rank=rank, pp_rank=0)
        for rank in range(TP)
    ]
    communicator = ParallelCommunicator(
        placement=placement,
        collective_model=collective,
        workers=workers,
        worker_id=0,
        rank_info=ParallelRankInfo(),
        parallel_config=parallel,
        dtype=model.activation_dtype,
    )
    return build_latency_backend(
        "analytical",
        device=hw.device(device_id),
        model=model,
        parallel_config=parallel,
        communicator=communicator,
    )


def decode_requests(batch: int, context: int) -> list[SimpleNamespace]:
    """``batch`` sequences, each with ``context`` cached tokens, decoding one token."""
    return [
        SimpleNamespace(
            step_tokens=1,
            num_computed_tokens=context,
            generation_idx=1,
            needs_recompute=False,
            context_len=context,
            is_context_build=False,
        )
        for _ in range(batch)
    ]


def operators(backend, batch: int, context: int) -> list[tuple[int, str, dict]]:
    """(count per step, table, key) of every kernel in a dense decode step.

    Mirrors StepComposition._compose for a dense model with standard
    attention; step_parts checks the result against the backend's total.
    """
    b, model = backend, backend.model
    if model.is_moe or model.components or b.native_attention:
        raise ValueError("the breakdown covers dense models with standard attention")
    h = model.hidden_size

    def gemm(m, n, k, dtype=None):
        return "gemm", {"dtype": dtype or model.dtype, "m": m, "n": n, "k": k}

    def elementwise(op, rows, width):
        key = {"op_name": op, "dtype": model.activation_dtype}
        return "elementwise", {**key, "num_tokens": rows, "hidden_size": width}

    attention = {
        "attn_dtype": model.activation_dtype,
        "kv_cache_dtype": model.kv_cache_dtype,
        "batch_size": batch,
        "context_len": b._bucket(context + 1),
        "num_heads": b.heads_local,
        "num_kv_heads": b.kv_heads_local,
        "head_dim": model.head_dim,
        "window_size": model.sliding_window,
    }
    layers, dense = b.layers_local, b.dense_layers_local
    # The QKV and output projections, as the backend's projection plan has them.
    ops = [(layers, p.table, p.key(batch)) for p in b.native_attention_projections]
    ops += [
        (layers, *elementwise("rmsnorm", batch, h)),
        (layers, *elementwise("residual_add", batch, h)),
        (layers, *elementwise("rope", batch, b.q_dim_local + b.kv_dim_local)),
        (layers, "generation_attention", attention),
        (dense, *gemm(batch, model.ffn_projection_count * b.inter_local, h)),
        (dense, *gemm(batch, h, b.inter_local)),
        (dense, *elementwise("rmsnorm", batch, h)),
        (dense, *elementwise("residual_add", batch, h)),
        (1, *gemm(batch, b.vocab_local, h, model.operator_dtype("lm_head"))),
        (1, *elementwise("rmsnorm", batch, h)),
    ]
    if model.gated:
        ops.append((dense, *elementwise("swiglu", batch, b.inter_local)))
    return ops


def step_parts(backend, batch: int, context: int) -> dict[str, float]:
    """One decode step's parts in microseconds, plus the total and two memos."""
    parts = dict.fromkeys(PARTS, 0.0)
    gemm_us = 0.0
    for count, table, key in operators(backend, batch, context):
        estimate = backend.analytical.estimate(
            table, key, backend.device, Calibration(), gated=backend.model.gated
        )
        work = estimate.work
        per_byte = estimate.memory_time_us / work.total_bytes
        parts["weights"] += count * work.weight_bytes * per_byte
        parts["kv"] += count * work.kv_bytes * per_byte
        parts["activations"] += count * work.activation_bytes * per_byte
        excess = max(0.0, estimate.compute_time_us - estimate.memory_time_us)
        parts["compute"] += count * excess
        parts["launches"] += count * estimate.overhead_us
        if table == "gemm":
            gemm_us += count * estimate.latency_us
    model = backend.model
    message = batch * model.hidden_size * backend.activation_bytes
    calls = backend.layers_local + backend.dense_layers_local
    each = backend.communicator.estimate_tp_collective(message, count=1) * 1e6
    parts["allreduce"] = calls * each
    parts["overhead"] = backend.device.step_overhead_us.value
    total = sum(parts.values())
    charged = backend.estimate_step_latency(decode_requests(batch, context)) * 1e6
    if not math.isclose(total, charged, rel_tol=1e-9):
        raise RuntimeError(
            f"parts add up to {total:.6f} us but the backend charges {charged:.6f} us"
        )
    fixed = total - sum(parts[name] for name in HBM_PARTS)
    return {
        **parts,
        "total": total,
        "fixed": fixed,
        "gemm": gemm_us,
        "allreduce_each": each,
        "message_bytes": message,
    }


def breakdown(hw: HardwareContext, batch: int, context: int) -> dict:
    """Parts for every (setting, package) pair."""
    return {
        (setting, package): step_parts(
            decode_backend(hw, setting, package), batch, context
        )
        for setting in SETTINGS
        for package in PACKAGES
    }


def format_block(batch: int, context: int, results: dict) -> list[str]:
    columns = [(s, p) for s in SETTINGS for p in PACKAGES]
    message = int(results[columns[0]]["message_bytes"])
    lines = [
        f"Batch {batch}, {context:,} cached tokens per sequence, "
        f"all-reduce message {message:,} B. Times in us unless marked.",
        f"{'':30}" + "".join(f"{s:>22}" for s in SETTINGS),
        f"{'':30}" + "".join(f"{p:>11}" for _, p in columns),
    ]

    def row(label, values, fmt="{:>11,.1f}"):
        lines.append(f"{label:30}" + "".join(fmt.format(v) for v in values))

    for name, label in PARTS.items():
        row(label, [results[c][name] for c in columns])
    row("step (ms)", [results[c]["total"] / 1e3 for c in columns], "{:>11.6f}")
    row("fixed (not HBM-bound)", [results[c]["fixed"] for c in columns])
    row("memo: GEMM calls", [results[c]["gemm"] for c in columns])
    row("memo: one all-reduce", [results[c]["allreduce_each"] for c in columns])
    ratios = [
        results[(s, "half")]["total"] / results[(s, "full")]["total"] for s in SETTINGS
    ]
    lines.append(f"{'half / full step':30}" + "".join(f"{r:>22.6f}" for r in ratios))
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 64])
    parser.add_argument("--contexts", type=int, nargs="+", default=[1024, 4096])
    args = parser.parse_args(argv)
    hw = HardwareContext.load(ROOT / "data")
    print("Qwen3-32B decode step, TP8 on one 8-GPU B200 node, analytical compute.")
    print(f"full = {PACKAGES['full']} (8 TB/s), half = {PACKAGES['half']} (4 TB/s).")
    for context in args.contexts:
        for batch in args.batches:
            print()
            print(
                "\n".join(format_block(batch, context, breakdown(hw, batch, context)))
            )


if __name__ == "__main__":
    main()
