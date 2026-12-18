"""The parts of one Qwen3-32B TP8 decode step on the full- and half-HBM packages (the step-cost tables' source).
Settings change only the all-reduce: upstream, opt-in (the matrix's measured topology) and measured; compute stays
analytical. The parts below add up to the backend's step, or the script stops (docs/step-cost.md).

    python experiments/step_breakdown.py
    python experiments/step_breakdown.py --batches 1 16 64 --contexts 1024
    python experiments/step_breakdown.py --ladder     # kernel_ladder.py

    weight reads        GEMM weight bytes / (HBM bandwidth x efficiency)
    KV reads            attention KV bytes (context + 1 keys, bucketed to 128), the same way
    activation traffic  every operator's activation bytes, the same way
    compute above HBM   compute time beyond the HBM time (compute-bound kernels)
    kernel launches     the per-kernel launch cost (kernel_launch_us)
    all-reduces         two per layer, hidden size x batch x 2 bytes each
    step overhead       the device's step_overhead_us
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from TokenSim.config.parallel_config import ParallelConfig  # noqa: E402
from TokenSim.config.parallel_config import ParallelRankInfo  # noqa: E402
from TokenSim.hardware import HardwareContext  # noqa: E402
from TokenSim.hardware.topology import TopologyPlacement  # noqa: E402
from TokenSim.latency import build_latency_backend  # noqa: E402
from TokenSim.latency.operator_table import collective_model_for  # noqa: E402
from TokenSim.latency.operator_table.communication import (  # noqa: E402
    allreduce_package_for,
)
from TokenSim.operator_data.analytical import Calibration  # noqa: E402
from TokenSim.parallel import ParallelCommunicator  # noqa: E402

MODEL = "qwen3-32b.yaml"
TOPOLOGIES = {
    "upstream": "hgx_b200_8x_xdr",
    "opt-in": "hgx_b200_8x_xdr_measured",
    "measured": "hgx_b200_8x_xdr",  # as the measured arms of MEAS and MEASA
}
TP = 8
PACKAGES = {"full": "b200_sxm_8hbm", "half": "b200_sxm_4hbm"}
MEASURED_DEVICE = "b200_sxm"
SETTINGS = tuple(TOPOLOGIES)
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


# 8 TP ranks on the 8 GPUs of one node
def node_placement(topology, tp: int = TP) -> TopologyPlacement:
    """TP rank r on device r of the node."""
    return TopologyPlacement(
        topology=topology, device_index_by_worker={r: r for r in range(tp)}
    )


# all-reduce pricing for a setting, optionally a profile's
def collectives(
    hw: HardwareContext, setting: str, device_id: str, profile=None, tp: int = TP
):
    """The collective model and topology one TP worker uses under a setting.
    ``profile`` (a step-cost profile id) replaces the all-reduce pricing and launch costs, as ``--step_cost_profile`` does.
    """
    if setting not in TOPOLOGIES:
        raise ValueError(f"unknown setting {setting!r}; expected one of {SETTINGS}")
    placement = node_placement(hw.topology(TOPOLOGIES[setting]), tp)
    device = hw.device(device_id)
    if profile is not None:
        placement = hw.step_cost(profile).apply_placement(placement)
        device = hw.step_cost(profile).apply_device(device)
    package, fallback = None, "analytical_only"
    if setting == "measured":
        # table_only: a size the table cannot answer stops the script.
        package = hw.operator_package(MEASURED_DEVICE, "vllm")
        fallback = "table_only"
    model = collective_model_for(
        device,
        placement,
        hw.links,
        package,
        fallback=fallback,
        allreduce_package=allreduce_package_for(hw, placement.topology),
    )
    return model, placement.topology


# latency model of rank 0 on one package
def decode_backend(
    hw: HardwareContext, setting: str, package: str, profile=None, tp: int = TP
):
    """The analytical latency backend of TP rank 0 under one all-reduce setting and package.
    ``profile`` applies a step-cost profile (data/step_costs); ``tp`` sets the tensor-parallel degree.
    """
    device_id = PACKAGES[package]
    device = hw.device(device_id)
    if profile is not None:
        device = hw.step_cost(profile).apply_device(device)
    model = hw.models.resolve(str(ROOT / "data/models" / MODEL))
    parallel = ParallelConfig(tensor_parallel_size=tp)
    collective, topology = collectives(hw, setting, device_id, profile, tp)
    placement = node_placement(topology, tp)
    workers = [
        SimpleNamespace(id=rank, dp_rank=0, tp_rank=rank, pp_rank=0)
        for rank in range(tp)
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
        device=device,
        model=model,
        parallel_config=parallel,
        communicator=communicator,
    )


# a batch of sequences each decoding one token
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


# every kernel in one dense decode step
def operators(backend, batch: int, context: int) -> list[tuple[int, str, dict, str]]:
    """(count per step, table, key, name) of every kernel in a dense decode step.
    Mirrors StepComposition._compose for a dense model with standard attention; step_parts checks the total.
    """
    b, model = backend, backend.model
    if model.is_moe or model.components or b.native_attention:
        raise ValueError("the breakdown covers dense models with standard attention")
    h = model.hidden_size

    def gemm(name, m, n, k, dtype=None):
        """A GEMM's (table, key, name)."""
        key = {"dtype": dtype or model.dtype, "m": m, "n": n, "k": k}
        return "gemm", key, name

    def elementwise(op, rows, width):
        """An elementwise kernel's (table, key, name)."""
        key = {"op_name": op, "dtype": model.activation_dtype}
        return "elementwise", {**key, "num_tokens": rows, "hidden_size": width}, op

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
    names = {"qkv": "qkv", "output": "o"}
    ops = [
        (layers, p.table, p.key(batch), names[p.name])
        for p in b.native_attention_projections
    ]
    ops += [
        (layers, *elementwise("rmsnorm", batch, h)),
        (layers, *elementwise("residual_add", batch, h)),
        (layers, *elementwise("rope", batch, b.q_dim_local + b.kv_dim_local)),
        (layers, "generation_attention", attention, "attention"),
        (dense, *gemm("gate_up", batch, model.ffn_projection_count * b.inter_local, h)),
        (dense, *gemm("down", batch, h, b.inter_local)),
        (dense, *elementwise("rmsnorm", batch, h)),
        (dense, *elementwise("residual_add", batch, h)),
        (1, *gemm("lm_head", batch, b.vocab_local, h, model.operator_dtype("lm_head"))),
        (1, *elementwise("rmsnorm", batch, h)),
    ]
    if model.gated:
        ops.append((dense, *elementwise("swiglu", batch, b.inter_local)))
    return ops


# split one decode step into memory, launch and all-reduce
def step_parts(backend, batch: int, context: int) -> dict[str, float]:
    """One decode step's parts in microseconds, plus the total and two memos."""
    parts = dict.fromkeys(PARTS, 0.0)
    gemm_us = 0.0
    for count, table, key, _ in operators(backend, batch, context):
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
    # As the step composition charges them, with any step-cost adjustment.
    parts["allreduce"] = backend.tp_allreduce_seconds(int(message), calls) * 1e6
    each = parts["allreduce"] / calls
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


# step parts for each setting on both packages
def breakdown(hw: HardwareContext, batch: int, context: int) -> dict:
    """Parts for every (setting, package) pair."""
    return {
        (setting, package): step_parts(
            decode_backend(hw, setting, package), batch, context
        )
        for setting in SETTINGS
        for package in PACKAGES
    }


# printed table for one batch and context
def format_block(batch: int, context: int, results: dict) -> list[str]:
    """Printed lines of one batch and context: each part under every setting and package."""
    columns = [(s, p) for s in SETTINGS for p in PACKAGES]
    message = int(results[columns[0]]["message_bytes"])
    lines = [
        f"Batch {batch}, {context:,} cached tokens per sequence, "
        f"all-reduce message {message:,} B. Times in us unless marked.",
        f"{'':30}" + "".join(f"{s:>22}" for s in SETTINGS),
        f"{'':30}" + "".join(f"{p:>11}" for _, p in columns),
    ]

    def row(label, values, fmt="{:>11,.1f}"):
        """Append one labeled row of values."""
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


PROFILE_ROWS = (
    ("TokenSim formula", "upstream", None),
    ("our runs", "opt-in", None),
    ("practice", "opt-in", "practice"),
    ("sota", "opt-in", "sota"),
)


# compare decode components on full and half hbm
def profile_parts(hw: HardwareContext, batch: int, context: int, tp: int = TP):
    """Step parts on both packages for each row of PROFILE_ROWS."""
    # hold the decode workload fixed to compare profiles on full and half HBM
    return {
        label: {
            # price launches and all-reduces with the selected settings
            package: step_parts(
                decode_backend(hw, setting, package, profile, tp), batch, context
            )
            for package in PACKAGES
        }
        for label, setting, profile in PROFILE_ROWS
    }


# Table 3 rows: step, fixed cost, parts per profile
def format_profiles(batch: int, context: int, results: dict, tp: int = TP) -> list:
    """Printed lines of one batch and context: each step-cost profile's step, fixed cost and parts."""
    lines = [
        f"Batch {batch}, {context:,} cached tokens per sequence, TP{tp}, ms per decode step",
        f"{'':18}{'full HBM':>10}{'HBM reads':>11}{'fixed':>8}{'launches':>10}{'all-reduces':>13}"
        f"{'compute':>9}{'half HBM':>10}{'slowdown':>10}",
    ]
    for label, packages in results.items():
        full, half = packages["full"], packages["half"]
        lines.append(
            f"{label:18}{full['total'] / 1e3:>10.3f}{(full['total'] - full['fixed']) / 1e3:>11.3f}"
            f"{full['fixed'] / 1e3:>8.3f}{full['launches'] / 1e3:>10.3f}{full['allreduce'] / 1e3:>13.3f}"
            f"{(full['compute'] + full['overhead']) / 1e3:>9.3f}{half['total'] / 1e3:>10.3f}"
            f"{half['total'] / full['total']:>9.2f}x"
        )
    return lines


# kernel optimization ladder output
def print_ladder(hw: HardwareContext, batches, contexts) -> None:
    """The kernel optimization ladder for every batch and context."""
    sys.path.insert(0, str(ROOT / "experiments"))
    import kernel_ladder

    print("Kernel optimization ladder: Qwen3-32B decode step, TP8, 8 x B200.")
    first = True
    for context in contexts:
        for batch in batches:
            ladder = kernel_ladder.Ladder(hw, batch, context)
            if first:
                print("\n".join(kernel_ladder.format_sources(ladder)))
                first = False
            print()
            print("\n".join(kernel_ladder.format_ladder(ladder)))
            winners = ", ".join(f"{op} {e}" for op, e in ladder.winners.items())
            print(f"Fastest engine: {winners}")


# CLI: breakdown, --profiles (Table 3) or --ladder
def main(argv: list[str] | None = None) -> None:
    """Print the breakdown, the profiles or the kernel ladder for the chosen batches and contexts."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batches", type=int, nargs="+", help="default 1 and 64; 1 for --profiles")
    parser.add_argument("--contexts", type=int, nargs="+", help="default 1,024 and 4,096; 1,024 for --profiles")
    parser.add_argument(
        "--ladder",
        action="store_true",
        help="print the kernel optimization ladder (kernel_ladder.py) instead",
    )
    parser.add_argument(
        "--profiles",
        action="store_true",
        help="print the step under each step-cost profile (data/step_costs) instead",
    )
    parser.add_argument(
        "--tp", type=int, default=TP, help="tensor-parallel degree for --profiles"
    )
    args = parser.parse_args(argv)
    hw = HardwareContext.load(ROOT / "data")
    if args.ladder:
        print_ladder(hw, args.batches or [1, 64], args.contexts or [1024, 4096])
        return
    if args.profiles:
        print("Table 3: one Qwen3-32B decode step on a B200 node under each fixed-cost profile")
        print("  full HBM = 8 stacks (8 TB/s) per GPU, half HBM = 4 stacks (4 TB/s)")
        print("  full HBM step = HBM reads + fixed, and fixed = launches + all-reduces + compute beyond memory time")
        print("  slowdown = half HBM step / full HBM step: halving HBM doubles only the HBM reads")
        for context in args.contexts or [1024]:
            for batch in args.batches or [1]:
                print()
                parts = profile_parts(hw, batch, context, args.tp)
                print("\n".join(format_profiles(batch, context, parts, args.tp)))
        print("\nSmaller fixed cost leaves HBM reads a bigger share of the step, so halving HBM costs more.")
        return
    args.batches, args.contexts = args.batches or [1, 64], args.contexts or [1024, 4096]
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
