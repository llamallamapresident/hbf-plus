"""The experiment matrix. Each function returns the cells of one experiment.

Every comparison changes one knob against a named control. Main experiments
replay the full two-hour Bailian traces, as HBF Sucks? does, because flash
only matters once reuse outlives the GPU's KV cache. Load is a multiplier on
the trace's own arrival rate (timestamps divided by the load). Each trace's
load grid brackets its saturation load, past which the systems stop meeting
the SLO (see LOADS). EXTRA adds coder loads for the systems that saturate
above coder's grid and files its cells under E1, E1C, E2 and E2B.
WINDOWS repeats the headline comparison on five non-overlapping 20-minute
windows of traceA to give intervals across workload samples. BLOCK and ABL
extend the study to block sizes and the device model, and CALX, X1 and X2
(matrix_public.py) to public traces.

``EXPERIMENTS`` at the end of this file maps each experiment name to its
function, in the order ``run.py --list`` prints them.
"""

from __future__ import annotations

from cells import cell, renamed
from matrix_public import (
    CALX,
    EXTERNAL,
    X1,
    X2,
)  # noqa: F401 (EXTERNAL: analysis/traces.py)
from systems import (
    DEFAULT,
    PAPER,
    PAPER_FIXED,
    STRONG_SSD,
    hbf,
    hbf_read_bandwidth_per_gpu,
    DEVICE_MODEL,
    NO_DEVICE_MODEL,
)

GIB = 1 << 30
TRACES = ("traceA", "traceB", "coder", "thinking")
# Saturation loads: coder saturates below its native rate, thinking near
# 1.3x, traceA and traceB near 1.8x.
LOADS = {
    "traceA": (0.5, 1.0, 1.25, 1.5, 1.75, 2.0),
    "traceB": (0.5, 1.0, 1.25, 1.5, 1.75, 2.0),
    # Full two-hour coder and thinking saturate below their 20-minute windows,
    # so their grids also reach down to 0.1x and 0.2x.
    "coder": (0.1, 0.15, 0.2, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8),
    "thinking": (0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75),
}
LOW = {
    "traceA": 1.0,
    "traceB": 1.0,
    "coder": 0.2,
    "thinking": 0.3,
}  # well below saturation
MID = {
    "traceA": 1.5,
    "traceB": 1.5,
    "coder": 0.5,
    "thinking": 1.0,
}  # just below saturation
MOE_LOADS = (0.25, 0.5, 0.625, 0.75, 0.875, 1.0)
ZIPF = ["--moe_routing_distribution", "zipf", "--moe_zipf_s", "1.0"]
EPLB = ["--expert_placement_strategy", "eplb", "--eplb_redundant_experts", "8"]


def SMOKE():
    """Smoke test: every feature once on a 400-request window."""
    s = DEFAULT
    return [
        cell("SMOKE", PAPER["paper-HBF2"], trace="smoke", window=0),
        cell("SMOKE", s["8H+SSD4"], trace="smoke", window=0),
        cell("SMOKE", s["4H+4F"], "selective", trace="smoke", window=0),
        cell("SMOKE", s["4H+4F"], "writeback-reuse", trace="smoke", window=0),
        cell(
            "SMOKE",
            hbf(8, 4, capacity_bytes=4 * GIB),
            {"offload_eviction_policy": "s3fifo", "save_async": True},
            trace="smoke",
            window=0,
            label="s3fifo-cap4",
        ),
        cell(
            "SMOKE",
            s["2H+6F"],
            model="qwen3-235b",
            trace="smoke",
            window=0,
            hbf_weights={
                "fraction": 1.0,
                "read_bandwidth_bytes_per_s": hbf_read_bandwidth_per_gpu(s["2H+6F"]),
            },
            extra=ZIPF + EPLB,
            label="w100-eplb",
        ),
    ]


def E1():
    """Reproduce HBF Sucks?: paper HBF-2 vs SSD12, and its media-latency sweep."""
    cells = [
        cell("E1", PAPER[name], trace=trace, load=load)
        for trace in TRACES
        for name in ("paper-SSD12", "paper-HBF2")
        for load in LOADS[trace]
    ]
    base = PAPER["paper-HBF2"]
    for read_us, write_us in ((8, 80), (30, 300)):
        sweep = renamed(
            base,
            f"paper-HBF2-{read_us}us",
            tier_overrides={"read_latency_us": read_us, "write_latency_us": write_us},
        )
        cells += [cell("E1", sweep, trace=t, load=MID[t]) for t in TRACES]
    return cells


def E1C():
    """The paper's systems with each fix in turn: rank share, batched I/O, access path, device model."""
    return [
        cell("E1C", system, trace=trace, load=load)
        for system in PAPER_FIXED.values()
        for trace in TRACES
        for load in LOADS[trace]
    ]


def E1M():
    """The media-latency sweep on the corrected paper tier and on 4H+4F.

    The paper sweeps its HBF read and write latencies from 8/80 us to 30/300
    us, a factor k = 30 / 8 = 3.75. The 4H+4F arm scales the HBFSim stack's
    4/75 us by the same k, so HBF Sucks? Eq. 7 gives the fraction of media
    latency exposed in end-to-end time from either pair (analysis/paper.py).
    """
    cells = []
    for base in (
        PAPER_FIXED["paper-HBF2-rank-batch"],
        PAPER_FIXED["paper-HBF2-rank-batch-device"],
    ):
        for read_us, write_us in ((8, 80), (30, 300)):
            sweep = renamed(
                base,
                f"{base.name}-{read_us}us",
                tier_overrides={
                    "read_latency_us": read_us,
                    "write_latency_us": write_us,
                },
            )
            cells += [cell("E1M", sweep, trace=t, load=MID[t]) for t in TRACES]
    for scale in (1.0, 3.75):
        system = renamed(
            hbf(4, 4, read_latency_us=4.0 * scale, write_latency_us=75.0 * scale),
            f"4H+4F-lat{scale:g}x",
        )
        cells += [cell("E1M", system, trace=t, load=MID[t]) for t in TRACES]
    return cells


def E2():
    """Package organization with the default (HBFSim MBZUAI) device, drop-in policy."""
    return [
        cell("E2", system, trace=trace, load=load)
        for system in DEFAULT.values()
        for trace in TRACES
        for load in LOADS[trace]
    ]


def E2B():
    """Fairness control: the package comparison against a 16-drive SSD pool."""
    return [
        cell("E2B", system, trace=trace, load=load)
        for system in STRONG_SSD.values()
        for trace in TRACES
        for load in LOADS[trace]
    ]


def E3():
    """KV write policies on SSD and HBF systems (dropin comes from E2)."""
    systems = [DEFAULT["8H+SSD4"], DEFAULT["4H+4F"], DEFAULT["8H+4F"]]
    return [
        cell("E3", system, policy, trace=trace, load=load)
        for system in systems
        for policy in ("async", "selective", "writeback", "writeback-reuse")
        for trace in TRACES
        for load in sorted({LOW[trace], MID[trace]})
    ]


def E3C():
    """SLO capacity under asynchronous saves: the E2 and E2B comparison with async."""
    systems = list(DEFAULT.values()) + [STRONG_SSD["8H+SSD16"]]
    full_hbm = {"8H+SSD4", "8H+4F", "8H+SSD16"}  # coder capacity above 0.8x
    return [
        cell("E3C", system, "async", trace=trace, load=load)
        for system in systems
        for trace in TRACES
        for load in LOADS[trace]
        + ((0.9, 1.0, 1.2) if trace == "coder" and system.name in full_hbm else ())
        if not (trace == "thinking" and load > 1.0)  # every system saturates by 1x
    ]


def E4():
    """Flash eviction and admission when KV gets only part of the flash."""
    cells = []
    for cap_gib, gc in ((32, "drop"), (128, "drop"), (32, "copy"), (128, "copy")):
        # Overrides are per stack: cap_gib per GPU over its 4 stacks.
        system = renamed(
            hbf(4, 4, capacity_bytes=cap_gib * GIB / 4),
            f"4H+4F-cap{cap_gib}G" + ("-gccopy" if gc == "copy" else ""),
        )
        if gc == "copy":
            system = renamed(
                system, system.name, device=DEVICE_MODEL - {"gc"} | {"gc-copy"}
            )
        for eviction in ("lru", "fifo", "lfu", "arc", "s3fifo"):
            for admission in ("always", "second_hit"):
                policy = {
                    "save_async": True,
                    "offload_eviction_policy": eviction,
                    "offload_admission_policy": admission,
                }
                for trace in ("traceA", "coder"):
                    cells.append(
                        cell(
                            "E4",
                            system,
                            policy,
                            trace=trace,
                            load=E4_LOAD[trace],
                            label=f"{eviction}-{admission}",
                        )
                    )
    return cells


# One load per trace for E4, below every HBF system's saturation point.
E4_LOAD = {"traceA": 1.0, "coder": 0.4}

E5_VARIANTS = {
    # per-stack values; "base" is the HBFSim MBZUAI stack
    "rd25": {
        "seq_read_bandwidth_bytes_per_s": 25e9,
        "random_4k_read_bandwidth_bytes_per_s": 25e9,
    },
    "rd66": {
        "seq_read_bandwidth_bytes_per_s": 66e9,
        "random_4k_read_bandwidth_bytes_per_s": 66e9,
    },
    "rd131": {
        "seq_read_bandwidth_bytes_per_s": 131e9,
        "random_4k_read_bandwidth_bytes_per_s": 131e9,
    },
    "base": {},
    "rd1000": {
        "seq_read_bandwidth_bytes_per_s": 1000e9,
        "random_4k_read_bandwidth_bytes_per_s": 1000e9,
        "power_budget_w": 80.0,
    },
    "wr3.5": {
        "seq_write_bandwidth_bytes_per_s": 3.5e9,
        "random_4k_write_bandwidth_bytes_per_s": 3.5e9,
    },
    "wr56": {
        "seq_write_bandwidth_bytes_per_s": 56e9,
        "random_4k_write_bandwidth_bytes_per_s": 56e9,
        "power_budget_w": 80.0,
    },
    "lat12": {"read_latency_us": 12.0, "write_latency_us": 120.0},
    "lat30": {"read_latency_us": 30.0, "write_latency_us": 300.0},
    "lat100": {"read_latency_us": 100.0, "write_latency_us": 1000.0},
}


# Whole stacks from other HBF simulators and papers (presets.py).
E5_PRESETS = ("hbfsim_ecnu", "consensus_1tbps", "sandisk_1p6", "char_hbf", "hbf_sucks")


def E5():
    """Device sensitivity: one stack parameter at a time, and other sources' stacks."""
    systems = [
        renamed(hbf(4, 4, **overrides), f"4H+4F-{name}")
        for name, overrides in E5_VARIANTS.items()
    ]
    systems += [
        renamed(hbf(4, 4, preset=preset), f"4H+4F-{preset}") for preset in E5_PRESETS
    ]
    return [
        cell("E5", system, policy, trace=trace, load=MID[trace])
        for system in systems
        for policy in ("dropin", "writeback-reuse")
        for trace in ("traceA", "coder")
    ]


def E6():
    """MoE (Qwen3-235B-A22B): EPLB placement and expert weights held in HBF."""
    cells = []
    for strategy in ("linear", "round_robin", "eplb"):
        args = ZIPF + (
            EPLB if strategy == "eplb" else ["--expert_placement_strategy", strategy]
        )
        for load in (0.5, 0.875):
            cells.append(
                cell(
                    "E6",
                    DEFAULT["8H+SSD4"],
                    model="qwen3-235b",
                    load=load,
                    extra=args,
                    label=f"place-{strategy}",
                )
            )
    arms = [
        (DEFAULT["8H+SSD4"], None),
        (DEFAULT["4H+SSD4"], None),
        (DEFAULT["4H+4F"], None),
        (DEFAULT["4H+4F"], 0.5),
        (DEFAULT["4H+4F"], 1.0),
        (DEFAULT["2H+6F"], 1.0),
        (DEFAULT["8H+4F"], 1.0),
    ]
    for system, fraction in arms:
        weights = None
        if fraction is not None:
            weights = {
                "fraction": fraction,
                "read_bandwidth_bytes_per_s": hbf_read_bandwidth_per_gpu(system),
            }
        for load in MOE_LOADS:
            cells.append(
                cell(
                    "E6",
                    system,
                    "writeback-reuse",
                    model="qwen3-235b",
                    load=load,
                    extra=ZIPF + EPLB,
                    hbf_weights=weights,
                    label=f"w{int(100 * (fraction or 0))}",
                )
            )
    return cells


def E6B():
    """MoE weights in HBF with the 1 TB/s consensus stack instead of HBFSim's."""
    cells = []
    for hbm, stacks, fraction in ((4, 4, 0.0), (4, 4, 1.0), (2, 6, 1.0)):
        system = renamed(
            hbf(hbm, stacks, preset="consensus_1tbps"), f"{hbm}H+{stacks}F-consensus"
        )
        weights = None
        if fraction:
            weights = {
                "fraction": fraction,
                "read_bandwidth_bytes_per_s": hbf_read_bandwidth_per_gpu(system),
            }
        for load in MOE_LOADS:
            cells.append(
                cell(
                    "E6B",
                    system,
                    "writeback-reuse",
                    model="qwen3-235b",
                    load=load,
                    extra=ZIPF + EPLB,
                    hbf_weights=weights,
                    label=f"w{int(100 * fraction)}",
                )
            )
    return cells


def WINDOWS():
    """Intervals: the package comparison on five 20-minute traceA windows."""
    return [
        cell("WINDOWS", system, trace="traceA", window=w, load=load)
        for system in DEFAULT.values()
        for load in (1.0, 1.5)
        for w in range(5)
    ]


def EXTRA():
    """Coder loads above 0.8x for the full-HBM systems, whose capacity lies above the first grid."""
    eight = [DEFAULT["8H+SSD4"], DEFAULT["8H+4F"], STRONG_SSD["8H+SSD16"]]
    paper = [PAPER["paper-SSD12"]] + [
        s for name, s in PAPER_FIXED.items() if name.startswith("paper-SSD12")
    ]
    cells = [
        cell("E2" if s in eight[:2] else "E2B", s, trace="coder", load=load)
        for s in eight
        for load in (0.9, 1.0, 1.2)
    ]
    cells += [
        cell("E1" if s.as_printed else "E1C", s, trace="coder", load=load)
        for s in paper
        for load in (0.9, 1.0, 1.2)
    ]
    return cells


def BLOCK():
    """Block granularity (extension): traceA paged and shared at 128 and 512 tokens.

    The 128- and 512-token traces come from experiments/traces/coarsen.py and
    run with a matching --block_size, as in HBF Sucks? Section 7. The
    16-token cells of the comparison are E2's traceA cells, which use the
    same systems and loads.
    """
    cells = []
    for system in (DEFAULT["8H+SSD4"], DEFAULT["4H+4F"], DEFAULT["8H+4F"]):
        for load in LOADS["traceA"]:
            for block in (128, 512):
                cells.append(
                    cell(
                        "BLOCK",
                        system,
                        trace=f"traceA-b{block}",
                        load=load,
                        extra=["--block_size", str(block)],
                        external=f"coarse/traceA_blksz_{block}.jsonl",
                    )
                )
    return cells


def ABL():
    """Device-model ablation: each piece added in turn.

    "base" is the per-rank tier with batched I/O and no device-model piece.
    Each step runs with drop-in saves and with asynchronous saves. Only the
    latter leave programs running when the next step's reads arrive, so only
    they can show reads waiting behind programs ("rw").
    """
    steps = (
        ("base", NO_DEVICE_MODEL),
        ("path", frozenset({"path"})),
        ("overlap", frozenset({"path", "overlap"})),
        ("rw", frozenset({"path", "overlap", "rw"})),
        ("gc", frozenset({"path", "overlap", "rw", "gc"})),
        ("full", DEVICE_MODEL),
        ("gccopy", DEVICE_MODEL - {"gc"} | {"gc-copy"}),
    )
    cells = []
    for name in ("8H+SSD4", "4H+4F", "8H+4F"):
        base = DEFAULT[name]
        for step, device in steps:
            if base.tier == "ssd" and step in {"gc", "full", "gccopy"}:
                continue  # SSD media have no gc or reclaim pieces
            system = renamed(base, f"{name}-dev-{step}", device=device)
            for trace in ("traceA", "coder"):
                for load in (LOW[trace], MID[trace]):
                    for policy in ("dropin", "async"):
                        cells.append(
                            cell("ABL", system, policy, trace=trace, load=load)
                        )
    return cells


EXPERIMENTS = {
    f.__name__: f
    for f in (
        SMOKE,
        E1,
        E1C,
        E1M,
        E2,
        E2B,
        E3,
        E3C,
        E4,
        E5,
        E6,
        E6B,
        WINDOWS,
        EXTRA,
        BLOCK,
        ABL,
        CALX,
        X1,
        X2,
    )
}
