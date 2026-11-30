"""The experiment matrix. Each function returns the cells of one experiment.

Every comparison changes one knob against a named control. Main experiments
replay the full two-hour Bailian traces, as HBF Sucks? does, because flash
only matters once reuse outlives the GPU's KV cache. Load is a multiplier on
the trace's own arrival rate (timestamps divided by the load). The load grids
bracket each trace's saturation point, found by the CAL experiment.
WINDOWS repeats the headline comparison on five non-overlapping 20-minute
windows of traceA to give intervals across workload samples.
"""

from __future__ import annotations

from systems import (
    DEFAULT,
    PAPER,
    PAPER_FIXED,
    POLICIES,
    STRONG_SSD,
    System,
    hbf,
    hbf_read_bandwidth_per_gpu,
    DEVICE_MODEL,
    NO_DEVICE_MODEL,
)

GIB = 1 << 30
TRACES = ("traceA", "traceB", "coder", "thinking")
# Loads bracketing each trace's saturation (CAL): coder saturates below its
# native rate, thinking near 1.3x, traceA and traceB near 1.8x.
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


def renamed(system: System, name: str, **changes) -> System:
    return System(**{**system.__dict__, "name": name, **changes})


def cell(
    experiment,
    system,
    policy="dropin",
    *,
    model="qwen3-32b",
    trace="traceA",
    window="full",
    load=1.0,
    extra=None,
    label=None,
    **fields,
):
    policy_options = dict(POLICIES[policy]) if isinstance(policy, str) else dict(policy)
    policy_name = policy if isinstance(policy, str) else label
    parts = [model, trace, f"w{window}", f"x{load:g}", system.name, policy_name]
    if label and isinstance(policy, str):
        parts.append(label)
    return {
        "experiment": experiment,
        "id": "_".join(str(p) for p in parts).replace("+", "p"),
        "model": model,
        "trace": trace,
        "window": window,
        "full_trace": window == "full",
        "load": load,
        "system": system,
        "policy": policy_options,
        "policy_name": policy_name,
        "label": label,
        "extra_args": list(extra or []),
        **fields,
    }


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


def CAL():
    """Calibration: where each trace saturates (one 20-minute window, two systems)."""
    return [
        cell("CAL", DEFAULT[name], load=load, trace=trace, window=1)
        for trace in TRACES
        for name in ("8H+SSD4", "4H+4F")
        for load in (1, 2, 3, 4, 6, 8)
    ]


def CALMOE():
    """Calibration for the MoE model (Qwen3-235B-A22B, EP8, Zipf routing, EPLB)."""
    return [
        cell(
            "CALMOE",
            DEFAULT[name],
            model="qwen3-235b",
            load=load,
            trace="traceA",
            window=1,
            extra=ZIPF + EPLB,
        )
        for name in ("8H+SSD4", "4H+4F")
        for load in (0.25, 0.5, 1, 2)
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
    """The media-latency sweep (k = 3.75) on the corrected paper tier and on 4H+4F."""
    cells = []
    for base in (
        PAPER_FIXED["paper-HBF2-rank-batch"],
        PAPER_FIXED["paper-HBF2-rank-batch-device"],
    ):
        for read_us, write_us in ((8, 80), (30, 300)):
            sweep = renamed(
                base,
                f"{base.name}-{read_us}us",
                tier_overrides={"read_latency_us": read_us, "write_latency_us": write_us},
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


# E4 ran before the coder grid was extended; coder at 0.4x is below every
# HBF system's saturation point, so E4 keeps it.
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


EXPERIMENTS = {
    f.__name__: f
    for f in (SMOKE, CAL, CALMOE, E1, E1C, E1M, E2, E2B, E3, E4, E5, E6, E6B, WINDOWS)
}


def SUPP():
    """Supplement: the low-load coder and thinking cells added after the first launch, and E6B."""
    new = {"coder": (0.1, 0.15, 0.2), "thinking": (0.2, 0.3, 0.4)}
    cells = [
        c
        for build in (E1, E1C, E2, E2B, E3)
        for c in build()
        if c["load"] in new.get(c["trace"], ())
    ]
    return cells + E6B()


EXPERIMENTS["SUPP"] = SUPP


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


EXPERIMENTS["EXTRA"] = EXTRA


def BLOCK():
    """Block granularity (extension): traceA paged and shared at 16, 128 and 512 tokens.

    The 128- and 512-token traces come from experiments/traces/coarsen.py and
    run with a matching --block_size, as in HBF Sucks? Section 7.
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


EXPERIMENTS["BLOCK"] = BLOCK


def ABL():
    """Device-model ablation: each piece added in turn, from TokenSim's timing to the full model."""
    steps = (
        ("none", NO_DEVICE_MODEL),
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
                    cells.append(cell("ABL", system, trace=trace, load=load))
    return cells


EXPERIMENTS["ABL"] = ABL

# Public traces converted by experiments/traces/ (dataset/external/), capped
# to a 128K context. Each is a different kind of serving: chat with documents
# (Mooncake conversation), a tool-using agent (Mooncake toolagent), human-driven
# coding agents (FreeInference) and Claude Code with subagents (WEKA).
EXTERNAL = {
    "conversation": "mooncake/mooncake_conversation_blksz_16.jsonl",
    "toolagent": "mooncake/mooncake_toolagent_blksz_16.jsonl",
    "freeinference": "freeinference_agentic/freeinference_agentic_20260706T10_2h_ctx128k_blksz_16.jsonl",
    "weka": "weka_062126/weka_062126_lanes64_ctx128k_h11-13_blksz_16.jsonl",
}
CALX_LOADS = {
    "conversation": (0.5, 1, 1.5, 2, 3),
    "toolagent": (0.5, 1, 1.5, 2, 3),
    "freeinference": (1, 2, 4, 8, 16),
    "weka": (1, 2, 4, 8, 16),
}


def CALX():
    """Calibration for the public traces: where each saturates."""
    return [
        cell("CALX", DEFAULT[name], trace=trace, load=load, external=path)
        for trace, path in EXTERNAL.items()
        for name in ("8H+SSD4", "4H+4F")
        for load in CALX_LOADS[trace]
    ]


EXPERIMENTS["CALX"] = CALX

# Grids from CALX under the long-context SLO: the Mooncake traces saturate
# below half their native rate, WEKA near it, FreeInference near 8x.
XLOADS = {
    "conversation": (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1),
    "toolagent": (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1),
    "freeinference": (2, 4, 5, 6, 7, 8, 10, 12),
    "weka": (0.2, 0.35, 0.5, 0.65, 0.8, 1, 1.5),
}
XLOW = {"conversation": 0.2, "toolagent": 0.2, "freeinference": 4, "weka": 0.5}
XMID = {"conversation": 0.4, "toolagent": 0.4, "freeinference": 8, "weka": 1}


def X1():
    """Public traces: package organization, drop-in policy."""
    done = {(c["system"].name, c["trace"], c["load"]) for c in CALX()}
    return [
        cell("X1", system, trace=trace, load=load, external=path)
        for system in list(DEFAULT.values()) + list(STRONG_SSD.values())
        for trace, path in EXTERNAL.items()
        for load in XLOADS[trace]
        if (system.name, trace, load) not in done
    ]


def X2():
    """Public traces: write policies on SSD and HBF systems."""
    return [
        cell("X2", system, policy, trace=trace, load=load, external=path)
        for system in (DEFAULT["8H+SSD4"], DEFAULT["4H+4F"], DEFAULT["8H+4F"])
        for policy in ("async", "selective", "writeback", "writeback-reuse")
        for trace, path in EXTERNAL.items()
        for load in (XLOW[trace], XMID[trace])
    ]


EXPERIMENTS["X1"] = X1
EXPERIMENTS["X2"] = X2
