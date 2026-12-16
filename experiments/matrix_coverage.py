"""Experiments for built mechanisms that no earlier experiment ran.

Each reuses the systems, traces and loads of the closest earlier experiment,
whose cells serve as its control, so only the new arm runs. Experiments that
measure SLO capacity run E2's or E3C's load grid (capacity_loads).

* DRAM: CXL memory expanders and host-DRAM tiers against SSDs and HBF at
  the same HBM; controls E2 (drop-in) and E3C (asynchronous saves).
* BUDGET: SLO capacity under the DWPD write budget, holding SSD and HBF
  writes to a five-year life; controls E2 with EXTRA (drop-in), and SCEN's
  base arms on traceA and coder (write-back with reuse).
* E6D: dense (Qwen3-32B) feed-forward weights held in HBF; control E2.
* E6P: weights in HBF without prefetch; controls E6 and E6D.
* AGXW: second-hit admission and write-back with reuse on the closed-loop
  WEKA agent trees; control AGX.
* E4D: E4's flash eviction and admission with blocking (drop-in) writes.
* E6Z, E6R: MoE routing skew beyond Zipf 1 and more EPLB copies; control E6.
* SMOKEX: every arm above except AGXW once on the 400-request window.
* NOTIER: a node with no offload tier (admission "never"); control E2.
* WIDTH: 8H+SSD4 and 4H+SSD4 at tensor-parallel width 1; control E2.
* ROOMBW: the half package's KV room and HBM bandwidth one at a time; control E2.
"""

from __future__ import annotations

from cells import cell, renamed
from matrix_moe import EPLB, EXPECTED, MOE_LOADS, ROUTING, ZIPF, weights_in_hbf
from matrix_robust import (
    AGX_CONCURRENCY,
    AGX_SYSTEMS,
    SYSTEMS,
    WEKA_CLOSED,
    agentx_args,
)
from systems import DEFAULT, POLICIES, ROOM_BW, System, cxl, dram, hbf

FULL_HBM_CODER = (0.9, 1.0, 1.2)  # as EXTRA and E3C give full-HBM systems


def capacity_loads(trace: str, system, policy: str) -> tuple:
    """The load grid E2 with EXTRA (drop-in) or E3C (async) gives a system.

    ``policy`` names a systems.POLICIES entry. Every policy with asynchronous
    saves, the write-back ones included, gets E3C's grid.
    """
    from matrix import LOADS  # matrix imports this module

    loads = LOADS[trace]
    if trace == "coder" and system.hbm_stacks == 8:
        loads += FULL_HBM_CODER  # full-HBM systems sustain coder above 0.8x
    if POLICIES[policy].get("save_async") and trace == "thinking":
        loads = tuple(x for x in loads if x <= 1.0)  # E3C: saturated by 1x
    return loads


def dram_systems():
    """The DRAM arms at 8 and at 4 HBM stacks per GPU.

    CXL8 is 8 expanders of 256 GiB per node, as much as DRAM2T. DRAM1T is
    half of a DGX B200's 2 TB of host memory, and DRAM2T all of it (the 4 TB
    option leaves room for the host). DRAM1T above SSD4 is the hierarchy of
    Mooncake and SGLang HiCache; above 4F it asks whether HBF still helps
    behind host DRAM.
    """
    systems = []
    for hbm in (8, 4):
        systems += [
            cxl(hbm, 8),
            dram(hbm, 1),
            dram(hbm, 2),
            dram(hbm, 1, DEFAULT[f"{hbm}H+SSD4"]),
            dram(hbm, 1, DEFAULT[f"{hbm}H+4F"]),
        ]
    return systems


def DRAM():
    """DRAM as a competitor: CXL expanders and host DRAM against SSDs and HBF.

    The experiments size host DRAM at one block (memory_capacity_blocks 1 in
    systems.kv_transfer_config), as HBF Sucks? does, so KV moves between the
    GPU and flash. These arms give the store a real host-memory tier or a CXL
    tier instead. Drop-in and asynchronous saves over E2's and E3C's grids;
    the SSD4 and 4F systems of E2 and E3C are the controls.
    """
    from matrix import TRACES

    return [
        cell("DRAM", system, policy, trace=trace, load=load)
        for system in dram_systems()
        for policy in ("dropin", "async")
        for trace in TRACES
        for load in capacity_loads(trace, system, policy)
    ]


LIFE_YEARS = 5  # analysis/cost.py amortizes flash over five years
TLC_PE = 3_300  # the hbf_sucks preset's TLC endurance (HBF Sucks? Table 3(c))


def budget_arms():
    """(system, DWPD budget) pairs that hold each tier to LIFE_YEARS.

    The CM7-V's 3 DWPD rating covers 5 years of its rated 3.2 TB, so the
    budget is the rating scaled to LIFE_YEARS (the store states it on the
    rated capacity). HBF has no DWPD rating: P/E cycles over LIFE_YEARS give
    the drive writes per day of the modeled capacity, 100,000 / 1,825 = 54.8
    for the SLC stack and 3,300 / 1,825 = 1.81 for a TLC stack.
    """
    from tokensim_hbf.presets import PRESETS

    ssd = PRESETS["kioxia_cm7v"]["dwpd_rating"] * 5 / LIFE_YEARS
    slc = PRESETS["hbfsim_mbzuai"]["pe_cycles"] / (365 * LIFE_YEARS)
    arms = [(DEFAULT["8H+SSD4"], ssd)]
    for hbm in (4, 8):
        arms.append((DEFAULT[f"{hbm}H+4F"], slc))
        tlc = renamed(hbf(hbm, 4, pe_cycles=TLC_PE), f"{hbm}H+4F-tlc")
        arms.append((tlc, TLC_PE / (365 * LIFE_YEARS)))
    return arms


def BUDGET():
    """DWPD write budget: what SLO capacity remains when flash writes must last five years?

    E3's systems with drop-in saves over E2's grid with EXTRA, and with
    write-back with reuse over E3C's grid (capacity_loads), so each arm gives
    an SLO capacity under its budget. MID lies past SLO capacity in 12 of the
    20 E2 cells, where a budget would only move a collapsed queue. E2 with
    EXTRA is the drop-in control. Write-back with reuse has an unbudgeted
    capacity control on traceA and coder only, in SCEN's base and 8H+SSD4
    arms; E3 runs it at LOW and MID. The SLC HBF budget lies above every HBF
    write rate of E2's committed cells (at most 23.6 DWPD, 8H+4F on traceB at
    2x), so it checks that a loose budget changes nothing. The SSD budget and
    the TLC budget lie below most of them and bind.
    """
    from matrix import TRACES

    cells = []
    for system, dwpd in budget_arms():
        for name in ("dropin", "writeback-reuse"):
            policy = {**POLICIES[name], "write_budget_dwpd": dwpd}
            for trace in TRACES:
                for load in capacity_loads(trace, system, name):
                    cells.append(
                        cell(
                            "BUDGET",
                            system,
                            policy,
                            trace=trace,
                            load=load,
                            label=f"{name}-life{LIFE_YEARS}y",
                        )
                    )
    return cells


def E6D():
    """Dense FFN weights in HBF: does freeing HBM for KV outweigh slower reads?

    Qwen3-32B keeps attention and embeddings in HBM and moves half or all of
    its feed-forward weights to the package's HBF stacks, which also hold the
    KV tier (share_stacks). Drop-in saves and E2's grid, so E2's cells of the
    same systems are the fraction-0 control.
    """
    from matrix import TRACES

    return [
        cell(
            "E6D",
            system,
            trace=trace,
            load=load,
            hbf_weights=weights_in_hbf(system, fraction),
            label=f"w{int(100 * fraction)}",
        )
        for system in (DEFAULT["4H+4F"], DEFAULT["2H+6F"], DEFAULT["8H+4F"])
        for fraction in (0.5, 1.0)
        for trace in TRACES
        for load in capacity_loads(trace, system, "dropin")
    ]


def E6P():
    """Weight prefetch off: what does one HBF read latency per layer and step cost?

    HBFWeightPlacement prefetches by default, so E6 and E6D read weights
    without a per-layer latency. These arms turn prefetch off: E6's weights
    arms at E6's loads, and the dense all-in-HBF arms of E6D on E6D's grid,
    so each dense arm is the prefetch-off twin of an E6D w100 arm and gives
    an SLO capacity.
    """
    from matrix import TRACES

    cells = []
    for system, fraction in (
        (DEFAULT["4H+4F"], 0.5),
        (DEFAULT["4H+4F"], 1.0),
        (DEFAULT["2H+6F"], 1.0),
        (DEFAULT["8H+4F"], 1.0),
    ):
        weights = {**weights_in_hbf(system, fraction), "prefetch": False}
        for load in MOE_LOADS:
            cells.append(
                cell(
                    "E6P",
                    system,
                    "writeback-reuse",
                    model="qwen3-235b",
                    load=load,
                    extra=ROUTING + EPLB,
                    hbf_weights=weights,
                    label=f"w{int(100 * fraction)}-noprefetch",
                )
            )
    for system in (DEFAULT["4H+4F"], DEFAULT["2H+6F"], DEFAULT["8H+4F"]):
        weights = {**weights_in_hbf(system, 1.0), "prefetch": False}
        for trace in TRACES:
            for load in capacity_loads(trace, system, "dropin"):
                cells.append(
                    cell(
                        "E6P",
                        system,
                        trace=trace,
                        load=load,
                        hbf_weights=weights,
                        label="w100-noprefetch",
                    )
                )
    return cells


def AGXW():
    """Agent trees in closed loop: second-hit admission and write-back with reuse.

    Do the two write-saving policies of E3 keep AGX's capacity in concurrent
    trees with fewer flash writes? AGX's systems, concurrencies and replay;
    AGX's drop-in and asynchronous cells are the controls. The WEKA trees
    come from experiments/traces/weka_closed.py.
    """
    return [
        cell(
            "AGXW",
            SYSTEMS[name],
            policy,
            trace="weka-closed",
            extra=agentx_args(concurrency),
            label=f"c{concurrency}",
            external=WEKA_CLOSED,
            concurrency=concurrency,
        )
        for name in AGX_SYSTEMS
        for policy in ("selective", "writeback-reuse")
        for concurrency in AGX_CONCURRENCY
    ]


def E4D():
    """E4 with blocking writes: does the best eviction and admission rule change?

    E4's systems, rules, traces and loads, with each policy's save_async
    removed (drop-in saves).
    """
    from matrix import E4

    return [
        cell(
            "E4D",
            c["system"],
            {k: v for k, v in c["policy"].items() if k != "save_async"},
            trace=c["trace"],
            load=c["load"],
            label=c["label"],
        )
        for c in E4()
    ]


ZIPF_S = (1.2, 1.5, 2.0)


def zipf(s: float) -> list[str]:
    return ["--moe_routing_distribution", "zipf", "--moe_zipf_s", f"{s:g}"] + EXPECTED


def E6Z():
    """MoE routing beyond Zipf 1: placement and experts in HBF under heavier skew.

    E6's placement comparison (8H+SSD4, loads 0.5 and 0.875) at Zipf
    exponents 1.2, 1.5 and 2, and 4H+4F with none, half or all of its routed
    experts in HBF (EPLB, write-back with reuse, as E6) at the same loads and
    at exponent 1, which E6 runs for placement only.
    """
    cells = []
    for s in ZIPF_S:
        for strategy in ("linear", "round_robin", "eplb"):
            placement = (
                EPLB
                if strategy == "eplb"
                else ["--expert_placement_strategy", strategy]
            )
            for load in (0.5, 0.875):
                cells.append(
                    cell(
                        "E6Z",
                        DEFAULT["8H+SSD4"],
                        model="qwen3-235b",
                        load=load,
                        extra=zipf(s) + placement,
                        label=f"place-{strategy}-zipf{s:g}",
                    )
                )
    system = DEFAULT["4H+4F"]
    for s in (1.0,) + ZIPF_S:
        for fraction in (None, 0.5, 1.0):
            for load in (0.5, 0.875):
                cells.append(
                    cell(
                        "E6Z",
                        system,
                        "writeback-reuse",
                        model="qwen3-235b",
                        load=load,
                        extra=zipf(s) + EPLB,
                        hbf_weights=weights_in_hbf(system, fraction),
                        label=f"w{int(100 * (fraction or 0))}-zipf{s:g}",
                    )
                )
    return cells


def E6R():
    """More EPLB copies: do 16, 32 or 64 redundant experts even out the GPUs' load?

    E6's EPLB placement arm (8H+SSD4, measured and Zipf-1 routing, loads 0.5
    and 0.875) with more redundant experts. 128 experts plus the copies must
    divide over 8 GPUs, so the counts are multiples of 8.
    """
    cells = []
    for routing, suffix in ((ROUTING, ""), (ZIPF, "-zipf1")):
        for copies in (16, 32, 64):
            placement = EPLB[:-1] + [str(copies)]
            for load in (0.5, 0.875):
                cells.append(
                    cell(
                        "E6R",
                        DEFAULT["8H+SSD4"],
                        model="qwen3-235b",
                        load=load,
                        extra=routing + placement,
                        label=f"eplb{copies}{suffix}",
                    )
                )
    return cells


def SMOKEX():
    """Smoke test of the coverage experiments: each arm once on 400 requests.

    One cell per distinct arm of E6D, DRAM, BUDGET, E4D, E6Z, E6R and E6P on
    SMOKE's window at load 1. AGXW is left out: its closed-loop replay needs
    the WEKA trees. Cells with EPLB placement need PyTorch (the eplb extra)
    and carry ``eplb: true``.
    """
    cells, seen = [], set()
    for build in (E6D, DRAM, BUDGET, E4D, E6Z, E6R, E6P):
        for c in build():
            # Labels name everything an arm sets apart from trace and load.
            name = dict.fromkeys((c["experiment"], c["policy_name"], c["label"]))
            arm = (c["model"], c["system"].name, *name)
            if arm in seen:
                continue
            seen.add(arm)
            extra = c["extra_args"]
            cells.append(
                cell(
                    "SMOKEX",
                    c["system"],
                    c["policy"],
                    model=c["model"],
                    trace="smoke",
                    window=0,
                    extra=extra,
                    label="-".join(p for p in name if p),
                    hbf_weights=c.get("hbf_weights"),
                    eplb="eplb" in extra,
                )
            )
    return cells


# NOTIER's loads: the two points of E2's grid with EXTRA on each side of the
# no-tier node's 95% crossing, so the analysis interpolates between them.
NOTIER_LOADS = {
    "traceA": (1.75, 2),
    "traceB": (1.75, 2),
    "coder": (0.8, 0.9),
    "thinking": (0.5, 0.75),
}


def NOTIER():
    """A node with no offload tier: 8 HBM stacks, at E2's loads around its crossings.

    The store admits no block (policy "off": admission_policy "never"), so no
    step saves or loads KV and the GPU's prefix cache is the only cache. E2's
    8H+SSD4 and 8H+4F are the controls.
    """
    from matrix import TRACES

    system = System(name="8H", hbm_stacks=8, tier="none")
    return [
        cell(
            "NOTIER",
            system,
            "off",
            trace=t,
            load=x,
        )
        for t in TRACES
        for x in capacity_loads(t, system, "dropin")
        if x in NOTIER_LOADS[t]
    ]


# WIDTH's loads: each arm's 95% crossing at width 1, pooled over replicas 0 to
# 2, lies between the two (the last bracket of a bisection over loads).
WIDTH_LOADS = {
    ("traceA", "8H+SSD4", "dropin"): (3.9731, 4.0462),
    ("traceA", "4H+SSD4", "dropin"): (1.4027, 1.4264),
    ("coder", "8H+SSD4", "dropin"): (1.4251, 1.4514),
    ("coder", "4H+SSD4", "dropin"): (0.4374, 0.4812),
    ("traceA", "8H+SSD4", "async"): (4.8214, 4.9054),
    ("traceA", "4H+SSD4", "async"): (1.4772, 1.5044),
    ("coder", "8H+SSD4", "async"): (1.5825, 1.6087),
    ("coder", "4H+SSD4", "async"): (0.4374, 0.4812),
}


def WIDTH():
    """Qwen3-32B at tensor-parallel width 1: eight one-GPU replicas a node.

    A cell runs one replica (``tp`` 1) on its share of the trace (``replica``,
    run.replica_trace) with a GPU's share of the tier. Replicas 0 to 2 run, and
    a node's SLO share at a load is theirs weighted by requests. E2's 8H+SSD4
    and 4H+SSD4 are the controls at width 8.
    """
    return [
        cell(
            "WIDTH",
            DEFAULT[name],
            policy,
            trace=trace,
            load=x,
            label=f"tp1_r{r}",
            tp=1,
            replica=r,
        )
        for (trace, name, policy), loads in WIDTH_LOADS.items()
        for x in loads
        for r in range(3)
    ]


# ROOMBW's loads on traceA: each arm's 95% crossing lies between the two (the
# last bracket of a bisection over loads 0.05 apart).
ROOMBW_LOADS = {
    "8H+SSD4": (1.65, 1.7),
    "4H+SSD4": (1.35, 1.4),
    "4H+SSD4bw800": (1.6, 1.65),
    "8H+SSD4bw400": (1.4, 1.45),
}


def ROOMBW():
    """The half package's two changes one at a time, on traceA with drop-in saves.

    4H+SSD4bw800 keeps the half package's 96 GiB at full HBM bandwidth (8 TB/s)
    and 8H+SSD4bw400 the full 192 GiB at half bandwidth (4 TB/s). 8H+SSD4 and
    4H+SSD4 run at the same load spacing, so the four capacities compare.
    """
    systems = {**DEFAULT, **ROOM_BW}
    return [
        cell("ROOMBW", systems[name], "dropin", trace="traceA", load=x)
        for name, loads in ROOMBW_LOADS.items()
        for x in loads
    ]
