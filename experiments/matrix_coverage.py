"""Experiments for built mechanisms that no earlier experiment ran.

Each reuses the systems, traces and loads of the closest earlier experiment,
whose cells serve as its control, so only the new arm runs. Experiments that
measure SLO capacity run E2's or E3C's load grid (capacity_loads).

* DRAM: CXL memory expanders and host-DRAM tiers against SSDs and HBF at
  the same HBM; controls E2 (drop-in) and E3C (asynchronous saves).
* BUDGET: the DWPD write budget, holding SSD and HBF writes to a five-year
  life; controls E2 (drop-in) and E3 (write-back with reuse).
* E6D: dense (Qwen3-32B) feed-forward weights held in HBF; control E2.
* E6P: weights in HBF without prefetch; controls E6 and E6D.
"""

from __future__ import annotations

from cells import cell, renamed
from matrix_moe import EPLB, MOE_LOADS, ROUTING, weights_in_hbf
from systems import DEFAULT, POLICIES, cxl, dram, hbf

FULL_HBM_CODER = (0.9, 1.0, 1.2)  # as EXTRA and E3C give full-HBM systems


def capacity_loads(trace: str, system, policy: str) -> tuple:
    """The load grid E2 with EXTRA (drop-in) or E3C (async) gives a system."""
    from matrix import LOADS  # matrix imports this module

    loads = LOADS[trace]
    if trace == "coder" and system.hbm_stacks == 8:
        loads += FULL_HBM_CODER  # full-HBM systems sustain coder above 0.8x
    if policy == "async" and trace == "thinking":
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
    """DWPD write budget: what remains when flash writes must last five years?

    SLO attainment and flash hits at the MID loads of E3's systems, with
    drop-in saves (control E2) and write-back with reuse (control E3). The
    SLC HBF budget lies above every HBF write rate of E2 at MID (at most 17.8
    DWPD), so it checks that a loose budget changes nothing. The SSD budget
    and the TLC budget lie below most of them and bind.
    """
    from matrix import MID, TRACES

    cells = []
    for system, dwpd in budget_arms():
        for name in ("dropin", "writeback-reuse"):
            policy = {**POLICIES[name], "write_budget_dwpd": dwpd}
            for trace in TRACES:
                cells.append(
                    cell(
                        "BUDGET",
                        system,
                        policy,
                        trace=trace,
                        load=MID[trace],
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
    arms at E6's loads, and the dense all-in-HBF arms of E6D at MID.
    """
    from matrix import MID, TRACES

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
            cells.append(
                cell(
                    "E6P",
                    system,
                    trace=trace,
                    load=MID[trace],
                    hbf_weights=weights,
                    label="w100-noprefetch",
                )
            )
    return cells
