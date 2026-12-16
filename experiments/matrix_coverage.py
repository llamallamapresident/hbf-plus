"""Experiments for built mechanisms that no earlier experiment ran.

Each reuses the systems, traces and loads of the closest earlier experiment,
whose cells serve as its control, so only the new arm runs. Experiments that
measure SLO capacity run E2's or E3C's load grid (capacity_loads).

* DRAM: CXL memory expanders and host-DRAM tiers against SSDs and HBF at
  the same HBM; controls E2 (drop-in) and E3C (asynchronous saves).
* BUDGET: SLO capacity under the DWPD write budget, holding SSD and HBF
  writes to a five-year life; controls E2 with EXTRA (drop-in), and SCEN's
  base arms on traceA and coder (write-back with reuse).
* NOTIER: a node with no offload tier (admission "never"); control E2.
"""

from __future__ import annotations

from cells import cell, renamed
from systems import DEFAULT, POLICIES, System, cxl, dram, hbf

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
