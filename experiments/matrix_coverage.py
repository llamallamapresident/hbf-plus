"""Experiments that run built mechanisms no earlier experiment ran, each against an earlier control.
DRAM: CXL and host-DRAM tiers (controls E2, E3C); BUDGET: capacity under a DWPD write budget (controls E2
with EXTRA, SCEN base); NOTIER: a node with no offload tier (control E2).
"""

from __future__ import annotations

from cells import cell, renamed
from systems import DEFAULT, POLICIES, System, cxl, dram, hbf

FULL_HBM_CODER = (0.9, 1.0, 1.2)  # as EXTRA and E3C give full-HBM systems


def capacity_loads(trace: str, system, policy: str) -> tuple:
    """The load grid a system gets: E2 with EXTRA (drop-in) or E3C (any asynchronous policy).
    ``policy`` names a systems.POLICIES entry.
    """
    from matrix import LOADS  # matrix imports this module

    loads = LOADS[trace]
    if trace == "coder" and system.hbm_stacks == 8:
        loads += FULL_HBM_CODER  # full-HBM systems sustain coder above 0.8x
    if POLICIES[policy].get("save_async") and trace == "thinking":
        loads = tuple(x for x in loads if x <= 1.0)  # E3C: saturated by 1x
    return loads


def dram_systems():
    """The DRAM arms at 8 and 4 HBM stacks per GPU: CXL8 (8 x 256 GiB), DRAM1T and DRAM2T, alone or above a flash tier.
    DRAM2T is a DGX B200's 2 TB of host memory; DRAM1T above SSD4 is the Mooncake and SGLang HiCache hierarchy.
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
    """DRAM as a competitor: CXL expanders and host DRAM against SSDs and HBF, drop-in and async.
    The main runs size host DRAM at one block, as HBF Sucks? does; these arms give the store a real memory tier.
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
    """(system, DWPD budget) pairs that hold each tier to LIFE_YEARS of writes.
    SSD: the CM7-V's 3 DWPD over 5 years, rescaled; HBF: P/E / (365 x LIFE_YEARS), 54.8 for SLC and 1.81 for TLC.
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
    The SLC budget lies above every E2 HBF write rate (at most 23.6 DWPD), so it should change nothing; SSD and TLC bind.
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
    """A node with no offload tier (8 HBM stacks, admission "never") at E2's loads around its crossings.
    The GPU prefix cache is the only cache; E2's 8H+SSD4 and 8H+4F are the controls.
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
