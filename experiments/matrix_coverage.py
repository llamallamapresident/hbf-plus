"""Experiments for built mechanisms that no earlier experiment ran.

Each reuses the systems, traces and loads of the closest earlier experiment,
whose cells serve as its control, so only the new arm runs. Experiments that
measure SLO capacity run E2's or E3C's load grid (capacity_loads).

* DRAM: CXL memory expanders and host-DRAM tiers against SSDs and HBF at
  the same HBM; controls E2 (drop-in) and E3C (asynchronous saves).
"""

from __future__ import annotations

from cells import cell
from systems import DEFAULT, cxl, dram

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
