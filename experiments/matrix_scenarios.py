"""SCEN: whole HBF device parameter sets from experiments/scenarios.csv, at SLO capacity.
4H+4F and 8H+4F with drop-in and write-back with reuse on traceA and coder over E2's grid; 8H+SSD4 is the baseline.
"""

from __future__ import annotations

from cells import cell, renamed
from matrix_robust import CODER_EXTRA
from scenarios import whole_set
from systems import DEFAULT, hbf

HBM_STACKS = (4, 8)  # per GPU, each beside 4 HBF stacks
HBF_STACKS = 4
POLICIES = ("dropin", "writeback-reuse")
TRACES = ("traceA", "coder")
BASELINE = "8H+SSD4"

# Every column of scenarios.csv. Max (a stress set) sustains 426.7 GB/s of reads at 30 pJ/bit against 1,600
# stated; Pessimistic's 20 W sustain 112.5 GB/s at 20 pJ/bit. HELD_SETS: sets whose stated rates a bound caps
# (whole_set raises for them); tests/test_experiments_scenarios.py checks both lists.
SCEN_SETS = ("base", "min", "max", "optimistic", "pessimistic")
HELD_SETS = ()


def loads(system, trace: str) -> tuple:
    """E2's grid for the trace, with EXTRA's coder loads above 0.8x for full HBM."""
    from matrix import LOADS  # matrix imports this module

    extra = CODER_EXTRA if trace == "coder" and system.hbm_stacks == 8 else ()
    return LOADS[trace] + extra


def scenario_systems(name: str, overrides: dict) -> list:
    """4H+4F and 8H+4F with the stack's per-stack overrides, named after the setting."""
    return [
        renamed(hbf(h, HBF_STACKS, **overrides), f"{h}H+{HBF_STACKS}F-{name}")
        for h in HBM_STACKS
    ]


def grid_cells(experiment: str, systems: list) -> list[dict]:
    """Cells for every system, policy, trace and load of the grid."""
    return [
        cell(experiment, system, policy, trace=trace, load=load)
        for system in systems
        for policy in POLICIES
        for trace in TRACES
        for load in loads(system, trace)
    ]


def SCEN():
    """Whole HBF device sets from scenarios.csv: how far each package's SLO capacity moves.
    Max is a stress set that runs at the rates its bounds leave it; the others deliver their stated rates.
    """
    systems = [DEFAULT[BASELINE]]
    for name in SCEN_SETS:
        systems += scenario_systems(name, whole_set(name))
    return grid_cells("SCEN", systems)
