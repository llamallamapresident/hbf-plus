"""Device parameter scenarios at SLO capacity (experiments/scenarios.csv).

The HBF stack's parameters come from sources that disagree, so these
experiments ask how far the package comparison moves across their range.
SCEN runs whole parameter sets, and TORNADO changes one parameter at a time.
Both run 4H+4F and 8H+4F with drop-in saves and with write-back with reuse,
on traceA and coder, over E2's load grid for those traces (with EXTRA's coder
loads for the full-HBM systems), so each arm gives an SLO capacity.

8H+SSD4 runs once, under SCEN, because the scenarios change only the HBF
stack. TORNADO's center is SCEN's ``base`` arm, which it does not repeat.
"""

from __future__ import annotations

from cells import cell, renamed
from matrix_robust import CODER_EXTRA
from scenarios import tornado, whole_set
from systems import DEFAULT, hbf

HBM_STACKS = (4, 8)  # per GPU, each beside 4 HBF stacks
HBF_STACKS = 4
POLICIES = ("dropin", "writeback-reuse")
TRACES = ("traceA", "coder")
BASELINE = "8H+SSD4"

# Whole sets that run. Max and Pessimistic as drafted cannot deliver their
# stated read rates: their power budgets sustain less at their read energies
# (power-bound at 426.7 and 33.3 GB/s per stack), so whole_set raises for
# them. They join SCEN once their values in scenarios.csv deliver their stated
# rates; tests/test_experiments_scenarios.py checks both lists against the
# table.
SCEN_SETS = ("base", "min", "optimistic")
HELD_SETS = ("max", "pessimistic")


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
    return [
        cell(experiment, system, policy, trace=trace, load=load)
        for system in systems
        for policy in POLICIES
        for trace in TRACES
        for load in loads(system, trace)
    ]


def SCEN():
    """Whole HBF device sets from scenarios.csv: how far each package's SLO capacity moves.

    Each set in SCEN_SETS is a full column of scenarios.csv. 8H+SSD4 is the
    baseline the capacity ratios divide by.
    """
    systems = [DEFAULT[BASELINE]]
    for name in SCEN_SETS:
        systems += scenario_systems(name, whole_set(name))
    return grid_cells("SCEN", systems)


def TORNADO():
    """One HBF parameter at its min and its max, the rest at base: which moves SLO capacity most.

    The 16 settings of scenarios.tornado(). Power budget and energy per bit
    act only through the power bound, so their settings lower the delivered
    rates on purpose, and so does a rate above what the base power budget
    sustains. Each cell's offload profile records the bound that binds.
    """
    systems = []
    for setting in tornado():
        systems += scenario_systems(setting.name, setting.overrides)
    return grid_cells("TORNADO", systems)
