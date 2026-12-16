"""SCEN and TORNADO: how far HBF's parameter range moves SLO capacity.

``table_scenarios`` gives 4H+4F's and 8H+4F's SLO capacity over 8H+SSD4 for
each whole parameter set of experiments/scenarios.csv, with drop-in saves and
with write-back with reuse, on traceA and coder. Its spread is the largest
minus the smallest capacity over the five sets, relative to the Base set's.
``table_tornado`` moves one parameter at a time to each end of its range with
the rest at Base. Its swing is the largest minus the smallest capacity over
both ends and Base, relative to 8H+SSD4's capacity with the same saves. An end
equal to Base does not run (scenarios.tornado), so Base stands in for it.
``fig_scenarios`` plots the first table.
"""

from __future__ import annotations

import math


from .common import capacity_table, write_table
from .coverage import SAVES, ratio

SETS = ("base", "min", "max", "optimistic", "pessimistic")
POLICIES = ("dropin", "writeback-reuse")
TRACES = ("traceA", "coder")
BASELINE = "8H+SSD4"
HBM = (8, 4)
PCT = "\\%"


def scenario_capacities(rows):
    systems = [BASELINE] + [f"{h}H+4F-{s}" for h in HBM for s in SETS]
    return {
        p: capacity_table(rows, "SCEN", systems, policy=p, traces=TRACES)
        for p in POLICIES
    }


def table_scenarios(rows):
    """Capacity over 8H+SSD4 per parameter set; returns the spreads by policy."""
    caps = scenario_capacities(rows)
    out, spreads = [], {p: [] for p in POLICIES}
    for hbm in HBM:
        for policy in POLICIES:
            for trace in TRACES:
                base = caps[policy].get((BASELINE, trace))
                cells = [
                    ratio(caps[policy].get((f"{hbm}H+4F-{s}", trace)), base)
                    for s in SETS
                ]
                values = [v for _, v in cells]
                spread = math.nan
                if not any(math.isnan(v) for v in values):
                    spread = (max(values) - min(values)) / values[0]
                    spreads[policy].append(spread)
                out.append(
                    [f"{hbm}H+4F", SAVES[policy], trace]
                    + [t for t, _ in cells]
                    + ["n/a" if math.isnan(spread) else f"{100 * spread:.1f}%"]
                )
    write_table(
        "t_scenarios",
        ["System", "Saves", "Trace", *(s.capitalize() for s in SETS), "Spread"],
        out,
        tex=False,
    )
    return spreads


def scenario_numbers(rows):
    """Write the scenario tables and figure and return the report's macros."""
    spreads = table_scenarios(rows)
    values = {}
    every = [s for p in POLICIES for s in spreads[p]]
    if every:
        values["SCENSPREAD"] = f"{100 * max(every):.1f}{PCT}"
    return values
