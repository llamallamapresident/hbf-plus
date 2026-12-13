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

import matplotlib.pyplot as plt

from .common import MUTED, STYLE, capacity_table, save, select, write_table
from .coverage import SAVES, ratio
from .package import geometric_mean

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
    out, spreads, curve = [], {p: [] for p in POLICIES}, {}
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
                    curve.setdefault((hbm, policy), []).append(values)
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
    fig_scenarios(curve)
    return spreads


def tornado_arms(rows):
    """{system: (hbm, parameter, end)} for every TORNADO system."""
    arms = {}
    for system in {r["system"] for r in select(rows, experiment="TORNADO")}:
        stacks, rest = system.split("-", 1)
        parameter, end = rest.rsplit("-", 1)
        arms[system] = (int(stacks.split("H")[0]), parameter, end)
    return arms


def table_tornado(rows):
    """Each parameter's ends over 8H+SSD4 and its swing; returns the swings."""
    arms = tornado_arms(rows)
    scen = scenario_capacities(rows)
    out, swings = [], []
    for hbm in HBM:
        for policy in POLICIES:
            caps = capacity_table(
                rows, "TORNADO", sorted(arms), policy=policy, traces=TRACES
            )
            for trace in TRACES:
                base = scen[policy].get((BASELINE, trace))
                center = ratio(scen[policy].get((f"{hbm}H+4F-base", trace)), base)
                group = []
                parameters = sorted({p for h, p, _ in arms.values() if h == hbm})
                for parameter in parameters:
                    names = {e: f"{hbm}H+4F-{parameter}-{e}" for e in ("min", "max")}
                    ends = {
                        e: ratio(caps.get((name, trace)), base)
                        for e, name in names.items()
                        if name in arms
                    }
                    values = [v for _, v in ends.values()] + [center[1]]
                    if any(math.isnan(v) for v in values):
                        swing = math.nan
                    else:
                        swing = max(values) - min(values)
                        swings.append(swing)
                    group.append(
                        [
                            f"{hbm}H+4F",
                            SAVES[policy],
                            trace,
                            parameter,
                            center[0],
                            *(ends[e][0] if e in ends else "Base" for e in names),
                            "n/a" if math.isnan(swing) else f"{100 * swing:.1f}%",
                        ]
                    )
                group.sort(key=lambda r: -float(r[-1].rstrip("%").replace("n/a", "0")))
                out += group
    write_table(
        "t_tornado",
        [
            "System",
            "Saves",
            "Trace",
            "Parameter",
            "Base",
            "Min end",
            "Max end",
            "Swing",
        ],
        out,
        tex=False,
    )
    return swings


def fig_scenarios(curve):
    """Capacity over 8H+SSD4 for each parameter set, geometric mean of traceA and coder."""
    if not curve:
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    xs = range(len(SETS))
    for (hbm, policy), per_trace in sorted(curve.items()):
        system = f"{hbm}H+4F"
        color, marker = STYLE[system]
        ys = [geometric_mean(col) for col in zip(*per_trace)]
        ax.plot(
            xs,
            ys,
            color=color,
            marker=marker,
            linestyle="-" if policy == "dropin" else (0, (3, 2)),
            label=f"{system}, {SAVES[policy]}",
        )
    ax.axhline(1.0, color=MUTED, linewidth=0.8)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([s.capitalize() for s in SETS])
    ax.set_xlabel("HBF parameter set (experiments/scenarios.csv)")
    ax.set_ylabel(f"SLO capacity vs {BASELINE}")
    ax.set_ylim(0.7, 1.2)
    # The lines sit near 0.8, 1.0 and 1.15, so the legend goes in the gap.
    ax.legend(
        frameon=False, fontsize=6, ncol=2, loc="center", bbox_to_anchor=(0.5, 0.43)
    )
    save(fig, "f_scenarios")


def scenario_numbers(rows):
    """Write the scenario tables and figure and return the report's macros."""
    spreads = table_scenarios(rows)
    swings = table_tornado(rows)
    values = {}
    every = [s for p in POLICIES for s in spreads[p]]
    if every:
        values["SCENSPREAD"] = f"{100 * max(every):.1f}{PCT}"
    if swings:
        values["TORNADOSWING"] = f"{100 * max(swings):.1f}{PCT}"
    return values
