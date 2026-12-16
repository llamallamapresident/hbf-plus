"""Category 6: how far the device, the HBF parameter set and the latency model move the results (E5, SCEN, MEAS).

Writes t_sensitivity, t_scenarios, t_measured and t_ranges (Figure 1's rows plus the driver rows here);
returns SCENSPREAD, MEASGAIN, MEASGAINANALYTICAL and RANGETRACES, RANGEFACTORS, RANGEPARAMS.
"""

from __future__ import annotations

import math

from .common import (
    BASELINE,
    SAVES,
    TRACES,
    at_most,
    capacity_ratios,
    capacity_table,
    geometric_mean,
    num,
    ratio,
    select,
    trace_ratios,
    write_table,
)
from .package import capacity_spans, span, table_ranges
from .writes import POLICY_LABEL, budget_capacities

PCT = "\\%"
# E5: one stack parameter at a time on 4H+4F, by knob: (variant, value).
KNOBS = {
    "read GB/s per stack": [
        ("rd25", 25),
        ("rd66", 66),
        ("rd131", 131),
        ("base", 262),
        ("rd1000", 1000),
    ],
    "write GB/s per stack": [("wr3.5", 3.5), ("base", 14), ("wr56", 56)],
    "read latency (us)": [("base", 4), ("lat12", 12), ("lat30", 30), ("lat100", 100)],
}
SETS = ("base", "min", "max", "optimistic", "pessimistic")  # columns of scenarios.csv
SCEN_POLICIES = ("dropin", "writeback-reuse")
SCEN_TRACES = ("traceA", "coder")
SCEN_HBM = (8, 4)
MEAS_RATIOS = ("8H+4F", "8H+SSD16")
MEAS_POLICIES = {"MEAS": "dropin", "MEASA": "async"}
LABELS = ("vllm", "analytical")  # measured kernel tables, analytical model
POLICY_NAMES = {"dropin": "drop-in", "async": "async"}
GEOMEAN_FACTORS = ("Write timing", "SSD write budget", "Latency model")


def table_sensitivity(rows):
    """t_sensitivity: 4H+4F's mean latency with one stack parameter changed (E5)."""
    cells = select(rows, experiment="E5")
    table = []
    for knob, variants in KNOBS.items():
        for policy in ("dropin", "writeback-reuse"):
            for trace in ("traceA", "coder"):
                base = select(cells, system="4H+4F-base", policy=policy, trace=trace)
                for name, _ in variants:
                    cell = select(cells, system=f"4H+4F-{name}", policy=policy, trace=trace)
                    if cell and base:
                        table.append(
                            [
                                knob,
                                name,
                                POLICY_LABEL[policy],
                                trace,
                                f"{num(cell[0]['e2e_mean_s']):.2f}",
                                f"{num(cell[0]['ttft_p99_s']):.2f}",
                            ]
                        )
    write_table(
        "t_sensitivity",
        ["knob", "variant", "policy", "trace", "E2E (s)", "p99 TTFT (s)"],
        table,
    )


def scenario_capacities(rows):
    """SCEN capacities by policy: 8H+SSD4 and 8H+4F and 4H+4F under each parameter set."""
    systems = [BASELINE] + [f"{h}H+4F-{s}" for h in SCEN_HBM for s in SETS]
    return {
        p: capacity_table(rows, "SCEN", systems, policy=p, traces=SCEN_TRACES)
        for p in SCEN_POLICIES
    }


def table_scenarios(rows):
    """t_scenarios: capacity over 8H+SSD4 per parameter set; returns SCENSPREAD.

    A spread is the largest minus the smallest capacity over the sets, over the Base set's.
    """
    caps = scenario_capacities(rows)
    out, spreads = [], []
    for hbm in SCEN_HBM:
        for policy in SCEN_POLICIES:
            for trace in SCEN_TRACES:
                base = caps[policy].get((BASELINE, trace))
                cells = [
                    ratio(caps[policy].get((f"{hbm}H+4F-{s}", trace)), base) for s in SETS
                ]
                values = [v for _, v in cells]
                spread = math.nan
                if not any(math.isnan(v) for v in values):
                    spread = (max(values) - min(values)) / values[0]
                    spreads.append(spread)
                out.append(
                    [f"{hbm}H+4F", SAVES[policy], trace]
                    + [t for t, _ in cells]
                    + ["n/a" if math.isnan(spread) else f"{100 * spread:.1f}%"]
                )
    write_table(
        "t_scenarios",
        ["System", "Saves", "Trace", *(s.capitalize() for s in SETS), "Spread"],
        out,
    )
    return {"SCENSPREAD": f"{100 * max(spreads):.1f}{PCT}"} if spreads else {}


def measured_capacity(rows, experiment, label):
    """SLO capacity per (system, trace) for one arm of MEAS or MEASA."""
    arm = select(rows, experiment=experiment, label=label)
    policy = MEAS_POLICIES[experiment]
    return capacity_table(arm, experiment, ("8H+SSD4",) + MEAS_RATIOS, policy=policy)


def ratio_cell(caps, system, trace) -> str:
    """A system's capacity over 8H+SSD4's on one trace as text, starred when either is censored."""
    a, b = caps.get((system, trace)), caps.get(("8H+SSD4", trace))
    if not a or not b or b[0] <= 0:
        return "n/a"
    return f"{a[0] / b[0]:.2f}" + ("*" if a[1] or b[1] else "")


def measured_rows(arms, policy):
    """t_measured rows of one write timing: per trace, then the geometric mean; also the means."""
    out, means = [], {}
    for trace in TRACES:
        base = [arms[lab].get((BASELINE, trace)) for lab in LABELS]
        shift = (
            f"{base[0][0] / base[1][0]:.2f}" + ("*" if base[0][1] or base[1][1] else "")
            if all(base) and base[1][0] > 0
            else "n/a"
        )
        out.append(
            [POLICY_NAMES[policy], trace]
            + [ratio_cell(arms[lab], s, trace) for s in MEAS_RATIOS for lab in LABELS]
            + [shift]
        )
    row = [POLICY_NAMES[policy], "geometric mean"]
    for system in MEAS_RATIOS:
        for lab in LABELS:
            values = capacity_ratios(arms[lab], system)
            means[(policy, system, lab)] = geometric_mean(values) if values else math.nan
            row.append(f"{means[(policy, system, lab)]:.2f}" if values else "n/a")
    out.append(row + [""])
    return out, means


def table_measured(rows):
    """t_measured: capacity ratios under vLLM's measured B200 kernels and the analytical model.

    Returns MEASGAIN and MEASGAINANALYTICAL (8H+4F over 8H+SSD4, drop-in).
    """
    out, means = [], {}
    for experiment, policy in MEAS_POLICIES.items():
        arms = {lab: measured_capacity(rows, experiment, lab) for lab in LABELS}
        if all(arms.values()):
            found, found_means = measured_rows(arms, policy)
            out += found
            means.update(found_means)
    if not out:
        return {}
    write_table(
        "t_measured",
        [
            "Policy",
            "Trace",
            "8H+4F measured",
            "8H+4F analytical",
            "8H+SSD16 measured",
            "8H+SSD16 analytical",
            "8H+SSD4 measured over analytical",
        ],
        out,
    )
    values = {}
    for name, label in (("MEASGAIN", "vllm"), ("MEASGAINANALYTICAL", "analytical")):
        value = means.get(("dropin", "8H+4F", label), math.nan)
        values[name] = f"{value:.2f}" if not math.isnan(value) else "n/a"
    return values


def one_trace(caps, system, trace, base=BASELINE):
    """Capacity over ``base`` on one trace, NaN when missing or censored."""
    return trace_ratios(caps, system, base, (trace,)).get(trace, math.nan)


def driver_rows(rows, caps, async_caps):
    """[(factor, Span, labeled)]: the range of 8H+4F's capacity over 8H+SSD4 under each driver.
    ``labeled`` rows name the levels at floor and ceiling; parameter rows ran on one trace and center on Base.
    """
    system = "8H+4F"

    def mean(arm):
        """The geometric mean over traces of the arm's ratio."""
        values = trace_ratios(arm, system)
        return geometric_mean(values.values()) if values else math.nan

    plain = mean(caps or {})
    budget, _ = budget_capacities(rows)
    factors = [
        ("Workload (4 traces)", trace_ratios(caps or {}, system)),
        ("Write timing", {"async": mean(async_caps or {}), "drop-in": plain}),
        ("SSD write budget", {"budget": mean(budget["dropin"]), "none": plain}),
        (
            "Latency model",
            {
                "measured": mean(measured_capacity(rows, "MEAS", "vllm")),
                "formula": mean(measured_capacity(rows, "MEAS", "analytical")),
            },
        ),
    ]
    out = []
    for name, levels in factors:
        found = span(levels, center=math.nan)
        if found and len(found.values) == len(levels):
            out.append((name, found, True))
    scen = scenario_capacities(rows)["dropin"]
    sets = []
    for trace in SCEN_TRACES:
        base = one_trace(scen, f"{system}-base", trace)
        levels = {s: one_trace(scen, f"{system}-{s}", trace) for s in SETS}
        found = span(levels, center=base)
        if found and len(found.values) == len(SETS):
            sets.append((f"Parameter sets, {trace}", found, False))
    return out + sets


def gain(ratio: float) -> float:
    """A capacity ratio as a gain in percent."""
    return 100 * (ratio - 1)


def range_numbers(factors):
    """The RANGE* macros: each driver's swing, ceiling minus floor of 8H+4F's gain in percentage points."""
    values = {}
    rows = {name: found for name, found, _ in factors}

    def swing(found):
        """Ceiling minus floor of the gain, in percentage points."""
        return gain(found.ceiling) - gain(found.floor)

    workload = rows.get("Workload (4 traces)")
    if workload:
        values["RANGETRACES"] = (
            f"{gain(workload.floor):.1f} to {gain(workload.ceiling):.1f}{PCT}"
        )
    others = [swing(rows[n]) for n in GEOMEAN_FACTORS if n in rows]
    if others:
        values["RANGEFACTORS"] = f"{min(others):.1f} to {max(others):.1f}"
    params = [swing(found) for _, found, labeled in factors if not labeled]
    if params:
        values["RANGEPARAMS"] = at_most(max(params), 1)
    return values


def results(rows, caps, async_caps):
    """Write this category's tables and t_ranges; return its macros."""
    table_sensitivity(rows)
    values = table_scenarios(rows)
    values.update(table_measured(rows))
    factors = driver_rows(rows, caps, async_caps) if caps else []
    table_ranges(capacity_spans(caps, async_caps), factors)
    values.update(range_numbers(factors))
    return values
