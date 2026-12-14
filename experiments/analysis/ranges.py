"""Range figures: each headline result with its floor, ceiling and center.

``fig_ranges_capacity`` sets each system's SLO capacity over 8H+SSD4 on the
four Bailian traces, with drop-in writes (E2, E2B) and asynchronous writes
(E3C). Each row runs from the floor to the ceiling over the traces, with one
open dot per trace and the geometric mean as a filled dot.
``fig_ranges_drivers`` asks what moves 8H+4F's capacity gain over 8H+SSD4.
One row per factor shows the gain at each level of that factor with the rest
at the base: the four traces, the two write timings, the five-year SSD write
budget (BUDGET), the latency model (MEAS), the five HBF parameter sets (SCEN)
and one HBF parameter at a time (TORNADO). The last two ran on traceA and
coder only, so they take one row per trace and center on the Base set.
``fig_ranges_cost`` shows the break-even HBF price of 8H+4F and 4H+4F over
the 27 GPU, SSD and HBM3e price sets of ``table_cost_sensitivity``, centered
on the base prices. A set where flash never pays off has no break-even.
``table_ranges`` writes t_ranges, the numbers behind all three figures.

The shaded band marks a change of at most 5%, the low end of the smallest
effect the load grid can detect in a capacity ratio (0.05 to 0.08,
pre-registered in experiments/final-runs-2026-12-11.md). Color gives the
memory tier, blue for SSDs and aqua for HBF. The system colors of the other
figures fail the normal-vision check when five of them sit in adjacent rows.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import cost
from .common import (
    INK,
    MUTED,
    STYLE,
    TRACES,
    capacity_table,
    round_up,
    save,
    write_table,
)
from .coverage import budget_capacities
from .package import geometric_mean
from .robust import measured_capacity
from .scenario_sets import SETS, scenario_capacities, tornado_arms
from .token_cost import GPU_COSTS, PRICE_FACTORS, price

BASELINE = "8H+SSD4"
CAPACITY_ROWS = ("8H+4F", "8H+SSD16", "4H+4F", "4H+SSD4", "2H+6F")
SSD_COLOR = STYLE["8H+SSD4"][0]
HBF_COLOR = STYLE["4H+4F"][0]
BAND = "#efefef"
RESOLUTION = 0.05  # in ratio; the gain figure shades the same band in percent
SCEN_TRACES = ("traceA", "coder")
COST_SYSTEMS = ("8H+4F", "4H+4F")
POLICIES = {"dropin": "drop-in", "async": "asynchronous"}
PCT = "\\%"
GEOMEAN_FACTORS = ("Write timing", "SSD write budget", "Latency model")
LABEL = 6.5  # point size of the labels on the marks; 6 at the smallest
LEGEND = dict(
    frameon=False,
    loc="outside upper center",
    fontsize=6.5,
    columnspacing=1.4,
    handlelength=1.6,
    handletextpad=0.5,
)


class Span(NamedTuple):
    """Floor, ceiling and center of a set of results, with the results themselves."""

    floor: float
    floor_at: str
    ceiling: float
    ceiling_at: str
    center: float
    values: dict


def tier_color(system: str) -> str:
    return HBF_COLOR if "F" in system.split("+", 1)[1] else SSD_COLOR


def trace_ratios(caps, system, base=BASELINE, traces=TRACES):
    """{trace: capacity of ``system`` over ``base``} where neither side is censored."""
    out = {}
    for trace in traces:
        a, b = caps.get((system, trace)), caps.get((base, trace))
        if a and b and b[0] > 0 and not a[1] and not b[1]:
            out[trace] = a[0] / b[0]
    return out


def span(values, center=None):
    """The Span of {label: value}, NaN left out; the center defaults to the geometric mean."""
    values = {k: v for k, v in values.items() if not math.isnan(v)}
    if not values:
        return None
    lo = min(values, key=values.get)
    hi = max(values, key=values.get)
    mid = geometric_mean(values.values()) if center is None else center
    return Span(values[lo], lo, values[hi], hi, mid, values)


def capacity_spans(caps, async_caps):
    """{(policy, system): Span} of SLO capacity over 8H+SSD4 across the traces."""
    out = {}
    for policy, arm in (("dropin", caps or {}), ("async", async_caps or {})):
        for system in CAPACITY_ROWS:
            found = span(trace_ratios(arm, system))
            if found:
                out[(policy, system)] = found
    return out


def one_trace(caps, system, trace, base=BASELINE):
    """Capacity over ``base`` on one trace, NaN when missing or censored."""
    return trace_ratios(caps, system, base, (trace,)).get(trace, math.nan)


def driver_rows(rows, caps, async_caps):
    """[(factor, Span, labeled)] of 8H+4F's capacity over 8H+SSD4, one row each.

    ``labeled`` rows name the levels at their floor and ceiling. The parameter
    rows ran on one trace each and center on the Base set.
    """
    system = "8H+4F"

    def mean(arm):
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
    arms = tornado_arms(rows)
    full = sorted(n for n, (hbm, _, _) in arms.items() if hbm == 8)
    # TORNADO arms share SCEN's 8H+SSD4, as table_tornado does.
    torn = {**scen, **capacity_table(rows, "TORNADO", full, traces=SCEN_TRACES)}
    sets, singles = [], []
    for trace in SCEN_TRACES:
        base = one_trace(scen, f"{system}-base", trace)
        levels = {s: one_trace(scen, f"{system}-{s}", trace) for s in SETS}
        found = span(levels, center=base)
        if found and len(found.values) == len(SETS):
            sets.append((f"Parameter sets, {trace}", found, False))
        ends = {n.removeprefix(f"{system}-"): one_trace(torn, n, trace) for n in full}
        found = span({**ends, "base": base}, center=base)
        if found and full:
            singles.append((f"One parameter, {trace}", found, False))
    return out + sets + singles


def price_set(gpu, ssd, hbm) -> str:
    return f"GPU ${gpu:.2f}/h, SSD x{ssd:g}, HBM x{hbm:g}"


def cost_rows(points):
    """[(system, policy, Span or None, sets without a break-even, sets)].

    The Span runs over the price sets with a break-even price and centers on
    the base prices; a set where flash never pays off counts as none.
    """
    out = []
    for system in COST_SYSTEMS:
        for policy in POLICIES:
            levels = {}
            for gpu in GPU_COSTS:
                for ssd in PRICE_FACTORS:
                    for hbm in PRICE_FACTORS:
                        point = (points or {}).get((policy, system, gpu, ssd, hbm))
                        if point:
                            p_star = point[0]
                            levels[price_set(gpu, ssd, hbm)] = (
                                p_star if p_star > 0 else math.nan
                            )
            if not levels:
                continue
            base = levels.get(price_set(cost.GPU_HOUR_USD, 1.0, 1.0), math.nan)
            none = sum(math.isnan(v) for v in levels.values())
            out.append((system, policy, span(levels, center=base), none, len(levels)))
    return out


def dot_range(ax, y, values, color, center=math.nan):
    """A line from floor to ceiling, an open dot per value and a filled center dot."""
    line = dict(color=color, linewidth=1.6, solid_capstyle="round", zorder=3)
    ax.plot([min(values), max(values)], [y, y], **line)
    ring = dict(facecolor="white", edgecolor=color, linewidth=0.9, zorder=4)
    ax.scatter(values, [y] * len(values), s=13, **ring)
    if not math.isnan(center):
        fill = dict(color=color, edgecolor="white", linewidth=1.0, zorder=5)
        ax.scatter([center], [y], s=34, **fill)


def tidy(ax, labels, top=0.4):
    n = len(labels)
    ax.set_ylim(-0.6, n - 1 + top)
    ax.set_yticks(range(n), labels[::-1])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)


def column(ax, x, labels, header):
    """Text in a column at data ``x``, one entry per row from the top, under a header."""
    n = len(labels)
    for i, text in enumerate(labels):
        ax.text(x, n - 1 - i, text, va="center", fontsize=LABEL, color=INK)
    ax.text(x, n - 0.45, header, va="bottom", fontsize=LABEL, color=MUTED)


def fig_ranges_capacity(spans):
    if not spans:
        return
    panels = (
        ("dropin", "Drop-in: each step waits for its writes"),
        ("async", "Asynchronous: writes run in the background"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.15), sharey=True)
    for ax, (policy, title) in zip(axes, panels):
        ax.axvspan(1 - RESOLUTION, 1 + RESOLUTION, color=BAND, linewidth=0, zorder=0)
        ax.axvline(1.0, color=MUTED, linewidth=0.8, zorder=1)
        texts = []
        for i, system in enumerate(CAPACITY_ROWS):
            found = spans.get((policy, system))
            y = len(CAPACITY_ROWS) - 1 - i
            if not found:
                texts.append("n/a")
                continue
            values = list(found.values.values())
            dot_range(ax, y, values, tier_color(system), found.center)
            texts.append(
                f"{found.center:.2f} ({found.floor:.2f} to {found.ceiling:.2f})"
            )
        column(ax, 1.3, texts, "mean (floor to ceiling)")
        ax.set_title(title, loc="left", color=INK, pad=4)
        ax.set_xlim(0.38, 1.66)
        ax.set_xticks([0.4, 0.6, 0.8, 1.0, 1.2])
        ax.spines["bottom"].set_bounds(0.38, 1.25)
        ax.set_xlabel(f"SLO capacity relative to {BASELINE}")
        tidy(ax, CAPACITY_ROWS, top=0.95)
    dot = dict(linestyle="", marker="o")
    marks = [
        Line2D([], [], color=HBF_COLOR, linewidth=1.6, label="HBF tier"),
        Line2D([], [], color=SSD_COLOR, linewidth=1.6, label="SSD tier"),
        Line2D(
            [],
            [],
            **dot,
            ms=5,
            color=MUTED,
            mec="white",
            label="geometric mean over the traces",
        ),
        Line2D([], [], **dot, ms=3.5, mfc="white", mec=MUTED, label="one trace"),
        Patch(color=BAND, label=f"within 5% of {BASELINE}"),
    ]
    fig.legend(handles=marks, ncol=5, **LEGEND)
    save(fig, "f_ranges_capacity")


def gain(ratio: float) -> float:
    return 100 * (ratio - 1)


def fig_ranges_drivers(factors):
    if not factors:
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.axvspan(-100 * RESOLUTION, 100 * RESOLUTION, color=BAND, linewidth=0, zorder=0)
    ax.axvline(0.0, color=MUTED, linewidth=0.8, zorder=1)
    n = len(factors)
    for i, (_, found, labeled) in enumerate(factors):
        y = n - 1 - i
        values = [gain(v) for v in found.values.values()]
        center = math.nan if math.isnan(found.center) else gain(found.center)
        dot_range(ax, y, values, HBF_COLOR, center)
        if labeled:
            # Each level's name sits above its dot, running away from the line.
            above = dict(va="bottom", fontsize=LABEL - 0.5, color=MUTED)
            ax.text(
                gain(found.floor) + 0.6, y + 0.16, found.floor_at, ha="right", **above
            )
            ax.text(
                gain(found.ceiling) - 0.6,
                y + 0.16,
                found.ceiling_at,
                ha="left",
                **above,
            )
    column(
        ax,
        31,
        [f"{gain(f.floor):.1f} to {gain(f.ceiling):.1f}" for _, f, _ in factors],
        "floor to ceiling (%)",
    )
    ax.text(
        0.0,
        -0.55,
        "within 5%",
        ha="center",
        va="bottom",
        fontsize=LABEL - 0.5,
        color=MUTED,
    )
    ax.set_xlim(-8, 46)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.spines["bottom"].set_bounds(-8, 27)
    ax.set_xlabel(f"Capacity gain of 8H+4F over {BASELINE} (%)", loc="left")
    tidy(ax, [name for name, _, _ in factors], top=0.6)
    save(fig, "f_ranges_drivers")


def fig_ranges_cost(costs):
    if not costs:
        return
    fig, ax = plt.subplots(figsize=(3.4, 1.85))
    low, high = min(cost.HBF_PRICE_SWEEP), max(cost.HBF_PRICE_SWEEP)
    ax.axvspan(low, high, color=BAND, linewidth=0, zorder=0)
    central = cost.HBF_CENTRAL_USD_PER_GB
    ax.axvline(central, color=MUTED, linewidth=0.8, zorder=1)
    ax.set_xscale("log")
    labels, texts = [], []
    small = dict(fontsize=LABEL - 0.5, color=MUTED)
    for i, (system, policy, found, none, sets) in enumerate(costs):
        y = len(costs) - 1 - i
        labels.append(f"{system}, {POLICIES[policy]}")
        if not found:
            texts.append(f"none in all {sets}")
            ax.text(
                0.12,
                y,
                "never breaks even",
                va="center",
                zorder=4,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8),
                **small,
            )
            continue
        dot_range(ax, y, list(found.values.values()), tier_color(system), found.center)
        if none:
            texts.append(f"{price(found.center)} (none in {none} of {sets})")
        else:
            texts.append(
                f"{price(found.center)} ({price(found.floor)} to {price(found.ceiling)})"
            )
    n = len(costs)
    column(ax, 75, texts, "base prices (range)")
    top = dict(va="bottom", fontsize=LABEL - 0.5, color=MUTED)
    ax.text(central * 1.08, n - 0.45, f"${central:.2f} assumed", ha="left", **top)
    ax.text(low * 1.05, n - 0.45, "swept", ha="left", **top)
    ax.set_xlim(0.1, 1200)
    ticks = [0.1, 0.3, 1, 3, 10, 30]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.spines["bottom"].set_bounds(0.1, 60)
    ax.set_xlabel("Break-even HBF price ($/GB, log scale)", loc="left")
    tidy(ax, labels, top=0.6)
    save(fig, "f_ranges_cost")


def table_ranges(spans, factors, costs):
    """t_ranges: floor, ceiling and center of every row in the three figures."""
    out = []
    order = {k: i for i, k in enumerate(CAPACITY_ROWS)}
    for (policy, system), found in sorted(
        spans.items(), key=lambda kv: (kv[0][0] != "dropin", order[kv[0][1]])
    ):
        out.append(
            ["capacity", f"{system}, {POLICIES[policy]}", "geometric mean"]
            + cells(found, "{:.3f}")
        )
    for name, found, _ in factors:
        kind = "none" if math.isnan(found.center) else "base"
        out.append(["8H+4F gain", name, kind] + cells(found, "{:.3f}"))
    for system, policy, found, none, sets in costs:
        label = f"{system}, {POLICIES[policy]}"
        if found:
            out.append(
                ["break-even $/GB", label, f"base prices; none in {none} of {sets}"]
                + cells(found, "{:.2f}")
            )
        else:
            out.append(
                ["break-even $/GB", label, f"none in {sets} of {sets}"] + ["n/a"] * 6
            )
    write_table(
        "t_ranges",
        [
            "Figure",
            "Row",
            "Center",
            "Floor",
            "Floor at",
            "Ceiling",
            "Ceiling at",
            "Center value",
            "Points",
        ],
        out,
        tex=False,
    )
    return out


def cells(found, fmt):
    center = "n/a" if math.isnan(found.center) else fmt.format(found.center)
    return [
        fmt.format(found.floor),
        found.floor_at,
        fmt.format(found.ceiling),
        found.ceiling_at,
        center,
        str(len(found.values)),
    ]


def range_numbers(factors, costs):
    """The report's macros for the drivers and break-even figures.

    A swing is the ceiling minus the floor of 8H+4F's gain, in percentage
    points.
    """
    values = {}
    rows = {name: found for name, found, _ in factors}

    def swing(found):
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
        values["RANGEPARAMS"] = f"{round_up(max(params), 1):.1f}"
    for system, policy, _, none, sets in costs:
        if (system, policy) == ("4H+4F", "dropin"):
            values["COSTFOURNONE"] = f"{none} of {sets}"
    return values


def range_figures(rows, caps, async_caps, cost_points):
    """Write the three range figures and t_ranges; returns the report's macros."""
    spans = capacity_spans(caps, async_caps)
    factors = driver_rows(rows, caps, async_caps) if caps else []
    costs = cost_rows(cost_points)
    fig_ranges_capacity(spans)
    fig_ranges_drivers(factors)
    fig_ranges_cost(costs)
    table_ranges(spans, factors, costs)
    return range_numbers(factors, costs)
