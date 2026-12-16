"""Category 2: SLO capacity of each package against 8H+SSD4 (E2, E2B, E3C, E2S, E3CS, NOTIER, WINDOWS).

Writes t_capacity, t_capacity_policies, t_splits and Figure 1 (f_ranges_capacity); t_ranges is written with
robustness.py's driver rows. Returns the package, split, window and no-tier macros.
"""

from __future__ import annotations

import math
import statistics
from typing import NamedTuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import prices
from .common import (
    BASELINE,
    INK,
    MUTED,
    TRACES,
    capacity_ratios,
    capacity_table,
    geo_ratio,
    geometric_mean,
    num,
    save,
    select,
    whole_percent,
    write_table,
)
from .cost import median_life, price

PCT = "\\%"
# Packages compared for SLO capacity (E2, E2B, E3C).
SYSTEMS = ("8H+SSD4", "4H+SSD4", "4H+4F", "8H+4F", "2H+6F", "8H+SSD16", "4H+SSD16")
# From all HBM but one to HBFSim's 2H+6F; 4H+4F and 2H+6F come from E2 and E3C.
SPLITS = ("7H+1F", "6H+2F", "5H+3F", "4H+4F", "3H+5F", "2H+6F")
# LaTeX macro stems by HBM stacks (macro names cannot hold digits).
WORDS = {7: "SEVEN", 6: "SIX", 5: "FIVE", 4: "FOUR", 3: "THREE", 2: "TWO"}
# Figure 1's rows, colors and the 5% band below the load grid's resolution.
CAPACITY_ROWS = ("8H+4F", "8H+SSD16", "4H+4F", "4H+SSD4", "2H+6F")
SSD_COLOR = "#257de0"
HBF_COLOR = "#00b894"
BAND = "#efefef"
RESOLUTION = 0.05
POLICIES = {"dropin": "drop-in", "async": "asynchronous"}
LABEL = 6.5  # point size of the labels on the marks
LEGEND = dict(
    frameon=False,
    loc="outside upper center",
    fontsize=6.5,
    columnspacing=1.4,
    handlelength=1.6,
    handletextpad=0.5,
)


def capacity_text(cap) -> str:
    """A capacity in requests/s, starred when censored."""
    return f"{cap[0]:.2f}" + ("*" if cap[1] else "")


def capacities(rows):
    """Drop-in (E2, E2B) and asynchronous (E3C) capacities; writes t_capacity.

    Out: two {(system, trace): (requests/s, censored, cells)} maps.
    """
    caps = capacity_table(rows, ("E2", "E2B"), SYSTEMS)
    async_caps = capacity_table(rows, "E3C", SYSTEMS, policy="async")
    shown = [s for s in SYSTEMS if any((s, t) in caps for t in TRACES)]
    table = [
        [trace]
        + [capacity_text(caps[(s, trace)]) if (s, trace) in caps else "n/a" for s in shown]
        for trace in TRACES
    ]
    write_table("t_capacity", ["trace"] + shown, table)
    return caps, async_caps


def table_capacity_policies(caps, async_caps):
    """t_capacity_policies: each package over 8H+SSD4 with drop-in and with background writes."""
    out = [
        [system, f"{geo_ratio(caps, system):.2f}", f"{geo_ratio(async_caps, system):.2f}"]
        for system in SYSTEMS
        if system != BASELINE and capacity_ratios(async_caps, system)
    ]
    write_table(
        "t_capacity_policies", ["System", "Drop-in", "Asynchronous writes"], out
    )


def package_macros(caps, async_caps):
    """PKGLOSS, MEDIAGAIN, SSDSIXTEENGAIN, HBFTWOLOSS, their ASYNC twins and ASYNCBASEGAIN."""
    values = {
        "PKGLOSS": whole_percent(1 - geo_ratio(caps, "4H+SSD4")),
        "MEDIAGAIN": whole_percent(geo_ratio(caps, "8H+4F") - 1),
        "SSDSIXTEENGAIN": whole_percent(geo_ratio(caps, "8H+SSD16") - 1),
        "HBFTWOLOSS": whole_percent(1 - geo_ratio(caps, "4H+4F")),
    }
    if not async_caps:
        return values
    # Each relative to 8H+SSD4 with the same (asynchronous) writes.
    signed = lambda v: (  # noqa: E731
        f"{100 * v:+.0f}".replace("+", "").replace("-", "$-$") + PCT
    )
    values["ASYNCPKGLOSS"] = whole_percent(1 - geo_ratio(async_caps, "4H+SSD4"))
    values["ASYNCHBFTWOLOSS"] = whole_percent(1 - geo_ratio(async_caps, "4H+4F"))
    values["ASYNCMEDIAGAIN"] = signed(geo_ratio(async_caps, "8H+4F") - 1)
    values["ASYNCSSDSIXTEEN"] = signed(geo_ratio(async_caps, "8H+SSD16") - 1)
    # 8H+SSD4 with background writes over 8H+SSD4 with drop-in.
    base_async = {
        ("8H+SSD4 async", t): async_caps[("8H+SSD4", t)]
        for t in TRACES
        if ("8H+SSD4", t) in async_caps
    }
    values["ASYNCBASEGAIN"] = whole_percent(
        geo_ratio({**caps, **base_async}, "8H+SSD4 async") - 1
    )
    return values


def base_caps_macro(caps):
    """BASECAPS: 8H+SSD4's capacity on each trace, in requests/s."""
    base = [caps[("8H+SSD4", t)][0] for t in TRACES if ("8H+SSD4", t) in caps]
    if len(base) < 2:
        return {"BASECAPS": "n/a"}
    return {"BASECAPS": ", ".join(f"{v:.3g}" for v in base[:-1]) + f" and {base[-1]:.3g}"}


def no_tier_macro(rows, caps):
    """NOTIERGAIN: a node with no offload tier (NOTIER) over 8H+SSD4."""
    notier = capacity_table(rows, "NOTIER", ["8H"], policy="off")
    return {"NOTIERGAIN": whole_percent(geo_ratio({**caps, **notier}, "8H") - 1)}


# Two-sided 95% Student t quantiles by sample size, for intervals across windows.
T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57}


def mean_ci(values):
    """Mean of the non-NaN ``values`` and its 95% t-interval half-width (NaN below two values)."""
    values = [v for v in values if not math.isnan(v)]
    if len(values) < 2:
        return (values[0] if values else math.nan), math.nan
    half = T95.get(len(values), 2.0) * statistics.stdev(values) / math.sqrt(len(values))
    return statistics.fmean(values), half


def window_e2e(cells, system, load):
    """Mean E2E (s) per traceA window of ``system`` at ``load``."""
    at_load = lambda v: num(v) == num(load)  # noqa: E731
    return {
        r["window"]: num(r["e2e_mean_s"])
        for r in select(cells, system=system, load=at_load)
    }


def window_ratios(cells, system, load, base="8H+SSD4"):
    """E2E of ``system`` over ``base`` in each window both ran at ``load``."""
    own = window_e2e(cells, system, load)
    reference = window_e2e(cells, base, load)
    return [own[w] / reference[w] for w in own if w in reference]


def window_macros(rows):
    """WINFOURFOUR, WINEIGHTFOUR: mean-latency change on traceA's five windows, with 95% CI."""
    windows = select(rows, experiment="WINDOWS")
    values = {}
    for name, system in (("WINFOURFOUR", "4H+4F"), ("WINEIGHTFOUR", "8H+4F")):
        mean, half = mean_ci(window_ratios(windows, system, "1"))
        values[name] = (
            f"{100 * abs(mean - 1):.0f}{PCT} ($\\pm${100 * half:.0f}{PCT})"
            if not math.isnan(mean)
            else "n/a"
        )
    return values


def split_layout(name: str) -> tuple[int, int]:
    """HBM and HBF stacks per GPU of a split named ``<h>H+<f>F``."""
    hbm, hbf = name.split("+")
    return int(hbm.rstrip("H")), int(hbf.rstrip("F"))


def split_capacities(rows):
    """Drop-in (E2, E2S) and asynchronous (E3C, E3CS) capacities of 8H+SSD4 and every split."""
    systems = (BASELINE,) + SPLITS
    dropin = capacity_table(rows, ("E2", "E2S"), systems)
    asynchronous = capacity_table(rows, ("E3C", "E3CS"), systems, policy="async")
    return dropin, asynchronous


def split_cost(system, ratio, life, base_life, base_cost):
    """(cost per token over 8H+SSD4's, break-even $/GB) of an HBM/HBF split at a capacity ratio.
    Flash lives come from the drop-in runs for both write timings: background writes change when blocks are written, not which.
    """
    hbm, hbf = split_layout(system)
    node = prices.node_usd_per_hour(
        hbm, hbf, 0, prices.HBF_CENTRAL_USD_PER_GB, flash_life_years=life
    )
    p_star = prices.break_even_hbf_price(
        ratio, hbm, hbf, baseline_flash_life_years=base_life, flash_life_years=life
    )
    return node / ratio / base_cost - 1, p_star


def _break_even(p_star: float) -> str:
    """A break-even HBF price, or ``none`` when no positive price breaks even."""
    return price(p_star) if p_star > 0 else "none"


def _break_even_tex(p_star: float) -> str:
    """A break-even price for the paper, with its dollar sign."""
    return r"\$" + price(p_star) if p_star > 0 else "none"


def _percent(change: float) -> str:
    """A signed whole percentage with a typeset minus sign."""
    return f"{100 * change:+.0f}".replace("-", "$-$") + r"\%"


def split_macros(system, ratio, async_text, token, p_star, async_token, async_p_star):
    """SPLIT<N>CAP, ASYNC, COST, BREAKEVEN, ASYNCCOST and ASYNCBREAKEVEN of one split."""
    word = WORDS[split_layout(system)[0]]
    return {
        f"SPLIT{word}CAP": f"{ratio:.2f}",
        f"SPLIT{word}ASYNC": async_text,
        f"SPLIT{word}COST": _percent(token),
        f"SPLIT{word}BREAKEVEN": _break_even_tex(p_star),
        f"SPLIT{word}ASYNCCOST": _percent(async_token),
        f"SPLIT{word}ASYNCBREAKEVEN": _break_even_tex(async_p_star),
    }


def table_splits(rows):
    """t_splits: capacity and cost of every split of the 8 package sites; returns SPLIT* macros."""
    dropin, asynchronous = split_capacities(rows)
    if not capacity_ratios(dropin, "7H+1F", BASELINE):
        return {}
    base_life = median_life(dropin, BASELINE)
    base_cost = prices.node_usd_per_hour(8, 0, 4, 0.0, flash_life_years=base_life)
    out, macros = [], {}
    for system in SPLITS:
        ratio = geo_ratio(dropin, system)
        if math.isnan(ratio):
            continue
        life = median_life(dropin, system)
        token, p_star = split_cost(system, ratio, life, base_life, base_cost)
        async_ratio = geo_ratio(asynchronous, system)
        async_token, async_p_star = split_cost(
            system, async_ratio, life, base_life, base_cost
        )
        missing = math.isnan(async_ratio)
        out.append(
            [
                system,
                f"{ratio:.2f}",
                "n/a" if missing else f"{async_ratio:.2f}",
                _break_even(p_star),
                "n/a" if missing else _break_even(async_p_star),
                f"{100 * token:+.1f}%",
                "n/a" if missing else f"{100 * async_token:+.1f}%",
            ]
        )
        macros.update(
            split_macros(system, ratio, out[-1][2], token, p_star, async_token, async_p_star)
        )
    write_table(
        "t_splits",
        [
            "System",
            "Drop-in",
            "Asynchronous",
            "Break-even drop-in ($/GB)",
            "Break-even asynchronous ($/GB)",
            "Cost per token drop-in",
            "Cost per token asynchronous",
        ],
        out,
    )
    return macros


class Span(NamedTuple):
    """Floor, ceiling and center of a set of results, with the results themselves."""

    floor: float
    floor_at: str
    ceiling: float
    ceiling_at: str
    center: float
    values: dict


def tier_color(system: str) -> str:
    """The plot color of a system's offload tier: HBF or SSD."""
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
    """Format a horizontal-range panel: one labeled row per entry, top to bottom, no left spine."""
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
    """Figure 1: each package's capacity range over 8H+SSD4, drop-in and asynchronous panels."""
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


def table_ranges(spans, factors):
    """t_ranges: floor, ceiling and center of Figure 1's rows, then the driver rows."""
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
    )
    return out


def cells(found, fmt):
    """A Span as table cells: floor and where, ceiling and where, and the center."""
    center = "n/a" if math.isnan(found.center) else fmt.format(found.center)
    return [
        fmt.format(found.floor),
        found.floor_at,
        fmt.format(found.ceiling),
        found.ceiling_at,
        center,
        str(len(found.values)),
    ]


def results(rows, caps, async_caps):
    """Write this category's tables and Figure 1; return its macros."""
    table_capacity_policies(caps, async_caps)
    fig_ranges_capacity(capacity_spans(caps, async_caps))
    values = package_macros(caps, async_caps)
    values.update(base_caps_macro(caps))
    values.update(window_macros(rows))
    values.update(no_tier_macro(rows, caps))
    values.update(table_splits(rows))
    return values
