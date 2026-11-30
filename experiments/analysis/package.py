"""E2, E2B and WINDOWS: package organization, SLO capacity and window intervals."""

from __future__ import annotations

import math
import statistics

import matplotlib.pyplot as plt

from .common import (
    FIG2_ORDER,
    INK,
    MUTED,
    STYLE,
    SYSTEMS,
    SYSTEMS_ALL,
    TRACES,
    capacity_table,
    num,
    save,
    select,
    write_table,
)


def capacity_ratios(caps, system, base="8H+SSD4"):
    """Capacity of ``system`` over ``base`` per trace where neither is censored."""
    ratios = []
    for trace in TRACES:
        a, b = caps.get((system, trace)), caps.get((base, trace))
        if a and b and b[0] > 0 and not a[1] and not b[1]:
            ratios.append(a[0] / b[0])
    return ratios


def geometric_mean(values):
    return math.exp(statistics.fmean(math.log(v) for v in values))


def geo_ratio(caps, system, base="8H+SSD4"):
    """Geometric-mean capacity ratio over traces where neither estimate is censored."""
    ratios = capacity_ratios(caps, system, base)
    return geometric_mean(ratios) if ratios else math.nan


def fig_capacity(rows):
    caps = capacity_table(rows, ("E2", "E2B"), SYSTEMS_ALL)
    if not caps:
        return {}
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    width = 0.15
    table = []
    systems = [s for s in SYSTEMS_ALL if any((s, t) in caps for t in TRACES)]
    # Bars by HBM per GPU (8, 4, 2 stacks); the baseline is the line at 1.
    shown = [s for s in FIG2_ORDER if s in systems]
    for i, system in enumerate(shown):
        color, _ = STYLE[system]
        xs, ys = [], []
        for j, trace in enumerate(TRACES):
            base = caps.get(("8H+SSD4", trace))
            value = caps.get((system, trace))
            if base and value and base[0] > 0:
                xs.append(j + (i - (len(shown) - 1) / 2) * width)
                ys.append(value[0] / base[0])
        ax.bar(xs, ys, width=width - 0.02, color=color, label=system, zorder=3)
    for trace in TRACES:
        table.append(
            [trace]
            + [
                (
                    (
                        f"{caps[(s, trace)][0]:.2f}"
                        + ("*" if caps[(s, trace)][1] else "")
                    )
                    if (s, trace) in caps
                    else "n/a"
                )
                for s in systems
            ]
        )
    ax.axhline(1.0, color=INK, linewidth=0.8, zorder=4)
    ax.set_xticks(range(len(TRACES)), TRACES)
    ax.set_ylabel("SLO capacity vs 8H+SSD4")
    fig.legend(
        frameon=False,
        ncol=3,
        loc="outside upper center",
        fontsize=6.5,
        columnspacing=1.0,
        handlelength=1.2,
    )
    save(fig, "f2_capacity")
    write_table("t_capacity", ["trace"] + list(systems), table)
    return caps


def table_capacity_policies(rows, caps):
    """E3C against E2/E2B: SLO capacity under drop-in and asynchronous saves.

    Each column is relative to 8H+SSD4 under the same policy, so it shows
    what the medium and the package are worth once writes no longer block.
    Returns the asynchronous capacities (the ``caps`` format).
    """
    async_caps = capacity_table(rows, "E3C", SYSTEMS_ALL, policy="async")
    if not async_caps:
        return {}
    out = []
    for system in SYSTEMS_ALL:
        if system == "8H+SSD4" or not capacity_ratios(async_caps, system):
            continue
        out.append(
            [
                system,
                f"{geo_ratio(caps, system):.2f}",
                f"{geo_ratio(async_caps, system):.2f}",
            ]
        )
    write_table(
        "t_capacity_policies",
        ["System", "Drop-in", "Asynchronous writes"],
        out,
    )
    return async_caps


def fig_load_curves(rows):
    cells = select(rows, experiment="E2")
    if not cells:
        return
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9))
    for ax, trace in zip(axes, TRACES):
        for system in SYSTEMS:
            pts = sorted(
                (num(r["load"]), num(r["ttft_p99_s"]))
                for r in select(cells, system=system, trace=trace)
            )
            if pts:
                color, marker = STYLE[system]
                ax.plot(
                    [p[0] for p in pts],
                    [p[1] for p in pts],
                    color=color,
                    marker=marker,
                    label=system,
                )
        ax.axhline(2.0, color=MUTED, linestyle=(0, (3, 2)), linewidth=0.8)
        ax.set_yscale("log")
        ax.set_title(trace)
        ax.set_xlabel("load (× native rate)")
    axes[0].set_ylabel("p99 TTFT (s)")
    axes[-1].legend(frameon=False, fontsize=6, loc="lower right")
    save(fig, "f3_ttft_load")


# Two-sided 95% Student t quantiles by sample size, for intervals across windows.
T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57}


def mean_ci(values):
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


def fig_windows(rows):
    cells = select(rows, experiment="WINDOWS")
    if not cells:
        return
    table = []
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.0), sharex=True)
    for ax, load in zip(axes, ("1", "1.5")):
        for i, system in enumerate(SYSTEMS):
            own = window_e2e(cells, system, load)
            mean, half = mean_ci(window_ratios(cells, system, load))
            color, marker = STYLE[system]
            ax.errorbar(
                [i],
                [mean],
                yerr=[[half], [half]] if not math.isnan(half) else None,
                fmt=marker,
                color=color,
                capsize=3,
                markersize=5,
            )
            raw_mean, raw_half = mean_ci(list(own.values()))
            table.append(
                [
                    system,
                    load,
                    len(own),
                    f"{raw_mean:.2f} +- {raw_half:.2f}",
                    f"{mean:.3f} +- {half:.3f}",
                ]
            )
        ax.set_xticks(range(len(SYSTEMS)), SYSTEMS)
        ax.axhline(1.0, color=MUTED, linewidth=0.8)
        ax.set_title(f"traceA windows at {load}x load")
        ax.set_ylabel("E2E vs 8H+SSD4")
    save(fig, "f8_windows")
    write_table(
        "t_windows",
        [
            "system",
            "load",
            "windows",
            "mean E2E (s), 95% CI",
            "ratio to 8H+SSD4, 95% CI",
        ],
        table,
    )
