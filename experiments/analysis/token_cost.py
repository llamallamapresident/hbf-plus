"""Cost per token of each package against 8H+SSD4 across HBF prices.

``fig_cost`` prices every package at the sourced prices of cost.py, and
``table_cost_sensitivity`` repeats the 8H+4F comparison under other GPU, SSD
and HBM3e prices.
"""

from __future__ import annotations

import math
import statistics

import matplotlib.pyplot as plt

from . import cost
from .common import MUTED, STYLE, TRACES, num, save, write_table
from .package import capacity_ratios, geometric_mean

# Stacks per GPU of HBM and HBF, and SSD drives per node, for each system.
LAYOUT = {
    "8H+SSD4": (8, 0, 4),
    "4H+SSD4": (4, 0, 4),
    "4H+4F": (4, 4, 0),
    "8H+4F": (8, 4, 0),
    "2H+6F": (2, 6, 0),
    "8H+SSD16": (8, 0, 16),
}


def median_life(caps, system):
    """Median wear-out life (years) of a system's flash over its E2 cells."""
    lives = [
        num(c["life_years"])
        for t in TRACES
        for c in (caps.get((system, t)) or (0, 0, []))[2]
    ]
    lives = [v for v in lives if not math.isnan(v)]
    return statistics.median(lives) if lives else float("inf")


def fig_cost(rows, caps, async_caps=None):
    """Cost per token relative to 8H+SSD4 across HBF prices.

    Cost per token = node $/hour over SLO capacity. Flash is amortized over
    five years or its median measured wear-out life, whichever is shorter.
    ``async_caps`` (E3C) prices 8H+4F against 8H+SSD4 with asynchronous saves.
    """
    if not caps:
        return {}
    out, ends, extra = [], {}, {}
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    base_life = median_life(caps, "8H+SSD4")
    base_node = cost.node_usd_per_hour(8, 0, 4, 0.0, flash_life_years=base_life)
    prices = cost.HBF_PRICE_SWEEP
    for system in ("4H+4F", "8H+4F", "2H+6F", "8H+SSD16"):
        color, marker = STYLE[system]
        ratios = capacity_ratios(caps, system)
        if not ratios:
            continue
        ratio = geometric_mean(ratios)
        hbm, hbf, ssd = LAYOUT[system]
        life = median_life(caps, system)
        rel = [
            (
                cost.node_usd_per_hour(hbm, hbf, ssd, price, flash_life_years=life)
                / ratio
            )
            / base_node
            for price in prices
        ]
        ax.plot(prices, rel, color=color, marker=marker, label=system)
        ends[system] = (rel[0], rel[-1])
        p_star = (
            cost.break_even_hbf_price(
                ratio,
                hbm,
                hbf,
                baseline_flash_life_years=base_life,
                flash_life_years=life,
            )
            if hbf
            else float("nan")
        )
        if system == "8H+4F":
            # With asynchronous saves (E3C) 8H+4F keeps little or no capacity
            # gain, so HBF pays mostly through the SSD replacements it avoids.
            # The renter's view prices GPU time at AWS on-demand rates.
            async_ratios = capacity_ratios(async_caps or {}, system)
            extra["async_ratio"] = geometric_mean(async_ratios) if async_ratios else 1.0
            extra["equal"] = cost.break_even_hbf_price(
                extra["async_ratio"],
                hbm,
                hbf,
                baseline_flash_life_years=base_life,
                flash_life_years=life,
            )
            extra["rental"] = cost.break_even_hbf_price(
                ratio,
                hbm,
                hbf,
                baseline_flash_life_years=base_life,
                flash_life_years=life,
                gpu_hour_usd=cost.GPU_RENTAL_HOUR_USD,
            )
        out.append(
            [
                system,
                f"{ratio:.2f}",
                f"{min(life, 99):.0f}",
                ("n/a" if not hbf else (price(p_star) if p_star > 0 else "none")),
                f"{100 * (rel[prices.index(1.55)] - 1):+.1f}%",
            ]
        )
    ax.axhline(1.0, color=MUTED, linewidth=0.8)
    ax.axvline(
        cost.HBF_CENTRAL_USD_PER_GB, color=MUTED, linestyle=(0, (3, 2)), linewidth=0.8
    )
    ax.set_xlabel("HBF price ($/GB)")
    ax.set_ylabel("cost per token vs 8H+SSD4")
    ax.legend(frameon=False, fontsize=6)
    save(fig, "f9_cost")
    write_table(
        "t_cost",
        [
            "System",
            "Capacity",
            "Flash life (years)",
            "Break-even ($/GB)",
            "Cost per token",
        ],
        out,
        # Units go in the report's caption so the table fits one column.
        header_tex=[r"System & Capacity & Flash life & Break-even & Token cost \\"],
    )
    return {"rows": {r[0]: r for r in out}, "ends": ends, "extra": extra}


def price(usd_per_gb: float) -> str:
    """A $/GB price with one decimal below $10 and none above."""
    return f"{usd_per_gb:.1f}" if usd_per_gb < 10 else f"{usd_per_gb:.0f}"
