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


# GPU-hour costs for the sensitivity table (cost.py): ownership at hyperscaler
# volume, retail, and AWS on-demand rental. SSD and HBM3e prices are scaled.
GPU_COSTS = (cost.GPU_HOUR_USD, cost.GPU_RETAIL_HOUR_USD, cost.GPU_RENTAL_HOUR_USD)
PRICE_FACTORS = (0.5, 1.0, 2.0)
SENSITIVITY_SYSTEMS = ("8H+4F", "4H+4F")  # 4H+4F shows the HBM3e credit


def sensitivity_point(ratio, lives, system, gpu, ssd_factor, hbm_factor):
    """Break-even HBF price and the cost per token at our $1.55/GB estimate vs 8H+SSD4.

    ``lives`` holds the flash wear-out lives (years) of 8H+SSD4 and of the
    system. The cost per token is relative, so it is 0 at parity.
    """
    hbm, hbf, ssd = LAYOUT[system]
    prices = {
        "gpu_hour_usd": gpu,
        "ssd_usd_per_gb": cost.SSD_USD_PER_GB * ssd_factor,
        "hbm_usd_per_gb": cost.HBM3E_USD_PER_GB * hbm_factor,
    }
    base_life, life = lives
    base = cost.node_usd_per_hour(8, 0, 4, 0.0, flash_life_years=base_life, **prices)
    node = cost.node_usd_per_hour(
        hbm, hbf, ssd, cost.HBF_CENTRAL_USD_PER_GB, flash_life_years=life, **prices
    )
    p_star = cost.break_even_hbf_price(
        ratio,
        hbm,
        hbf,
        baseline_flash_life_years=base_life,
        flash_life_years=life,
        **prices,
    )
    return p_star, node / ratio / base - 1


def table_cost_sensitivity(caps, async_caps=None):
    """Break-even HBF price under other GPU, SSD and HBM3e prices.

    Drop-in uses the E2/E2B capacities and asynchronous saves the E3C ones.
    Both use the flash lives of the E2/E2B cells, as ``fig_cost`` does, since
    asynchronous saves change when blocks are written but not which ones. The
    compact table changes one price at a time for 8H+4F. The long table holds the whole grid for 8H+4F
    and 4H+4F. HBM3e prices cannot move 8H+4F against 8H+SSD4, because both
    keep all 8 stacks; 4H+4F gets credit for the 4 stacks it gives up.
    """
    arms = {"dropin": caps or {}, "async": async_caps or {}}
    points, long = {}, []
    for policy, arm in arms.items():
        for system in SENSITIVITY_SYSTEMS:
            ratios = capacity_ratios(arm, system)
            if not ratios:
                continue
            ratio = geometric_mean(ratios)
            lives = (median_life(caps, "8H+SSD4"), median_life(caps, system))
            for gpu in GPU_COSTS:
                for ssd in PRICE_FACTORS:
                    for hbm in PRICE_FACTORS:
                        p_star, rel = sensitivity_point(
                            ratio, lives, system, gpu, ssd, hbm
                        )
                        points[(policy, system, gpu, ssd, hbm)] = (p_star, rel)
                        long.append(
                            [system, policy, f"{gpu:.2f}", ssd, hbm, f"{ratio:.3f}"]
                            + [break_even_text(p_star), f"{100 * rel:+.1f}%"]
                        )
    if not points:
        return {}
    write_table(
        "t_cost_sensitivity_long",
        [
            "system",
            "policy",
            "GPU ($/h)",
            "SSD price factor",
            "HBM price factor",
            "capacity ratio",
            "break-even ($/GB)",
            "cost per token at $1.55/GB",
        ],
        long,
        tex=False,
    )
    scenarios = [("base prices", cost.GPU_HOUR_USD, 1.0, 1.0)]
    scenarios += [(f"GPU ${g:.2f}/h", g, 1.0, 1.0) for g in GPU_COSTS[1:]]
    scenarios += [(f"SSD x{f:g}", cost.GPU_HOUR_USD, f, 1.0) for f in (0.5, 2.0)]
    scenarios += [(f"HBM x{f:g}", cost.GPU_HOUR_USD, 1.0, f) for f in (0.5, 2.0)]
    out = []
    for name, gpu, ssd, hbm in scenarios:
        row = [name]
        for policy in arms:
            point = points.get((policy, "8H+4F", gpu, ssd, hbm))
            row += (
                [break_even_text(point[0]), f"{100 * point[1]:+.1f}%"]
                if point
                else ["n/a", "n/a"]
            )
        out.append(row)
    write_table(
        "t_cost_sensitivity",
        [
            "Prices",
            "Drop-in break-even ($/GB)",
            "Drop-in cost per token",
            "Async break-even ($/GB)",
            "Async cost per token",
        ],
        out,
        header_tex=[
            r"Prices & \multicolumn{2}{c}{Drop-in} & \multicolumn{2}{c}{Asynchronous} \\",
            r" & Break-even & Token cost & Break-even & Token cost \\",
        ],
    )
    return points


def break_even_text(p_star: float) -> str:
    return price(p_star) if p_star > 0 else "none"
