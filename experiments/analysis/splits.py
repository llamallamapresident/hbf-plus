"""E2S and E3CS: every split of the B200 package's 8 memory sites between HBM and HBF.

``table_splits`` gives each split's SLO capacity against 8H+SSD4 under drop-in
and asynchronous saves, and prices it with the cost model of ``token_cost``.
``fig_splits`` plots the two capacity curves against the HBM stacks kept.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt

from . import cost
from .common import INK, MUTED, capacity_table, save, write_table
from .package import capacity_ratios, geometric_mean
from .token_cost import median_life, price

# From all HBM but one to HBFSim's 2H+6F; 4H+4F and 2H+6F come from E2 and E3C.
SPLITS = ("7H+1F", "6H+2F", "5H+3F", "4H+4F", "3H+5F", "2H+6F")
BASE = "8H+SSD4"
# LaTeX macro stems by HBM stacks (macro names cannot hold digits).
WORDS = {7: "SEVEN", 6: "SIX", 5: "FIVE", 4: "FOUR", 3: "THREE", 2: "TWO"}


def split_layout(name: str) -> tuple[int, int]:
    """HBM and HBF stacks per GPU of a split named ``<h>H+<f>F``."""
    hbm, hbf = name.split("+")
    return int(hbm.rstrip("H")), int(hbf.rstrip("F"))


def _ratio(caps, system):
    ratios = capacity_ratios(caps, system, BASE)
    return geometric_mean(ratios) if ratios else math.nan


def split_capacities(rows):
    """Drop-in (E2, E2S) and asynchronous (E3C, E3CS) capacities per system and trace."""
    systems = (BASE,) + SPLITS
    dropin = capacity_table(rows, ("E2", "E2S"), systems)
    asynchronous = capacity_table(rows, ("E3C", "E3CS"), systems, policy="async")
    return dropin, asynchronous


def table_splits(rows):
    """Capacity and cost of every split; returns the report's macros."""
    dropin, asynchronous = split_capacities(rows)
    if not capacity_ratios(dropin, "7H+1F", BASE):
        return {}
    base_life = median_life(dropin, BASE)
    base_node = cost.node_usd_per_hour(8, 0, 4, 0.0, flash_life_years=base_life)
    central = cost.HBF_CENTRAL_USD_PER_GB
    out, macros, curve = [], {}, []
    for system in SPLITS:
        ratio = _ratio(dropin, system)
        if math.isnan(ratio):
            continue
        hbm, hbf = split_layout(system)
        life = median_life(dropin, system)
        node = cost.node_usd_per_hour(hbm, hbf, 0, central, flash_life_years=life)
        token = node / ratio / base_node - 1
        p_star = cost.break_even_hbf_price(
            ratio,
            hbm,
            hbf,
            baseline_flash_life_years=base_life,
            flash_life_years=life,
        )
        async_ratio = _ratio(asynchronous, system)
        curve.append((hbm, ratio, async_ratio))
        # Asynchronous saves change when blocks are written but not which ones,
        # so flash lives come from the drop-in runs, as fig_cost does for 8H+4F.
        async_token = node / async_ratio / base_node - 1
        async_p_star = cost.break_even_hbf_price(
            async_ratio,
            hbm,
            hbf,
            baseline_flash_life_years=base_life,
            flash_life_years=life,
        )
        out.append(
            [
                system,
                f"{ratio:.2f}",
                "n/a" if math.isnan(async_ratio) else f"{async_ratio:.2f}",
                _break_even(p_star),
                "n/a" if math.isnan(async_ratio) else _break_even(async_p_star),
                f"{100 * token:+.1f}%",
                "n/a" if math.isnan(async_ratio) else f"{100 * async_token:+.1f}%",
            ]
        )
        word = WORDS[hbm]
        macros[f"SPLIT{word}CAP"] = f"{ratio:.2f}"
        macros[f"SPLIT{word}ASYNC"] = out[-1][2]
        macros[f"SPLIT{word}COST"] = _percent(token)
        macros[f"SPLIT{word}BREAKEVEN"] = _break_even_tex(p_star)
        macros[f"SPLIT{word}ASYNCCOST"] = _percent(async_token)
        macros[f"SPLIT{word}ASYNCBREAKEVEN"] = _break_even_tex(async_p_star)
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
    fig_splits(curve)
    return macros


def _break_even(p_star: float) -> str:
    """A break-even HBF price, or ``none`` when no positive price breaks even."""
    return price(p_star) if p_star > 0 else "none"


def _break_even_tex(p_star: float) -> str:
    """A break-even price for the report, with its dollar sign, as BREAKEVEN."""
    return r"\$" + price(p_star) if p_star > 0 else "none"


def _percent(change: float) -> str:
    """A signed whole percentage for the report, with a typeset minus sign."""
    return f"{100 * change:+.0f}".replace("-", "$-$") + r"\%"


def fig_splits(curve):
    """SLO capacity against 8H+SSD4 as the package trades HBM sites for HBF."""
    if not curve:
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    hbm = [c[0] for c in curve]
    ax.plot(hbm, [c[1] for c in curve], color=INK, marker="o", label="drop-in")
    pts = [(h, a) for h, _, a in curve if not math.isnan(a)]
    if pts:
        ax.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            color=MUTED,
            marker="s",
            linestyle=(0, (3, 2)),
            label="asynchronous",
        )
    ax.axhline(1.0, color=MUTED, linewidth=0.8)
    ax.set_xlim(7.3, 1.7)  # most HBM on the left
    ax.set_xticks(hbm)
    ax.set_xticklabels([f"{h}H+{8 - h}F" for h in hbm])
    ax.set_xlabel("HBM and HBF stacks per GPU (8 package sites)")
    ax.set_ylabel(f"SLO capacity vs {BASE}")
    ax.legend(frameon=False, fontsize=6)
    save(fig, "f_splits")
