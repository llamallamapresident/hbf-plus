"""Host DRAM against HBF: what the full-HBM DRAM tiers cost per token.

The DRAM experiment (experiments/matrix_coverage.py) shows host DRAM in place
of the four SSDs of 8H+SSD4 gaining as much capacity as HBF under drop-in
writes (coverage.table_dram). The two differ in price and size: server DDR5
cost $40.89 per GB in December 2026, against this project's $1.55 per GB
estimate for HBF, and a DGX B200 already holds 2 TB of host memory, against
16 TiB of HBF per node in 8H+4F. ``table_dram_cost`` prices each DRAM tier as
memory the server already holds and as memory bought at that price, beside
8H+4F at the central HBF price, with both write timings.
"""

from __future__ import annotations

from . import cost
from .common import write_table
from .coverage import dram_ratios
from .package import capacity_ratios, geometric_mean
from .token_cost import median_life, price

PCT = "\\%"
DRAM_GB = {"DRAM1T": 2**40 / 1e9, "DRAM2T": 2**41 / 1e9}  # per node
SAVES = {"dropin": "drop-in", "async": "asynchronous"}


def percent(relative: float) -> str:
    return f"{100 * relative:+.0f}%"


def dram_rows(found, base, base_life, policy):
    """(table row, macro values) of each full-HBM DRAM tier under ``policy``."""
    rows, values = [], {}
    for arm, gb in DRAM_GB.items():
        ratios = found.get((8, arm, policy))
        if not ratios:
            continue
        ratio = geometric_mean(ratios)
        held = cost.dram_node_usd_per_hour(gb, 0.0) / ratio / base - 1
        bought = (
            cost.dram_node_usd_per_hour(gb, cost.DRAM_USD_PER_GB) / ratio / base - 1
        )
        even = cost.break_even_dram_price(ratio, gb, base_life)
        rows.append(
            [
                f"8H+{arm}",
                SAVES[policy],
                f"{ratio:.2f}",
                percent(held) if gb <= cost.DGX_HOST_DRAM_GB else "n/a",
                percent(bought),
                price(even) if even > 0 else "none",
            ]
        )
        values[(arm, policy)] = (ratio, held, bought, even)
    return rows, values


def table_dram_cost(rows, caps, async_caps=None):
    """Cost per token of 8H+DRAM1T, 8H+DRAM2T and 8H+4F against 8H+SSD4."""
    if not caps:
        return {}
    _, found = dram_ratios(rows)
    base_life = median_life(caps, "8H+SSD4")
    base = cost.node_usd_per_hour(8, 0, 4, 0.0, flash_life_years=base_life)
    hbf_life = median_life(caps, "8H+4F")
    out, values = [], {}
    for policy, hbf_caps in (("dropin", caps), ("async", async_caps or {})):
        table, found_values = dram_rows(found, base, base_life, policy)
        out += table
        values.update(found_values)
        hbf = capacity_ratios(hbf_caps, "8H+4F")
        if not hbf:
            continue
        ratio = geometric_mean(hbf)
        node = cost.node_usd_per_hour(
            8, 4, 0, cost.HBF_CENTRAL_USD_PER_GB, flash_life_years=hbf_life
        )
        even = cost.break_even_hbf_price(
            ratio, 8, 4, baseline_flash_life_years=base_life, flash_life_years=hbf_life
        )
        out.append(
            [
                "8H+4F",
                SAVES[policy],
                f"{ratio:.2f}",
                "n/a",
                percent(node / ratio / base - 1),
                price(even) if even > 0 else "none",
            ]
        )
        values[("4F", policy)] = node / ratio / base - 1
    write_table(
        "t_dram_cost",
        ["System", "Saves", "Capacity", "Held", "Bought", "Break-even ($/GB)"],
        out,
        header_tex=[r"System & Saves & Capacity & Held & Bought & Break-even \\"],
    )
    return dram_cost_numbers(values)


def signed(relative: float) -> str:
    """A relative change as a LaTeX percentage with a true minus sign."""
    value = round(100 * relative)
    return f"$-${-value}{PCT}" if value < 0 else f"+{value}{PCT}"


def dram_cost_numbers(values) -> dict:
    """Macros: 8H+DRAM1T's token cost held and bought, and its break-even price."""
    macros = {"DRAMPRICE": f"\\${cost.DRAM_USD_PER_GB:.2f}"}
    for policy, suffix in (("dropin", ""), ("async", "ASYNC")):
        hbf = values.get(("4F", policy))
        if hbf is not None:
            # 8H+4F's cost per token at the central HBF price, unsigned.
            macros[f"MEDIACOSTPCT{suffix}"] = f"{abs(round(100 * hbf))}{PCT}"
        found = values.get(("DRAM1T", policy))
        if found is None:
            continue
        _, held, bought, even = found
        macros[f"DRAMHELD{suffix}"] = signed(held)
        macros[f"DRAMBOUGHT{suffix}"] = signed(bought)
        # Unsigned magnitudes for prose that states the direction in words.
        macros[f"DRAMHELDPCT{suffix}"] = f"{abs(round(100 * held))}{PCT}"
        macros[f"DRAMBOUGHTPCT{suffix}"] = f"{abs(round(100 * bought))}{PCT}"
        macros[f"DRAMBREAKEVEN{suffix}"] = f"\\${price(even)}" if even > 0 else "none"
    return macros
