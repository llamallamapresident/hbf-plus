"""Category 4: host DRAM in place of the SSDs, and cost per token at sustained load (DRAM, E2, E2B, E3C).

Writes t_dram, t_cost and t_dram_cost; returns the DRAM tier, break-even and DRAM cost macros.
"""

from __future__ import annotations

import math
import statistics

from . import prices
from .common import (
    SAVES,
    TRACES,
    at_most,
    capacity_ratios,
    capacity_table,
    geometric_mean,
    num,
    percent_range,
    ratio_row,
    select,
    write_table,
)

PCT = "\\%"
# Stacks per GPU of HBM and HBF, and SSD drives per node, for each system.
LAYOUT = {
    "8H+SSD4": (8, 0, 4),
    "4H+SSD4": (4, 0, 4),
    "4H+4F": (4, 4, 0),
    "8H+4F": (8, 4, 0),
    "2H+6F": (2, 6, 0),
    "8H+SSD16": (8, 0, 16),
}
COST_SYSTEMS = ("4H+4F", "8H+4F", "2H+6F", "8H+SSD16")
DRAM_ARMS = ("CXL8", "DRAM1T", "DRAM2T", "DRAM1T+SSD4", "4F", "DRAM1T+4F")
DRAM_CONTROL = {"dropin": "E2", "async": "E3C"}  # each DRAM arm's control experiment
DRAM_TIERS = ("CXL8", "DRAM1T", "DRAM2T")  # the arms with no flash below them
DRAM_GB = {"DRAM1T": 2**40 / 1e9, "DRAM2T": 2**41 / 1e9}  # per node
TIMINGS = {"dropin": "drop-in", "async": "asynchronous"}


def price(usd_per_gb: float) -> str:
    """A $/GB price with one decimal below $10 and none above."""
    return f"{usd_per_gb:.1f}" if usd_per_gb < 10 else f"{usd_per_gb:.0f}"


def median_life(caps, system):
    """Median wear-out life (years) of a system's flash over its E2 cells."""
    lives = [
        num(c["life_years"])
        for t in TRACES
        for c in (caps.get((system, t)) or (0, 0, []))[2]
    ]
    lives = [v for v in lives if not math.isnan(v)]
    return statistics.median(lives) if lives else float("inf")


def base_node(caps):
    """(8H+SSD4's flash life, its node cost per hour), the denominator of every cost ratio."""
    life = median_life(caps, "8H+SSD4")
    return life, prices.node_usd_per_hour(8, 0, 4, 0.0, flash_life_years=life)


def system_cost(caps, system, base_life, base_cost):
    """(capacity ratio, flash life, cost per token over the sweep, break-even $/GB) of one system.

    Cost per token is node $/hour over SLO capacity, relative to 8H+SSD4.
    """
    ratio = geometric_mean(capacity_ratios(caps, system))
    hbm, hbf, ssd = LAYOUT[system]
    life = median_life(caps, system)
    rel = [
        prices.node_usd_per_hour(hbm, hbf, ssd, p, flash_life_years=life)
        / ratio
        / base_cost
        for p in prices.HBF_PRICE_SWEEP
    ]
    p_star = (
        prices.break_even_hbf_price(
            ratio, hbm, hbf, baseline_flash_life_years=base_life, flash_life_years=life
        )
        if hbf
        else float("nan")
    )
    return ratio, life, rel, p_star


def hbf_extras(async_caps, ratio, base_life, life):
    """8H+4F's break-even with background writes and at the AWS rental GPU price."""
    async_ratios = capacity_ratios(async_caps or {}, "8H+4F")
    async_ratio = geometric_mean(async_ratios) if async_ratios else 1.0
    even = dict(baseline_flash_life_years=base_life, flash_life_years=life)
    return {
        "async_ratio": async_ratio,
        "equal": prices.break_even_hbf_price(async_ratio, 8, 4, **even),
        "rental": prices.break_even_hbf_price(
            ratio, 8, 4, gpu_hour_usd=prices.GPU_RENTAL_HOUR_USD, **even
        ),
    }


def table_cost(caps, async_caps):
    """t_cost: each package's capacity, flash life, break-even price and cost per token.

    Out: {"rows": t_cost rows by system, "ends": cost at the sweep's ends, "extra": hbf_extras}.
    """
    base_life, base_cost = base_node(caps)
    out, ends, extra = [], {}, {}
    for system in COST_SYSTEMS:
        if not capacity_ratios(caps, system):
            continue
        ratio, life, rel, p_star = system_cost(caps, system, base_life, base_cost)
        ends[system] = (rel[0], rel[-1])
        if system == "8H+4F":
            extra = hbf_extras(async_caps, ratio, base_life, life)
        out.append(
            [
                system,
                f"{ratio:.2f}",
                f"{min(life, 99):.0f}",
                "n/a" if not LAYOUT[system][1] else (price(p_star) if p_star > 0 else "none"),
                f"{100 * (rel[prices.HBF_PRICE_SWEEP.index(1.55)] - 1):+.1f}%",
            ]
        )
    write_table(
        "t_cost",
        ["System", "Capacity", "Flash life (years)", "Break-even ($/GB)", "Cost per token"],
        out,
        # Units go in the paper's caption so the table fits one column.
        header_tex=[r"System & Capacity & Flash life & Break-even & Token cost \\"],
    )
    return {"rows": {r[0]: r for r in out}, "ends": ends, "extra": extra}


def price_swing(a, b):
    """Cost-per-token ratios at the ends of the HBF price sweep, in words."""
    lo, hi = sorted((a, b))
    if hi < 1:
        return f"{100 * (1 - hi):.0f} to {100 * (1 - lo):.0f}{PCT} less"
    if lo > 1:
        return f"{100 * (lo - 1):.0f} to {100 * (hi - 1):.0f}{PCT} more"
    return f"between {100 * (1 - lo):.0f}{PCT} less and {100 * (hi - 1):.0f}{PCT} more"


def cost_macros(costs, async_caps):
    """BREAKEVEN*, ASYNCRATIO, GPUFIVEYEARS, HBFFOURSTACKS, PRICESWING from table_cost."""
    values = {}
    extra = costs.get("extra", {})
    if async_caps:
        values["ASYNCRATIO"] = f"{extra.get('async_ratio', 1.0):.2f}"
    eight = costs.get("rows", {}).get("8H+4F")
    values["BREAKEVEN"] = "\\$" + (eight[3] if eight else "n/a")
    for key, name in (("equal", "BREAKEVENEQUAL"), ("rental", "BREAKEVENRENTAL")):
        values[name] = "\\$" + price(extra[key]) if key in extra else "n/a"
    gpu = prices.GPU_HOUR_USD * prices.AMORTIZE_YEARS * prices.HOURS_PER_YEAR
    values["GPUFIVEYEARS"] = f"\\${1000 * round(gpu / 1000):,}".replace(",", "{,}")
    stacks = 4 * prices.HBF_STACK_GB * prices.HBF_CENTRAL_USD_PER_GB
    values["HBFFOURSTACKS"] = f"\\${100 * round(stacks / 100):,}".replace(",", "{,}")
    ends = costs.get("ends", {}).get("8H+4F")
    values["PRICESWING"] = price_swing(*ends) if ends else "n/a"
    return values


def dram_ratios(rows):
    """Table rows and per-trace ratios by arm, (hbm, arm, policy) and arm."""
    found = {}
    out = []
    for policy, experiment in DRAM_CONTROL.items():
        systems = [f"{h}H+{a}" for h in (8, 4) for a in DRAM_ARMS if a != "4F"]
        arms = capacity_table(rows, "DRAM", systems, policy=policy)
        controls = capacity_table(
            rows,
            experiment,
            [f"{h}H+{s}" for h in (8, 4) for s in ("SSD4", "4F")],
            policy=policy,
        )
        for hbm in (8, 4):
            for arm in DRAM_ARMS:
                system = f"{hbm}H+{arm}"
                source = controls if arm == "4F" else arms
                row, values = ratio_row(
                    [system, SAVES[policy]], source, system, controls, f"{hbm}H+SSD4"
                )
                if set(row[2:]) != {"n/a"}:
                    out.append(row)
                    found.setdefault(arm, []).extend(values)
                    found[(hbm, arm, policy)] = values
    out.sort(key=lambda r: (-int(r[0][0]), r[1] != "drop-in"))
    return out, found


def table_dram(rows):
    """t_dram: each DRAM arm's capacity over 4 SSDs at its HBM; returns the ratios by arm."""
    out, found = dram_ratios(rows)
    write_table("t_dram", ["System", "Saves", *TRACES, "Geometric mean"], out)
    return found


def join_words(words) -> str:
    """ "a", "a and b", "a, b and c"."""
    words = list(words)
    return (
        ", ".join(words[:-1]) + " and " + words[-1]
        if len(words) > 1
        else "".join(words)
    )


def dry_traces(rows, system):
    """Traces on which no DRAM cell of ``system`` records a hit in host DRAM."""
    cells = select(rows, experiment="DRAM", system=system)
    hits = {}
    for r in cells:
        hits[r["trace"]] = hits.get(r["trace"], False) or num(r["dram_hit_tokens"]) > 0
    return [t for t in TRACES if t in hits and not hits[t]]


def dram_tier_numbers(rows, dram):
    """Macros for the full-HBM DRAM and CXL tiers that replace the SSDs."""
    values = {}
    for policy, name in (("dropin", "DRAMTIERGAIN"), ("async", "DRAMTIERASYNC")):
        means = [
            geometric_mean(dram[(8, arm, policy)])
            for arm in DRAM_TIERS
            if dram.get((8, arm, policy))
        ]
        if not means:
            continue
        if policy == "dropin":
            values[name] = percent_range(means)
        else:
            values[name] = at_most(100 * max(abs(v - 1) for v in means), 1) + PCT
    dry = dry_traces(rows, "8H+DRAM1T")
    if dry:
        values["DRAMDRY"] = join_words(dry)
    return values


def percent(relative: float) -> str:
    """A relative change as a signed whole percent, e.g. +12%."""
    return f"{100 * relative:+.0f}%"


def signed(relative: float) -> str:
    """A relative change as a LaTeX percentage with a true minus sign."""
    value = round(100 * relative)
    return f"$-${-value}{PCT}" if value < 0 else f"+{value}{PCT}"


def dram_rows(found, base, base_life, policy):
    """(t_dram_cost rows, macro inputs) of each full-HBM DRAM tier, held and bought."""
    rows, values = [], {}
    for arm, gb in DRAM_GB.items():
        ratios = found.get((8, arm, policy))
        if not ratios:
            continue
        ratio = geometric_mean(ratios)
        held = prices.dram_node_usd_per_hour(gb, 0.0) / ratio / base - 1
        bought = (
            prices.dram_node_usd_per_hour(gb, prices.DRAM_USD_PER_GB) / ratio / base - 1
        )
        even = prices.break_even_dram_price(ratio, gb, base_life)
        rows.append(
            [
                f"8H+{arm}",
                TIMINGS[policy],
                f"{ratio:.2f}",
                percent(held) if gb <= prices.DGX_HOST_DRAM_GB else "n/a",
                percent(bought),
                price(even) if even > 0 else "none",
            ]
        )
        values[(arm, policy)] = (ratio, held, bought, even)
    return rows, values


def hbf_row(hbf_caps, base, base_life, hbf_life, policy):
    """(t_dram_cost row, cost per token) of 8H+4F at the central HBF price, or None."""
    hbf = capacity_ratios(hbf_caps, "8H+4F")
    if not hbf:
        return None
    ratio = geometric_mean(hbf)
    node = prices.node_usd_per_hour(
        8, 4, 0, prices.HBF_CENTRAL_USD_PER_GB, flash_life_years=hbf_life
    )
    even = prices.break_even_hbf_price(
        ratio, 8, 4, baseline_flash_life_years=base_life, flash_life_years=hbf_life
    )
    row = [
        "8H+4F",
        TIMINGS[policy],
        f"{ratio:.2f}",
        "n/a",
        percent(node / ratio / base - 1),
        price(even) if even > 0 else "none",
    ]
    return row, node / ratio / base - 1


def table_dram_cost(found, caps, async_caps):
    """t_dram_cost: 8H+DRAM1T, 8H+DRAM2T and 8H+4F per token against 8H+SSD4."""
    base_life, base = base_node(caps)
    hbf_life = median_life(caps, "8H+4F")
    out, values = [], {}
    for policy, hbf_caps in (("dropin", caps), ("async", async_caps or {})):
        table, found_values = dram_rows(found, base, base_life, policy)
        out += table
        values.update(found_values)
        hbf = hbf_row(hbf_caps, base, base_life, hbf_life, policy)
        if hbf:
            out.append(hbf[0])
            values[("4F", policy)] = hbf[1]
    write_table(
        "t_dram_cost",
        ["System", "Saves", "Capacity", "Held", "Bought", "Break-even ($/GB)"],
        out,
    )
    return dram_cost_numbers(values)


def dram_cost_numbers(values) -> dict:
    """Macros: 8H+DRAM1T's token cost held and bought, and its break-even price."""
    macros = {"DRAMPRICE": f"\\${prices.DRAM_USD_PER_GB:.2f}"}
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


def results(rows, caps, async_caps):
    """Write this category's tables; return its macros."""
    if not caps:
        return {}
    found = table_dram(rows)
    values = {}
    if found.get("DRAM1T+SSD4"):
        values["DRAMSSD"] = percent_range(found["DRAM1T+SSD4"])
    values.update(dram_tier_numbers(rows, found))
    values.update(cost_macros(table_cost(caps, async_caps), async_caps))
    values.update(table_dram_cost(found, caps, async_caps))
    return values
