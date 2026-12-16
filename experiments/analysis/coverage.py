"""Coverage experiments of the final runs: DRAM, BUDGET, AGXW and E4D.

Each table sets an arm beside the control experiments/matrix_coverage.py
names for it.

* ``table_dram``: CXL expanders and host DRAM, alone or above 4 SSDs or 4 HBF
  stacks, over 4 SSDs at the same HBM (E2 for drop-in saves, E3C for
  asynchronous saves). The 4F rows are E2's and E3C's own HBF systems.
* ``table_budget``: SLO capacity with each tier's writes held to a five-year
  life (BUDGET) over the same system without a budget (E2 for drop-in saves,
  SCEN's base arms for write-back with reuse). A TLC arm's control is its SLC
  system, because endurance changes nothing until a budget applies.
  ``t_budget_vs_ssd`` sets each budgeted system against the budgeted 8H+SSD4.
* ``table_agent_writes``: closed-loop capacity in concurrent trees and flash
  writes with drop-in and asynchronous saves (AGX) and with second-hit
  admission and write-back with reuse (AGXW).
* ``table_rules_blocking``: the best of E4's ten eviction and admission rules
  with background writes (E4) and blocking writes (E4D).

Capacity ratios carry three decimals because most of these effects are a few
percent. A ratio with a censored side (the arm or the control met the SLO at
every load, or at none) is a bound, written with ">" or "<", and is left out
of geometric means. ``coverage_numbers`` returns the report's macros.
"""

from __future__ import annotations

import math

from .common import (
    TRACES,
    capacity_table,
    at_most,
    num,
    select,
    write_table,
)
from .package import geometric_mean

SAVES = {
    "dropin": "drop-in",
    "async": "asynchronous",
    "selective": "second-hit admission",
    "writeback-reuse": "write-back with reuse",
}
# A censored arm or control turns a ratio into a bound.
ARM_BOUND = {"high": ">", "low": "<"}
CONTROL_BOUND = {"high": "<", "low": ">"}
PCT = "\\%"


def ratio(arm, control):
    """(text, value) of the arm's capacity over the control's.

    ``arm`` and ``control`` are capacity_table entries (capacity, censored,
    cells) or None. A bound has NaN for its value.
    """
    if not arm or not control or not control[0] > 0:
        return "n/a", math.nan
    marks = {ARM_BOUND.get(arm[1], ""), CONTROL_BOUND.get(control[1], "")} - {""}
    if len(marks) > 1:
        return "n/a", math.nan
    value = arm[0] / control[0]
    if marks:
        return f"{marks.pop()}{value:.3f}", math.nan
    return f"{value:.3f}", value


def ratio_row(label, arms, arm, controls, control, traces=TRACES):
    """``label`` then one ratio per trace and their geometric mean; also the values."""
    cells, values = [], []
    for trace in traces:
        text, value = ratio(arms.get((arm, trace)), controls.get((control, trace)))
        cells.append(text)
        if not math.isnan(value):
            values.append(value)
    mean = f"{geometric_mean(values):.3f}" if values else "n/a"
    return [*label, *cells, mean], values


def percent_range(values) -> str:
    """Changes from ratios to one decimal, as "0.5 to 22.8\\%".

    A range that crosses zero carries signs, as "$-$0.3 to +2.4\\%".
    """
    lo, hi = min(values) - 1, max(values) - 1
    form = "+.1f" if lo < 0 <= hi else ".1f"
    text = lambda v: f"{100 * v:{form}}".replace("-", "$-$")  # noqa: E731
    return f"{text(lo)} to {text(hi)}{PCT}"


DRAM_ARMS = ("CXL8", "DRAM1T", "DRAM2T", "DRAM1T+SSD4", "4F", "DRAM1T+4F")
DRAM_CONTROL = {"dropin": "E2", "async": "E3C"}


def table_dram(rows):
    """Each DRAM arm's SLO capacity over 4 SSDs at its HBM; returns ratios by arm."""
    out, found = dram_ratios(rows)
    write_table(
        "t_dram", ["System", "Saves", *TRACES, "Geometric mean"], out, tex=False
    )
    return found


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


DRAM_TIERS = ("CXL8", "DRAM1T", "DRAM2T")  # the arms with no flash below them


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


BUDGET_SYSTEMS = ("8H+SSD4", "8H+4F", "8H+4F-tlc", "4H+4F", "4H+4F-tlc")
BUDGET_POLICIES = ("dropin", "writeback-reuse")


def budget_capacities(rows):
    """Budgeted and unbudgeted capacities by policy; the unbudgeted keyed by SLC name."""
    budget = {
        p: capacity_table(rows, "BUDGET", BUDGET_SYSTEMS, policy=f"{p}-life5y")
        for p in BUDGET_POLICIES
    }
    scen = capacity_table(
        rows, "SCEN", ("8H+SSD4", "8H+4F-base", "4H+4F-base"), policy="writeback-reuse"
    )
    plain = {
        "dropin": capacity_table(rows, "E2", ("8H+SSD4", "8H+4F", "4H+4F")),
        "writeback-reuse": {
            (s.removesuffix("-base"), t): v for (s, t), v in scen.items()
        },
    }
    return budget, plain


def table_budget(rows):
    """SLO capacity under the five-year write budget; returns ratios by (system, policy)."""
    budget, plain = budget_capacities(rows)
    out, vs_ssd, found = [], [], {}
    for system in BUDGET_SYSTEMS:
        for policy in BUDGET_POLICIES:
            control = system.removesuffix("-tlc")
            row, values = ratio_row(
                [system, SAVES[policy]], budget[policy], system, plain[policy], control
            )
            denied = sum(
                num(r["budget_denied_blocks"])
                for (s, _), cap in budget[policy].items()
                if s == system
                for r in cap[2]
            )
            out.append(row + [f"{denied:.0f}"])
            found[(system, policy)] = values
            if system == "8H+SSD4":
                continue
            budgeted, ratios = ratio_row(
                [system, SAVES[policy]],
                budget[policy],
                system,
                budget[policy],
                "8H+SSD4",
            )
            unbudgeted, _ = ratio_row(
                [], plain[policy], control, plain[policy], "8H+SSD4"
            )
            vs_ssd.append(budgeted + [unbudgeted[-1]])
            found[(system, policy, "vs 8H+SSD4")] = ratios
    write_table(
        "t_budget",
        ["System", "Saves", *TRACES, "Geometric mean", "Denied blocks"],
        out,
        tex=False,
    )
    write_table(
        "t_budget_vs_ssd",
        ["System", "Saves", *TRACES, "Geometric mean", "Unbudgeted geometric mean"],
        vs_ssd,
        tex=False,
    )
    return found


def coverage_numbers(rows):
    """Write the coverage tables and return the report's macros."""
    dram = table_dram(rows)
    budget = table_budget(rows)
    values = {}
    if dram.get("DRAM1T+SSD4"):
        values["DRAMSSD"] = percent_range(dram["DRAM1T+SSD4"])
    values.update(dram_tier_numbers(rows, dram))
    ssd = budget.get(("8H+SSD4", "dropin"))
    if ssd:
        values["BUDGETSSD"] = percent_range(ssd)
    media = budget.get(("8H+4F", "dropin", "vs 8H+SSD4"))
    if media:
        values["BUDGETMEDIAGAIN"] = f"{100 * (geometric_mean(media) - 1):.0f}{PCT}"
    return values
