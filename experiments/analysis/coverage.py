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
    num,
    round_up,
    select,
    slo_capacity,
    write_table,
)
from .package import geometric_mean
from .robust import AGX_SYSTEMS, concurrency
from .traces import TRACE_SHARE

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
            worst = 100 * max(abs(v - 1) for v in means)
            values[name] = f"{round_up(worst, 1):.1f}{PCT}"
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


AGX_ARMS = (
    ("AGX", "dropin"),
    ("AGX", "async"),
    ("AGXW", "selective"),
    ("AGXW", "writeback-reuse"),
)
WRITE_TREES = 32  # flash writes compared where every arm ran without overload


def trees_text(cap) -> str:
    """Capacity in concurrent trees, with a bound mark when censored."""
    return ARM_BOUND.get(cap[1], "") + f"{cap[0]:.1f}"


def table_agent_writes(rows):
    """Closed-loop capacity and flash writes of the four save policies."""
    out, found = [], {}
    for system in AGX_SYSTEMS:
        caps, writes = {}, {}
        for experiment, policy in AGX_ARMS:
            cells = select(rows, experiment=experiment, system=system, policy=policy)
            if not cells:
                continue
            pts = [(concurrency(r), num(r["slo_long_pct"])) for r in cells]
            caps[policy] = slo_capacity(pts, TRACE_SHARE)
            at = [r for r in cells if concurrency(r) == WRITE_TREES]
            writes[policy] = num(at[0]["flash_write_bytes"]) if at else math.nan
        if "dropin" not in caps:
            continue
        line = [system] + [
            trees_text(caps[p]) if p in caps else "n/a" for _, p in AGX_ARMS
        ]
        for policy in ("selective", "writeback-reuse"):
            text, value = ratio(caps.get(policy), caps["dropin"])
            line.append(text)
            found[(system, policy, "capacity")] = value
        for policy in ("selective", "writeback-reuse"):
            base, w = writes.get("dropin", math.nan), writes.get(policy, math.nan)
            value = w / base if base > 0 else math.nan
            line.append("n/a" if math.isnan(value) else f"{value:.3f}")
            found[(system, policy, "writes")] = value
        out.append(line)
    write_table(
        "t_agent_writes",
        [
            "System",
            "Trees drop-in",
            "Trees asynchronous",
            "Trees second-hit",
            "Trees write-back with reuse",
            "Second-hit over drop-in",
            "Write-back with reuse over drop-in",
            f"Writes second-hit over drop-in at {WRITE_TREES}",
            f"Writes write-back with reuse over drop-in at {WRITE_TREES}",
        ],
        out,
        tex=False,
    )
    return found


def best_rule(cells):
    """The rule with the most requests in the SLO, then the lowest mean latency."""
    return min(cells, key=lambda r: (-num(r["slo_pct"]), num(r["e2e_mean_s"])))


def gc_mode(system: str) -> str:
    """How an E4 system's garbage collection treats valid blocks: drop or copy."""
    return "copy" if system.endswith("-gccopy") else "drop"


def table_rules_blocking(rows):
    """Best rule and the rules' spread in mean latency, E4 against E4D.

    The spread is the slowest rule's mean latency over the fastest's, minus
    one. Returns the spreads by (experiment, garbage-collection mode) and how
    many settings keep their best rule.
    """
    out, spreads, same = [], {}, 0
    keys = sorted(
        {(r["system"], r["trace"], r["load"]) for r in select(rows, experiment="E4")}
    )
    for system, trace, load in keys:
        line, best = [system, trace, load], {}
        for experiment in ("E4", "E4D"):
            cells = select(
                rows, experiment=experiment, system=system, trace=trace, load=load
            )
            if not cells:
                line += ["n/a", "n/a"]
                continue
            best[experiment] = best_rule(cells)["policy"]
            means = [num(r["e2e_mean_s"]) for r in cells]
            spread = max(means) / min(means) - 1
            spreads.setdefault((experiment, gc_mode(system)), []).append(spread)
            line += [best[experiment], f"{100 * spread:.1f}%"]
        same += len(set(best.values())) == 1 and len(best) == 2
        out.append(line)
    write_table(
        "t_rules_blocking",
        [
            "System",
            "Trace",
            "Load",
            "Best rule, background writes",
            "Spread, background writes",
            "Best rule, blocking writes",
            "Spread, blocking writes",
        ],
        out,
        tex=False,
    )
    return {"same": same, "settings": len(keys), **spreads}


def coverage_numbers(rows):
    """Write the coverage tables and return the report's macros."""
    dram = table_dram(rows)
    budget = table_budget(rows)
    agent = table_agent_writes(rows)
    rules = table_rules_blocking(rows)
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
    cuts = [
        1 - v
        for (s, p, kind), v in agent.items()
        if kind == "writes" and not math.isnan(v)
    ]
    if cuts:
        values["AGXWCUT"] = f"{100 * min(cuts):.0f} to {100 * max(cuts):.0f}{PCT}"
    drop, copy = rules.get(("E4D", "drop")), rules.get(("E4D", "copy"))
    if drop:
        values["RULESDROP"] = f"{100 * min(drop):.1f} to {100 * max(drop):.1f}{PCT}"
    if copy:
        values["RULESCOPY"] = f"{1 + min(copy):.1f} to {1 + max(copy):.0f} times"
    return values
