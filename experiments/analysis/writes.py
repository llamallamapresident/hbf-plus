"""Category 3: write policies, flash eviction and admission, endurance, and the write budget (E3, E4, BUDGET).

Writes t_policies, t_endurance, t_endurance_compact, t_eviction and t_budget; returns WRITECUT, ASYNCSSD,
ASYNCHBF, BUDGETSSD and BUDGETMEDIAGAIN.
"""

from __future__ import annotations

import statistics

from .common import (
    SAVES,
    TRACES,
    capacity_table,
    geometric_mean,
    num,
    percent_range,
    ratio_row,
    select,
    write_table,
)

PCT = "\\%"
POLICIES = ("dropin", "async", "selective", "writeback", "writeback-reuse")
POLICY_LABEL = {
    "dropin": "drop-in",
    "async": "async",
    "selective": "second-hit",
    "writeback": "write-back",
    "writeback-reuse": "write-back+reuse",
}
E3_SYSTEMS = ("8H+SSD4", "4H+4F", "8H+4F")
MID = {"traceA": "1.5", "traceB": "1.5", "coder": "0.5", "thinking": "1"}  # endurance load
LOW = {"traceA": "1", "traceB": "1", "coder": "0.2", "thinking": "0.3"}  # policy load
TLC_PE = 3_000  # a common TLC rating; HBF Sucks?'s preset uses 3,300
EVICTIONS = {"lru": "LRU", "fifo": "FIFO", "lfu": "LFU", "arc": "ARC", "s3fifo": "S3-FIFO"}
BUDGET_SYSTEMS = ("8H+SSD4", "8H+4F", "8H+4F-tlc", "4H+4F", "4H+4F-tlc")
BUDGET_POLICIES = ("dropin", "writeback-reuse")


def policy_cell(rows, system, policy, trace, load):
    """One system's row under a policy at a trace and load: E2 for drop-in, E3 otherwise."""
    experiment = "E2" if policy == "dropin" else "E3"
    cells = select(
        rows,
        experiment=experiment,
        system=system,
        policy=policy,
        trace=trace,
        load=lambda v: num(v) == num(load),
    )
    return cells[0] if cells else None


def format_life(years):
    """Wear-out life in years, or "> 10k" when the flash practically never wears out."""
    return f"{years:.1f}" if years < 1e4 else "> 10k"


def policy_row(system, policy, trace, cell):
    """One t_policies row: latency, flash traffic and wear life of a cell."""
    return [
        system,
        POLICY_LABEL[policy],
        trace,
        f"{num(cell['e2e_mean_s']):.2f}",
        f"{num(cell['ttft_p99_s']):.2f}",
        f"{num(cell['flash_write_bytes']) / 1e12:.2f}",
        f"{num(cell['reads_per_write']):.3f}",
        f"{num(cell['flash_hit_tokens']) / 1e6:.1f}",
        format_life(num(cell["life_years"])),
    ]


def table_policies(rows):
    """t_policies: every E3 system, write policy and trace at the policy load LOW."""
    table = [
        policy_row(system, policy, trace, cell)
        for system in E3_SYSTEMS
        for policy in POLICIES
        for trace in TRACES
        if (cell := policy_cell(rows, system, policy, trace, LOW[trace]))
    ]
    write_table(
        "t_policies",
        [
            "system",
            "policy",
            "trace",
            "E2E (s)",
            "p99 TTFT (s)",
            "written (TB)",
            "reads/write",
            "flash hits (M tok)",
            "life (y)",
        ],
        table,
    )


def endurance_row(rows, system, policy):
    """One t_endurance row at the MID load: median TB/day and DWPD, worst-trace SLC and TLC life."""
    per_day, dwpd, lives, tlc = [], [], [], []
    for trace in TRACES:
        cell = policy_cell(rows, system, policy, trace, MID[trace])
        if not cell:
            continue
        per_day.append(num(cell["flash_bytes_written_per_day"]) / 1e12)
        dwpd.append(num(cell["dwpd"]))
        life = num(cell["life_years"])
        lives.append(life)
        pe = num(cell["pe_cycles"])
        if cell.get("flash_kind") == "hbf" and pe:
            tlc.append(life * TLC_PE / pe)
    if not lives:
        return None
    return [
        system,
        POLICY_LABEL[policy],
        f"{statistics.median(per_day):.0f}",
        f"{statistics.median(dwpd):.2f}",
        format_life(min(lives)),
        format_life(min(tlc)) if tlc else "n/a",
    ]


def years_text(v):
    """A life in years with one decimal below 10, none above; "> 10k" and "n/a" pass through."""
    try:
        v = float(v)
    except ValueError:
        return v
    return f"{v:.1f}" if v < 10 else f"{v:.0f}"


def table_endurance(rows):
    """t_endurance, and t_endurance_compact: 8H+SSD4 beside 4H+4F per write policy."""
    out = [
        row
        for system in E3_SYSTEMS
        for policy in POLICIES
        if (row := endurance_row(rows, system, policy))
    ]
    write_table(
        "t_endurance",
        [
            "system",
            "policy",
            "TB/day (median)",
            "DWPD (median)",
            "life (y, worst trace)",
            "life at TLC 3K P/E (y)",
        ],
        out,
    )
    by = {(r[0], r[1]): r for r in out}
    compact = []
    for policy in ("drop-in", "second-hit", "write-back+reuse"):
        ssd, hbf = by.get(("8H+SSD4", policy)), by.get(("4H+4F", policy))
        if ssd and hbf:
            compact.append(
                [policy, ssd[2], years_text(ssd[4]), hbf[2], years_text(hbf[4]), years_text(hbf[5])]
            )
    write_table(
        "t_endurance_compact",
        ["policy", "SSD TB/day", "SSD life", "HBF TB/day", "SLC life", "TLC life"],
        compact,
        header_tex=[
            r" & \multicolumn{2}{c}{\textsf{8H+SSD4}}"
            r" & \multicolumn{3}{c}{\textsf{4H+4F}} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
            r"Policy & TB/day & Life & TB/day & SLC life & TLC life \\",
        ],
    )


def eviction_row(cap, mode, trace, eviction, admission, r):
    """One t_eviction row: flash hits, writes, write amplification and unread evictions."""
    unread = num(r["evicted_unread_blocks"])
    return [
        f"{cap} GiB",
        mode,
        trace,
        EVICTIONS[eviction],
        admission.replace("_", "-"),
        f"{num(r['flash_hit_tokens']) / 1e6:.2f}",
        f"{num(r['flash_bytes_written_per_day']) / 1e12:.0f}",
        f"{num(r.get('waf', 'nan')):.2f}",
        f"{100 * unread / max(1.0, num(r['evicted_blocks'])):.0f}",
        f"{num(r['e2e_mean_s']):.2f}",
    ]


def table_eviction(rows):
    """t_eviction: flash eviction and admission rules at 32 and 128 GiB of HBF per GPU (E4).

    Reclaim "drop" discards live blocks, "copy" moves them (the -gccopy systems).
    """
    cells = select(rows, experiment="E4")
    groups = [(t, a) for t in ("traceA", "coder") for a in ("always", "second_hit")]
    table = []
    for cap in ("32", "128"):
        for eviction in EVICTIONS:
            for trace, admission in groups:
                label = f"{eviction}-{admission}"
                pick = dict(trace=trace, label=label)
                if not select(cells, system=f"4H+4F-cap{cap}G", **pick):
                    continue
                for mode, suffix in (("drop", ""), ("copy", "-gccopy")):
                    row = select(cells, system=f"4H+4F-cap{cap}G{suffix}", **pick)
                    if row:
                        table.append(
                            eviction_row(cap, mode, trace, eviction, admission, row[0])
                        )
    write_table(
        "t_eviction",
        [
            "HBF for KV",
            "reclaim",
            "trace",
            "eviction",
            "admission",
            "flash hits (M tok)",
            "written (TB/day)",
            "WAF",
            "evicted unread (%)",
            "E2E (s)",
        ],
        table,
    )


def write_macros(rows):
    """WRITECUT: reuse-aware writes against drop-in at LOW; ASYNCSSD, ASYNCHBF: traceA latency."""
    values = {}
    for name, system in (("ASYNCSSD", "8H+SSD4"), ("ASYNCHBF", "8H+4F")):
        cell = policy_cell(rows, system, "async", "traceA", LOW["traceA"])
        values[name] = f"{num(cell['e2e_mean_s']):.2f}\\,s" if cell else "n/a"
    cuts = []
    for system in E3_SYSTEMS:
        for trace in TRACES:
            base = policy_cell(rows, system, "dropin", trace, LOW[trace])
            for policy in ("selective", "writeback-reuse"):
                cell = policy_cell(rows, system, policy, trace, LOW[trace])
                if base and cell and num(base["flash_write_bytes"]) > 0:
                    written = num(cell["flash_write_bytes"])
                    cuts.append(1 - written / num(base["flash_write_bytes"]))
    values["WRITECUT"] = (
        f"{100 * min(cuts):.0f} to {100 * max(cuts):.0f}{PCT}" if cuts else "n/a"
    )
    return values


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


def denied_blocks(budget, system):
    """Blocks the write budget refused over every cell of ``system``."""
    return sum(
        num(r["budget_denied_blocks"])
        for (s, _), cap in budget.items()
        if s == system
        for r in cap[2]
    )


def table_budget(rows):
    """t_budget: capacity under a five-year write budget over the same system without one.
    A TLC arm's control is its SLC system; also returns each ratio against the budgeted 8H+SSD4.
    """
    budget, plain = budget_capacities(rows)
    out, found = [], {}
    for system in BUDGET_SYSTEMS:
        for policy in BUDGET_POLICIES:
            control = system.removesuffix("-tlc")
            row, values = ratio_row(
                [system, SAVES[policy]], budget[policy], system, plain[policy], control
            )
            out.append(row + [f"{denied_blocks(budget[policy], system):.0f}"])
            found[(system, policy)] = values
            if system != "8H+SSD4":
                _, found[(system, policy, "vs 8H+SSD4")] = ratio_row(
                    [], budget[policy], system, budget[policy], "8H+SSD4"
                )
    write_table(
        "t_budget",
        ["System", "Saves", *TRACES, "Geometric mean", "Denied blocks"],
        out,
    )
    return found


def budget_macros(found):
    """BUDGETSSD: the budget's effect on 8H+SSD4; BUDGETMEDIAGAIN: 8H+4F over 8H+SSD4, both budgeted."""
    values = {}
    ssd = found.get(("8H+SSD4", "dropin"))
    if ssd:
        values["BUDGETSSD"] = percent_range(ssd)
    media = found.get(("8H+4F", "dropin", "vs 8H+SSD4"))
    if media:
        values["BUDGETMEDIAGAIN"] = f"{100 * (geometric_mean(media) - 1):.0f}{PCT}"
    return values


def results(rows):
    """Write this category's tables; return its macros."""
    table_policies(rows)
    table_endurance(rows)
    table_eviction(rows)
    values = write_macros(rows)
    values.update(budget_macros(table_budget(rows)))
    return values
