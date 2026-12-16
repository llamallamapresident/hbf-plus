"""Category 7: closed-loop coding agents (AGX) and the public traces (CALX, X1), with trace statistics.

Writes t_closed_loop_long, t_closed_loop_compact, t_traces and t_trace_stats; returns AGXGAIN, AGXGAINASYNC.
"""

from __future__ import annotations

import json
import statistics

from .common import (
    LONG_SLO_PERCENT,
    NATIVE_QPS,
    ROOT,
    TRACES,
    num,
    select,
    slo_capacity,
    write_table,
)

AGX_SYSTEMS = ("8H+SSD4", "8H+4F", "8H+SSD16", "4H+SSD4", "4H+4F")
POLICY_NAMES = {"dropin": "drop-in", "async": "async"}
# t_traces rows: the public-trace systems, most HBM first.
TRACE_ROWS = ("8H+4F", "8H+SSD16", "8H+SSD4", "4H+SSD4", "4H+4F", "2H+6F")
LONG_FIELDS = (
    "slo_long_pct",
    "ttft_p50_s",
    "ttft_p99_s",
    "e2e_p50_s",
    "e2e_p99_s",
    "throughput_rps",
    "output_tok_ps",
)
BOUND = {"high": " (>)", "low": " (<)"}  # a censored capacity's mark


def concurrency(row) -> int:
    """Concurrent agent trees of an AGX cell, from its label ("c16")."""
    return int(row["label"].lstrip("c"))


def closed_loop_capacity(rows):
    """{(system, policy): (trees, censored, cells)}: most trees with 90% of requests in the long SLO."""
    caps = {}
    for system in AGX_SYSTEMS:
        for policy in POLICY_NAMES:
            cells = select(rows, experiment="AGX", system=system, policy=policy)
            if cells:
                pts = [(concurrency(r), num(r["slo_long_pct"])) for r in cells]
                trees, censored = slo_capacity(pts, LONG_SLO_PERCENT)
                caps[(system, policy)] = (trees, censored, cells)
    return caps


def capacity_text(cap) -> str:
    """A capacity as table text: the load to one decimal and a mark when the grid censors it."""
    if not cap:
        return "n/a"
    return f"{cap[0]:.1f}" + BOUND.get(cap[1], "")


def ratio_text(cap, base) -> str:
    """A capacity over the baseline's, "n/a" when either side is missing or censored."""
    if not cap or not base or cap[1] or base[1] or base[0] <= 0:
        return "n/a"
    return f"{cap[0] / base[0]:.2f}"


def table_closed_loop(rows):
    """t_closed_loop_long (every cell) and t_closed_loop_compact (sessions sustained, and over 8H+SSD4)."""
    caps = closed_loop_capacity(rows)
    if not caps:
        return {}
    long = [
        [system, policy, concurrency(r)] + [f"{num(r[k]):.3g}" for k in LONG_FIELDS]
        for (system, policy), (_, _, cells) in caps.items()
        for r in sorted(cells, key=concurrency)
    ]
    write_table(
        "t_closed_loop_long",
        [
            "system",
            "policy",
            "trees",
            "in SLO (%)",
            "TTFT p50 (s)",
            "TTFT p99 (s)",
            "E2E p50 (s)",
            "E2E p99 (s)",
            "req/s",
            "output tok/s",
        ],
        long,
    )
    compact = []
    for system in AGX_SYSTEMS:
        drop, back = caps.get((system, "dropin")), caps.get((system, "async"))
        if drop or back:
            compact.append(
                [
                    system,
                    f"{capacity_text(drop)} ({ratio_text(drop, caps.get(('8H+SSD4', 'dropin')))})",
                    f"{capacity_text(back)} ({ratio_text(back, caps.get(('8H+SSD4', 'async')))})",
                ]
            )
    write_table(
        "t_closed_loop_compact", ["System", "Drop-in", "Asynchronous writes"], compact
    )
    return {
        name: ratio_text(caps.get(("8H+4F", policy)), caps.get(("8H+SSD4", policy)))
        for name, policy in (("AGXGAIN", "dropin"), ("AGXGAINASYNC", "async"))
    }


def table_traces(rows):
    """t_traces: capacity on each public trace with the long-context SLO (CALX and X1 merged)."""
    import matrix

    traces = tuple(matrix.EXTERNAL)
    cells = select(rows, experiment=lambda e: e in ("CALX", "X1"), policy="dropin")
    caps = {}
    for system in {r["system"] for r in cells}:
        for trace in traces:
            pts = [
                (num(r["load"]), num(r["slo_long_pct"]))
                for r in select(cells, system=system, trace=trace)
            ]
            if pts:
                load, censored = slo_capacity(pts, LONG_SLO_PERCENT)
                caps[(system, trace)] = (load * NATIVE_QPS[trace], censored)
    table = [["native rate"] + [f"{NATIVE_QPS[t]:.2f}" for t in traces]]
    for system in TRACE_ROWS:
        if any((system, t) in caps for t in traces):
            table.append(
                [system]
                + [
                    f"{caps[(system, t)][0]:.2f}" + BOUND.get(caps[(system, t)][1], "")
                    if (system, t) in caps
                    else "n/a"
                    for t in traces
                ]
            )
    write_table("t_traces", ["system"] + list(traces), table)


def trace_stats(path):
    """One t_trace_stats_long row: requests, span, rate, input and output sizes, repeated blocks."""
    seen, blocks, repeated, times, inputs, outputs = set(), 0, 0, [], [], []
    for line in open(path):
        r = json.loads(line)
        times.append(r["timestamp"])
        inputs.append(r["input_length"])
        outputs.append(r["output_length"])
        for h in r["hash_ids"]:
            blocks += 1
            repeated += h in seen
            seen.add(h)
    span = max(times) - min(times)
    return [
        f"{len(times):,}",
        f"{span / 60:.0f}",
        f"{len(times) / span:.2f}",
        f"{statistics.fmean(inputs) / 1e3:.1f}",
        f"{statistics.median(inputs) / 1e3:.1f}",
        f"{statistics.fmean(outputs):.0f}",
        f"{100 * repeated / max(1, blocks):.0f}%",
    ]


def trace_stats_table():
    """t_trace_stats_long and t_trace_stats for every trace file; skipped when one is missing."""
    import matrix

    files = {t: ROOT / f"dataset/bailian/qwen_{t}_blksz_16.jsonl" for t in TRACES}
    files.update({t: ROOT / "dataset/external" / f for t, f in matrix.EXTERNAL.items()})
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        print("t_trace_stats skipped, traces missing:", ", ".join(missing))
        return
    out = [[trace] + trace_stats(path) for trace, path in files.items()]
    write_table(
        "t_trace_stats_long",
        [
            "trace",
            "requests",
            "minutes",
            "req/s",
            "mean input (K tok)",
            "median input (K tok)",
            "mean output (tok)",
            "repeated blocks",
        ],
        out,
    )
    write_table(
        "t_trace_stats",
        ["Trace", "Req/s", "Input (K)", "Output", "Repeated"],
        [[r[0], r[3], r[4], r[6], r[7]] for r in out],
    )


def results(rows):
    """Write this category's tables; return its macros."""
    table_traces(rows)
    trace_stats_table()
    return table_closed_loop(rows)
