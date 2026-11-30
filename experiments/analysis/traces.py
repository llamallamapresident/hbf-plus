"""CALX, X1 and X2: public traces, and workload statistics for every trace.

The public-trace files come from ``matrix.EXTERNAL``, so ``experiments/`` must
be on ``sys.path`` (as it is when ``experiments/analyze.py`` runs).
"""

from __future__ import annotations

import json
import statistics

import matplotlib.pyplot as plt

from .common import (
    FIG2_ORDER,
    MUTED,
    ROOT,
    STYLE,
    SYSTEMS_ALL,
    TRACES,
    native_qps,
    num,
    save,
    select,
    slo_capacity,
    write_table,
)
from .policies import POLICY_LABEL

TRACE_SHARE = 90.0  # attainment on two public traces plateaus below 95%


def fig_traces(rows):
    """Long-context SLO attainment against load on the public traces (CALX, X1).

    Some requests miss the SLO at any load, so attainment plateaus below 95%
    on two traces. The figure shows the whole curve and the table the largest
    load with at least 90% of requests in SLO.
    """
    import matrix

    traces = tuple(matrix.EXTERNAL)
    cells = select(rows, experiment=lambda e: e in ("CALX", "X1"), policy="dropin")
    if not cells:
        return {}
    fig, axes = plt.subplots(1, len(traces), figsize=(7.0, 1.9))
    caps, table = {}, []
    systems = [s for s in SYSTEMS_ALL if select(cells, system=s)]
    for ax, trace in zip(axes, traces):
        for system in systems:
            pts = sorted(
                (num(r["load"]), num(r["slo_long_pct"]))
                for r in select(cells, system=system, trace=trace)
            )
            if not pts:
                continue
            color, marker = STYLE[system]
            ax.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                color=color,
                marker=marker,
                markersize=3,
                label=system,
            )
            load, censored = slo_capacity(pts, TRACE_SHARE)
            caps[(system, trace)] = (load * native_qps(trace), censored)
        ax.axhline(TRACE_SHARE, color=MUTED, linestyle=(0, (3, 2)), linewidth=0.8)
        ax.set_xscale("log")
        ax.set_title(trace)
        ax.set_xlabel("load (× native rate)")
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("requests within SLO (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, frameon=False, ncol=len(systems), loc="outside upper center"
    )
    save(fig, "f11_traces")
    table.append(["native rate"] + [f"{native_qps(t):.2f}" for t in traces])
    for system in (s for s in FIG2_ORDER[:2] + ("8H+SSD4",) + FIG2_ORDER[2:]):
        if system not in systems:
            continue
        table.append(
            [system]
            + [
                (
                    (
                        f"{caps[(system, t)][0]:.2f}"
                        + {"high": " (>)", "low": " (<)"}.get(caps[(system, t)][1], "")
                    )
                    if (system, t) in caps
                    else "n/a"
                )
                for t in traces
            ]
        )
    write_table("t_traces", ["system"] + list(traces), table, breaks=(1,))
    return caps


def table_trace_policies(rows):
    """Write policies on the public traces (X2), against drop-in at the same load."""
    import matrix

    cells = select(rows, experiment=lambda e: e in ("X1", "X2", "CALX"))
    out = []
    for trace in matrix.EXTERNAL:
        for system in ("8H+SSD4", "4H+4F", "8H+4F"):
            for r in select(
                cells, system=system, trace=trace, policy=lambda p: p != "dropin"
            ):
                at = lambda v, l=r["load"]: num(v) == num(l)  # noqa: E731
                base = select(
                    cells, system=system, trace=trace, policy="dropin", load=at
                )
                if not base:
                    continue
                b = base[0]
                written = num(b["flash_write_bytes"])
                e2e_change = num(r["e2e_mean_s"]) / num(b["e2e_mean_s"]) - 1
                out.append(
                    [
                        trace,
                        system,
                        r["load"],
                        POLICY_LABEL.get(r["policy"], r["policy"]),
                        (
                            f"{100 * (1 - num(r['flash_write_bytes']) / written):.0f}%"
                            if written
                            else "n/a"
                        ),
                        f"{num(r['reads_per_write']):.2f}",
                        f"{100 * e2e_change:+.1f}%",
                        f"{num(r['slo_long_pct']):.0f} vs {num(b['slo_long_pct']):.0f}",
                    ]
                )
    if out:
        write_table(
            "t_trace_policies",
            [
                "trace",
                "system",
                "load",
                "policy",
                "write cut",
                "reads per write",
                "E2E vs drop-in",
                "in SLO (%)",
            ],
            out,
        )
    return out


def trace_stats_table():
    """Workload statistics for the Bailian and public traces the study replays."""
    import matrix

    files = {t: ROOT / f"dataset/bailian/qwen_{t}_blksz_16.jsonl" for t in TRACES}
    files.update({t: ROOT / "dataset/external" / f for t, f in matrix.EXTERNAL.items()})
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        print("t_trace_stats skipped, traces missing:", ", ".join(missing))
        return []
    out = []
    for trace, path in files.items():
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
        out.append(
            [
                trace,
                f"{len(times):,}",
                f"{span / 60:.0f}",
                f"{len(times) / span:.2f}",
                f"{statistics.fmean(inputs) / 1e3:.1f}",
                f"{statistics.median(inputs) / 1e3:.1f}",
                f"{statistics.fmean(outputs):.0f}",
                f"{100 * repeated / max(1, blocks):.0f}%",
            ]
        )
    header = [
        "trace",
        "requests",
        "minutes",
        "req/s",
        "mean input (K tok)",
        "median input (K tok)",
        "mean output (tok)",
        "repeated blocks",
    ]
    write_table("t_trace_stats_long", header, out)
    write_table(
        "t_trace_stats",
        ["Trace", "Req/s", "Input (K)", "Output", "Repeated"],
        [[r[0], r[3], r[4], r[6], r[7]] for r in out],
        breaks=(len(TRACES),),
    )
    return out
