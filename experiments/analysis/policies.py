"""E2, E3 and E4: flash traffic, endurance, write policies, eviction and admission."""

from __future__ import annotations

import math
import statistics

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from .common import INK, TRACES, num, save, select, write_table

POLICIES = ("dropin", "async", "selective", "writeback", "writeback-reuse")
POLICY_LABEL = {
    "dropin": "drop-in",
    "async": "async",
    "selective": "second-hit",
    "writeback": "write-back",
    "writeback-reuse": "write-back+reuse",
}
MID = {"traceA": "1.5", "traceB": "1.5", "coder": "0.5", "thinking": "1"}
LOW = {"traceA": "1", "traceB": "1", "coder": "0.2", "thinking": "0.3"}


def policy_cell(rows, system, policy, trace, load):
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


def fig_policies(rows):
    systems = ("8H+SSD4", "4H+4F", "8H+4F")
    if not select(rows, experiment="E3"):
        return
    table = []
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    colors = {
        "writeback": "#00b894",
        "selective": "#f47230",
        "writeback-reuse": "#f2a600",
    }
    shown = ("writeback", "selective", "writeback-reuse")
    width = 0.24
    for i, policy in enumerate(shown):
        writes, ttft = [], []
        for trace in TRACES:
            base = policy_cell(rows, "4H+4F", "dropin", trace, LOW[trace])
            cell = policy_cell(rows, "4H+4F", policy, trace, LOW[trace])
            if base and cell:
                writes.append(
                    num(cell["flash_write_bytes"]) / num(base["flash_write_bytes"])
                )
                ttft.append(num(cell["ttft_mean_s"]) / num(base["ttft_mean_s"]))
            else:
                writes.append(math.nan)
                ttft.append(math.nan)
        xs = [j + (i - 1) * width for j in range(len(TRACES))]
        ax.bar(
            xs,
            writes,
            width=width - 0.03,
            color=colors[policy],
            label=POLICY_LABEL[policy],
            zorder=3,
        )
    ax.set_xticks(range(len(TRACES)), TRACES)
    ax.set_ylabel("flash writes vs drop-in")
    ax.axhline(1.0, color=INK, linewidth=0.8, zorder=4)
    ax.set_ylim(0, 1.15)
    fig.legend(frameon=False, ncol=3, loc="outside upper center", handlelength=1.2)
    save(fig, "f4_policies")
    for system in systems:
        for policy in POLICIES:
            for trace in TRACES:
                cell = policy_cell(rows, system, policy, trace, LOW[trace])
                if not cell:
                    continue
                table.append(
                    [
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
                )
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


def table_traffic(rows):
    """Flash traffic per trace, against HBF Sucks? Table 8."""
    paper = {
        "traceA": (2.14, 38.21),
        "traceB": (4.90, 52.46),
        "coder": (1.14, 45.58),
        "thinking": (2.20, 44.12),
    }
    out = []
    for trace in TRACES:
        line = [trace, f"{paper[trace][0]:.2f}"]
        for system, policy in (
            ("paper-HBF2", "dropin"),
            ("4H+4F", "dropin"),
            ("4H+4F", "writeback-reuse"),
        ):
            experiment = (
                "E1"
                if system.startswith("paper")
                else ("E2" if policy == "dropin" else "E3")
            )
            cells = select(
                rows,
                experiment=experiment,
                system=system,
                policy=policy,
                trace=trace,
                load=lambda v, t=trace: num(v) == num(LOW[t]),
                label="",
            )
            line.append(f"{num(cells[0]['write_read_ratio']):.2f}" if cells else "n/a")
        cells = select(
            rows,
            experiment="E1",
            system="paper-HBF2",
            trace=trace,
            load=lambda v, t=trace: num(v) == num(LOW[t]),
        )
        line.append(
            f"{100 * num(cells[0]['gpu_prefix_hit_rate']):.1f}" if cells else "n/a"
        )
        line.append(f"{paper[trace][1]:.1f}")
        out.append(line)
    write_table(
        "t_traffic",
        [
            "trace",
            "paper W/R",
            "paper HBF-2 W/R",
            "4H+4F W/R",
            "4H+4F WB+reuse W/R",
            "GPU prefix hit %",
            "paper prefix hit %",
        ],
        out,
    )


def fig_endurance(rows):
    """Write volume and wear-out life per policy (node level, MID load)."""
    out = []
    for system in ("8H+SSD4", "4H+4F", "8H+4F"):
        for policy in POLICIES:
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
                    # A common TLC rating. HBF Sucks?'s preset uses 3,300,
                    # which would lengthen these lives by 10%.
                    tlc.append(life * 3_000 / pe)
            if lives:
                out.append(
                    [
                        system,
                        POLICY_LABEL[policy],
                        f"{statistics.median(per_day):.0f}",
                        f"{statistics.median(dwpd):.2f}",
                        format_life(min(lives)),
                        format_life(min(tlc)) if tlc else "n/a",
                    ]
                )
    if out:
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
        # Compact view: one row per policy, SSD and HBF side by side.
        by = {(r[0], r[1]): r for r in out}
        compact = []
        for policy in ("drop-in", "second-hit", "write-back+reuse"):
            ssd, hbf = by.get(("8H+SSD4", policy)), by.get(("4H+4F", policy))
            if ssd and hbf:

                def years(v):
                    # format_life gives "> 10k" or "n/a" for very long lives.
                    try:
                        v = float(v)
                    except ValueError:
                        return v
                    return f"{v:.1f}" if v < 10 else f"{v:.0f}"

                compact.append(
                    [
                        policy,
                        ssd[2],
                        years(ssd[4]),
                        hbf[2],
                        years(hbf[4]),
                        years(hbf[5]),
                    ]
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


def fig_eviction(rows):
    """Flash-served tokens per eviction policy and admission rule (E4)."""
    cells = select(rows, experiment="E4")
    if not cells:
        return
    evictions = ("lru", "fifo", "lfu", "arc", "s3fifo")
    names = {
        "lru": "LRU",
        "fifo": "FIFO",
        "lfu": "LFU",
        "arc": "ARC",
        "s3fifo": "S3-FIFO",
    }
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    groups = [(t, a) for t in ("traceA", "coder") for a in ("always", "second_hit")]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.1))
    table = []
    for ax, cap in zip(axes, ("32", "128")):
        for i, eviction in enumerate(evictions):
            xs, ys = [], []
            for j, (trace, admission) in enumerate(groups):
                cell = select(
                    cells,
                    system=f"4H+4F-cap{cap}G",
                    trace=trace,
                    label=f"{eviction}-{admission}",
                )
                if not cell:
                    continue
                xs.append(j + (i - 2) * 0.16)
                ys.append(num(cell[0]["flash_hit_tokens"]) / 1e6)
                for mode, suffix in (("drop", ""), ("copy", "-gccopy")):
                    row = select(
                        cells,
                        system=f"4H+4F-cap{cap}G{suffix}",
                        trace=trace,
                        label=f"{eviction}-{admission}",
                    )
                    if not row:
                        continue
                    r = row[0]
                    unread = num(r["evicted_unread_blocks"])
                    table.append(
                        [
                            f"{cap} GiB",
                            mode,
                            trace,
                            names[eviction],
                            admission.replace("_", "-"),
                            f"{num(r['flash_hit_tokens']) / 1e6:.2f}",
                            f"{num(r['flash_bytes_written_per_day']) / 1e12:.0f}",
                            f"{num(r.get('waf', 'nan')):.2f}",
                            f"{100 * unread / max(1.0, num(r['evicted_blocks'])):.0f}",
                            f"{num(r['e2e_mean_s']):.2f}",
                        ]
                    )
            ax.bar(xs, ys, width=0.14, color=colors[i], zorder=3)
        ax.set_xticks(
            range(len(groups)),
            [
                "traceA\nalways",
                "traceA\nsecond hit",
                "coder\nalways",
                "coder\nsecond hit",
            ],
        )
        ax.set_title(f"{cap} GiB of HBF per GPU for KV")
    axes[0].set_ylabel("tokens served from flash (M)")
    handles = [Patch(color=c, label=names[e]) for c, e in zip(colors, evictions)]
    fig.legend(handles=handles, frameon=False, ncol=5, loc="outside upper center")
    save(fig, "f5_eviction")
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
