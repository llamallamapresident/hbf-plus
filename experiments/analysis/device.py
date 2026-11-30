"""E5, ABL and BLOCK: device sensitivity, device-model ablation and block size."""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker

from .common import (
    MUTED,
    NATIVE_QPS,
    STYLE,
    num,
    save,
    select,
    slo_capacity,
    write_table,
)
from .policies import LOW, MID, POLICY_LABEL


def fig_sensitivity(rows):
    cells = select(rows, experiment="E5")
    if not cells:
        return
    groups = {
        "read GB/s per stack": [
            ("rd25", 25),
            ("rd66", 66),
            ("rd131", 131),
            ("base", 262),
            ("rd1000", 1000),
        ],
        "write GB/s per stack": [("wr3.5", 3.5), ("base", 14), ("wr56", 56)],
        "read latency (us)": [
            ("base", 4),
            ("lat12", 12),
            ("lat30", 30),
            ("lat100", 100),
        ],
    }
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 1.9), sharey=True)
    table = []
    for ax, (xlabel, variants) in zip(axes, groups.items()):
        for k, (policy, color, marker) in enumerate(
            (("dropin", "#257de0", "o"), ("writeback-reuse", "#f47230", "s"))
        ):
            for trace, style in (("traceA", "-"), ("coder", (0, (3, 2)))):
                base = select(cells, system="4H+4F-base", policy=policy, trace=trace)
                pts = []
                for name, x in variants:
                    cell = select(
                        cells, system=f"4H+4F-{name}", policy=policy, trace=trace
                    )
                    if cell and base:
                        pts.append(
                            (x, num(cell[0]["e2e_mean_s"]) / num(base[0]["e2e_mean_s"]))
                        )
                        table.append(
                            [
                                xlabel,
                                name,
                                POLICY_LABEL[policy],
                                trace,
                                f"{num(cell[0]['e2e_mean_s']):.2f}",
                                f"{num(cell[0]['ttft_p99_s']):.2f}",
                            ]
                        )
                if pts:
                    ax.plot(
                        [p[0] for p in pts],
                        [p[1] for p in pts],
                        color=color,
                        marker=marker,
                        linestyle=style,
                        label=f"{POLICY_LABEL[policy]}, {trace}",
                    )
        ax.set_xscale("log")
        ticks = [x for _, x in variants]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(xlabel)
        ax.axhline(1.0, color=MUTED, linewidth=0.8)
    axes[0].set_ylabel("mean E2E vs HBFSim stack")
    axes[0].legend(frameon=False, fontsize=6)
    save(fig, "f6_sensitivity")
    write_table(
        "t_sensitivity",
        ["knob", "variant", "policy", "trace", "E2E (s)", "p99 TTFT (s)"],
        table,
    )


def table_presets(rows):
    """Whole stacks from other HBF sources against the HBFSim stack (E5)."""
    import matrix

    cells = select(rows, experiment="E5")
    out = []
    for preset in matrix.E5_PRESETS:
        row = [preset]
        for policy in ("dropin", "writeback-reuse"):
            for trace in ("traceA", "coder"):
                base = select(cells, system="4H+4F-base", policy=policy, trace=trace)
                cell = select(
                    cells, system=f"4H+4F-{preset}", policy=policy, trace=trace
                )
                if base and cell:
                    change = num(cell[0]["e2e_mean_s"]) / num(base[0]["e2e_mean_s"]) - 1
                    row.append(f"{100 * change:+.1f}%")
                else:
                    row.append("")
        out.append(row)
    if any(any(c for c in r[1:]) for r in out):
        write_table(
            "t_presets",
            [
                "stack",
                "traceA drop-in",
                "coder drop-in",
                "traceA wb+reuse",
                "coder wb+reuse",
            ],
            out,
        )
    return out


def table_ablation(rows):
    """Largest mean-latency change each device piece adds (ABL).

    Pieces are added in turn; each column is the change from the previous
    step, the largest in magnitude over traceA and coder at two loads. One
    row per system and save policy (drop-in or asynchronous).
    """
    cells = select(rows, experiment="ABL")
    if not cells:
        return []
    steps = ("base", "path", "overlap", "rw", "gc", "erase", "full")
    columns = [(t, l) for t in ("traceA", "coder") for l in (LOW[t], MID[t])]
    out = []
    for name in ("8H+SSD4", "4H+4F", "8H+4F"):
        for policy, label in (("dropin", "drop-in"), ("async", "async")):
            row = [name, label]
            for prev, step in zip(steps, steps[1:]):
                changes = []
                for trace, load in columns:
                    at = lambda v, l=load: num(v) == num(l)  # noqa: E731
                    pick = dict(trace=trace, load=at, policy=policy)
                    a = select(cells, system=f"{name}-dev-{prev}", **pick)
                    b = select(cells, system=f"{name}-dev-{step}", **pick)
                    if a and b:
                        changes.append(
                            num(b[0]["e2e_mean_s"]) / num(a[0]["e2e_mean_s"]) - 1
                        )
                row.append(f"{100 * max(changes, key=abs):+.1f}%" if changes else "n/a")
            out.append(row)
    write_table(
        "t_ablation",
        [
            "system",
            "saves",
            "access path",
            "overlapped I/O",
            "reads behind programs",
            "erase-unit reclaim",
            "erase before program",
            "read reclaim and credits",
        ],
        out,
    )
    return out


def table_block(rows):
    """traceA paged and shared at 16, 128 and 512 tokens (BLOCK, with E2 at 16)."""
    out, caps = [], {}
    systems = ("8H+SSD4", "4H+4F", "8H+4F")
    for block, experiment, trace in (
        (16, "E2", "traceA"),
        (128, "BLOCK", "traceA-b128"),
        (512, "BLOCK", "traceA-b512"),
    ):
        cells = select(rows, experiment=experiment, trace=trace, policy="dropin")
        for system in systems:
            own = select(cells, system=system)
            pts = [(num(r["load"]), num(r["slo_pct"])) for r in own]
            if not pts:
                continue
            load, censored = slo_capacity(pts)
            caps[(system, block)] = load * NATIVE_QPS["traceA"]
            at1 = select(own, load=lambda v: num(v) == 1.0)
            r = at1[0] if at1 else {}
            out.append(
                [
                    str(block),
                    system,
                    f"{load * NATIVE_QPS['traceA']:.2f}"
                    + (" (>)" if censored == "high" else ""),
                    f"{num(r.get('gpu_prefix_hit_rate', 'nan')):.3f}",
                    f"{num(r.get('flash_hit_tokens', 'nan')) / 1e6:.2f}",
                    f"{num(r.get('flash_bytes_written_per_day', 'nan')) / 1e12:.0f}",
                    f"{num(r.get('e2e_mean_s', 'nan')):.2f}",
                ]
            )
    if not out:
        return {}
    write_table(
        "t_block_long",
        [
            "block (tokens)",
            "system",
            "SLO capacity (req/s)",
            "GPU hit rate at 1x",
            "flash hits at 1x (M tok)",
            "written at 1x (TB/day)",
            "E2E at 1x (s)",
        ],
        out,
    )
    by = {(r[1], r[0]): r for r in out}
    blocks = ("16", "128", "512")
    compact = [
        [system]
        + [by[(system, b)][2] if (system, b) in by else "" for b in blocks]
        + [by[(system, b)][5] if (system, b) in by else "" for b in blocks]
        for system in systems
    ]
    write_table(
        "t_block",
        ["system"] + [f"cap {b}" for b in blocks] + [f"TB/day {b}" for b in blocks],
        compact,
        header_tex=[
            r" & \multicolumn{3}{c}{Capacity (req/s)}"
            r" & \multicolumn{3}{c}{Writes (TB/day)} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r"Block (tokens) & 16 & 128 & 512 & 16 & 128 & 512 \\",
        ],
    )
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    for i, system in enumerate(systems):
        color, marker = STYLE[system]
        blocks = [b for b in (16, 128, 512) if (system, b) in caps]
        ax.plot(
            blocks,
            [caps[(system, b)] for b in blocks],
            color=color,
            marker=marker,
            label=system,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 128, 512], ["16", "128", "512"])
    ax.set_xlabel("KV block (tokens)")
    ax.set_ylabel("traceA SLO capacity (req/s)")
    ax.legend(frameon=False)
    save(fig, "f10_block")
    return caps
