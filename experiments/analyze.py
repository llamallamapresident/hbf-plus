"""Figures and tables from experiments/results/summary.csv.

    python experiments/summarize.py && python experiments/analyze.py

Writes PDF and PNG figures to experiments/figures/ and CSV and LaTeX tables to
experiments/tables/. Every figure uses one y-axis, the same categorical colors
in a fixed order per system (never cycled), and marker shapes as a second cue.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

import cost  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "experiments/results/summary.csv"
FIGS = ROOT / "experiments/figures"
TABLES = ROOT / "experiments/tables"
SLO_SHARE = 95.0
TRACES = ("traceA", "traceB", "coder", "thinking")
# Full-trace request rates (requests per second) and mean output tokens.
NATIVE_QPS = {
    "traceA": 43058 / 7199,
    "traceB": 172800 / 7200,
    "coder": 43011 / 7199,
    "thinking": 10812 / 7192,
}
# Fixed color and marker per system (dataviz reference palette, light mode).
STYLE = {
    "8H+SSD4": ("#257de0", "o"),
    "4H+SSD4": ("#f47230", "s"),
    "4H+4F": ("#00b894", "^"),
    "8H+4F": ("#f2a600", "D"),
    "2H+6F": ("#ee7fac", "v"),
    "8H+SSD16": ("#008a17", "P"),
    "4H+SSD16": ("#6a4ce2", "X"),
    "paper-SSD12": ("#257de0", "o"),
    "paper-HBF2": ("#00b894", "^"),
}
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.5,
        "savefig.dpi": 220,
        "figure.dpi": 110,
        "pdf.fonttype": 42,
        "figure.constrained_layout.use": True,
    }
)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def load_rows():
    with SUMMARY.open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def write_table(name, header, rows, caption_cols=None):
    TABLES.mkdir(parents=True, exist_ok=True)
    with (TABLES / f"{name}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    cols = caption_cols or ("l" + "r" * (len(header) - 1))

    def tex(cell):
        text = str(cell)
        for char in ("%", "_", "$", "#", "&"):
            text = text.replace(char, "\\" + char)
        return text.replace("+-", "$\\pm$")

    lines = [
        f"\\begin{{tabular}}{{{cols}}}",
        "\\toprule",
        " & ".join(tex(h) for h in header) + " \\\\",
        "\\midrule",
    ]
    lines += [" & ".join(tex(c) for c in row) + " \\\\" for row in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")


def select(rows, **conditions):
    out = []
    for row in rows:
        if all(
            (row.get(k) == v) if not callable(v) else v(row.get(k))
            for k, v in conditions.items()
        ):
            out.append(row)
    return out


def slo_capacity(points):
    """Largest load with >= 95% of requests in SLO, interpolated between grid points.

    ``points`` is [(load, slo_pct)]. Returns (load, censored): censored is
    "low" when even the lowest load fails and "high" when the highest passes.
    """
    points = sorted(points)
    if not points:
        return math.nan, "none"
    if points[0][1] < SLO_SHARE:
        return points[0][0], "low"
    for (l0, s0), (l1, s1) in zip(points, points[1:]):
        if s0 >= SLO_SHARE > s1:
            return l0 + (l1 - l0) * (s0 - SLO_SHARE) / (s0 - s1), ""
    return points[-1][0], "high"


def native_qps(trace):
    """Requests per second at load 1: Bailian constants, else from the file."""
    if trace in NATIVE_QPS:
        return NATIVE_QPS[trace]
    if trace not in _NATIVE_CACHE:
        import matrix

        times = [
            json.loads(line)["timestamp"]
            for line in open(ROOT / "dataset/external" / matrix.EXTERNAL[trace])
        ]
        _NATIVE_CACHE[trace] = len(times) / (max(times) - min(times))
    return _NATIVE_CACHE[trace]


_NATIVE_CACHE = {}


def capacity_table(
    rows,
    experiment,
    systems,
    policy="dropin",
    model="qwen3-32b",
    traces=TRACES,
    slo="slo_pct",
):
    """SLO capacity (requests/s) per (system, trace); ``experiment`` may be a tuple."""
    experiments = (experiment,) if isinstance(experiment, str) else tuple(experiment)
    result = {}
    for system in systems:
        for trace in traces:
            cells = select(
                rows,
                experiment=lambda e: e in experiments,
                system=system,
                trace=trace,
                policy=policy,
                model=model,
            )
            pts = [(num(r["load"]), num(r[slo])) for r in cells]
            if pts:
                load, censored = slo_capacity(pts)
                result[(system, trace)] = (load * native_qps(trace), censored, cells)
    return result


# ----------------------------------------------------------------------------
# E1: the paper's own comparison
# ----------------------------------------------------------------------------
def fig_paper(rows):
    cells = select(rows, experiment="E1", label="")
    if not cells:
        return
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9))
    table = []
    for ax, trace in zip(axes, TRACES):
        ratios_all, ratios_ok = [], []
        by_system = {}
        for system in ("paper-SSD12", "paper-HBF2"):
            pts = sorted(
                (num(r["load"]), num(r["e2e_mean_s"]), num(r["slo_pct"]))
                for r in select(cells, system=system, trace=trace)
            )
            by_system[system] = {p[0]: p for p in pts}
            if pts:
                color, marker = STYLE[system]
                ax.plot(
                    [p[0] for p in pts],
                    [p[1] for p in pts],
                    color=color,
                    marker=marker,
                    label=system.replace("paper-", ""),
                )
        ax.set_yscale("log")
        ax.set_title(trace)
        ax.set_xlabel("load (x native rate)")
        for load, (_, ssd, ssd_slo) in by_system.get("paper-SSD12", {}).items():
            hbf = by_system.get("paper-HBF2", {}).get(load)
            if hbf:
                ratios_all.append(hbf[1] / ssd)
                if ssd_slo >= SLO_SHARE and hbf[2] >= SLO_SHARE:
                    ratios_ok.append(hbf[1] / ssd)
        if ratios_all:
            table.append(
                [
                    trace,
                    f"{statistics.fmean(ratios_all):.2f}",
                    f"{statistics.fmean(ratios_ok):.2f}" if ratios_ok else "n/a",
                    f"{max(ratios_all):.2f}",
                ]
            )
    axes[0].set_ylabel("mean end-to-end latency (s)")
    axes[0].legend(frameon=False, loc="upper left")
    save(fig, "f1_paper_e2e")
    write_table(
        "t_paper_ratio",
        ["trace", "HBF2/SSD12, all loads", "HBF2/SSD12, both in SLO", "largest"],
        table,
    )


def media_sweep(rows):
    """Exposed fraction f from a 3.75x media-latency change (HBF Sucks? Eq. 7).

    f = (dT / T) / (1 - 1/k), with T the slow medium's mean E2E. Near
    saturation queueing makes dT nonlinear, so f above 100% means the
    first-order model does not apply there.
    """
    sweeps = [
        ("paper tier as printed", "E1", "paper-HBF2-8us", "paper-HBF2-30us"),
        (
            "paper tier, rank share + batched I/O",
            "E1M",
            "paper-HBF2-rank-batch-8us",
            "paper-HBF2-rank-batch-30us",
        ),
        (
            "paper tier, full correction",
            "E1M",
            "paper-HBF2-rank-batch-device-8us",
            "paper-HBF2-rank-batch-device-30us",
        ),
        ("4H+4F (HBFSim stack)", "E1M", "4H+4F-lat1x", "4H+4F-lat3.75x"),
    ]
    out = []
    for label, experiment, fast_name, slow_name in sweeps:
        for trace in TRACES:
            fast = select(rows, experiment=experiment, system=fast_name, trace=trace)
            slow = select(rows, experiment=experiment, system=slow_name, trace=trace)
            if fast and slow:
                tf, ts = num(fast[0]["e2e_mean_s"]), num(slow[0]["e2e_mean_s"])
                change = (ts - tf) / ts
                f = change / (1 - 1 / 3.75)
                out.append(
                    [
                        label,
                        trace,
                        fast[0]["load"],
                        f"{ts:.2f}",
                        f"{tf:.2f}",
                        f"{100 * change:.1f}%",
                        f"{100 * f:.1f}%",
                    ]
                )
    if out:
        cells = {(r[0], r[1]): f"{r[5]} ({r[6]})" for r in out}
        tiers = list(dict.fromkeys(r[0] for r in out))
        write_table(
            "t_media_wide",
            ["tier"] + list(TRACES),
            [[tier] + [cells.get((tier, t), "") for t in TRACES] for tier in tiers],
        )
        write_table(
            "t_media_sweep",
            [
                "tier",
                "trace",
                "load",
                "E2E slow (s)",
                "E2E fast (s)",
                "change",
                "exposed fraction f",
            ],
            out,
        )
    return out


# ----------------------------------------------------------------------------
# E2: package organization, SLO capacity
# ----------------------------------------------------------------------------
SYSTEMS = ("8H+SSD4", "4H+SSD4", "4H+4F", "8H+4F", "2H+6F")
SYSTEMS_ALL = SYSTEMS + ("8H+SSD16", "4H+SSD16")


def table_paper_fix(rows):
    """HBF-2 over SSD12 as printed and with each correction added in turn."""
    pairs = [
        ("as printed", "E1", "paper-SSD12", "paper-HBF2"),
        ("rank share", "E1C", "paper-SSD12-rank", "paper-HBF2-rank"),
        ("+ batched I/O", "E1C", "paper-SSD12-rank-batch", "paper-HBF2-rank-batch"),
        (
            "+ access path",
            "E1C",
            "paper-SSD12-rank-batch-path",
            "paper-HBF2-rank-batch-path",
        ),
        (
            "+ device model",
            "E1C",
            "paper-SSD12-rank-batch-device",
            "paper-HBF2-rank-batch-device",
        ),
    ]
    out = []
    for label, experiment, ssd_name, hbf_name in pairs:
        caps = capacity_table(rows, experiment, (ssd_name, hbf_name))
        for trace in TRACES:
            ssd_cap, hbf_cap = caps.get((ssd_name, trace)), caps.get((hbf_name, trace))
            ratios = []
            for cell in select(
                rows, experiment=experiment, system=hbf_name, trace=trace, label=""
            ):
                base = select(
                    rows,
                    experiment=experiment,
                    system=ssd_name,
                    trace=trace,
                    load=lambda v, l=cell["load"]: num(v) == num(l),
                )
                if (
                    base
                    and num(base[0]["slo_pct"]) >= SLO_SHARE
                    and num(cell["slo_pct"]) >= SLO_SHARE
                ):
                    ratios.append(num(cell["e2e_mean_s"]) / num(base[0]["e2e_mean_s"]))
            if ssd_cap and hbf_cap:
                out.append(
                    [
                        label,
                        trace,
                        f"{statistics.fmean(ratios):.2f}" if ratios else "n/a",
                        f"{hbf_cap[0] / ssd_cap[0]:.2f}",
                    ]
                )
    if out:
        write_table(
            "t_paper_fix",
            ["accounting", "trace", "E2E ratio (loads in SLO)", "SLO capacity ratio"],
            out,
        )
        # Compact view for the report: one row per accounting step, each
        # trace as "E2E ratio / capacity ratio".
        cells = {(r[0], r[1]): f"{r[2]} / {r[3]}" for r in out}
        steps = list(dict.fromkeys(r[0] for r in out))
        write_table(
            "t_paper_fix_wide",
            ["accounting"] + list(TRACES),
            [[step] + [cells.get((step, t), "") for t in TRACES] for step in steps],
        )


def fig_capacity(rows):
    caps = capacity_table(rows, ("E2", "E2B"), SYSTEMS_ALL)
    if not caps:
        return {}
    fig, ax = plt.subplots(figsize=(6.8, 2.1))
    width = 0.12
    table = []
    systems = [s for s in SYSTEMS_ALL if any((s, t) in caps for t in TRACES)]
    for i, system in enumerate(systems):
        color, _ = STYLE[system]
        xs, ys = [], []
        for j, trace in enumerate(TRACES):
            base = caps.get(("8H+SSD4", trace))
            value = caps.get((system, trace))
            if base and value and base[0] > 0:
                xs.append(j + (i - (len(systems) - 1) / 2) * width)
                ys.append(value[0] / base[0])
        ax.bar(xs, ys, width=width - 0.02, color=color, label=system, zorder=3)
    for trace in TRACES:
        table.append(
            [trace]
            + [
                (
                    (
                        f"{caps[(s, trace)][0]:.2f}"
                        + ("*" if caps[(s, trace)][1] else "")
                    )
                    if (s, trace) in caps
                    else "n/a"
                )
                for s in systems
            ]
        )
    ax.axhline(1.0, color=MUTED, linewidth=0.8, zorder=2)
    ax.set_xticks(range(len(TRACES)), TRACES)
    ax.set_ylabel("SLO capacity vs 8H+SSD4")
    ax.legend(
        frameon=False,
        ncol=len(systems),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        fontsize=6.5,
        columnspacing=1.0,
    )
    save(fig, "f2_capacity")
    write_table("t_capacity", ["trace"] + list(systems), table)
    return caps


def fig_load_curves(rows):
    cells = select(rows, experiment="E2")
    if not cells:
        return
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9))
    for ax, trace in zip(axes, TRACES):
        for system in SYSTEMS:
            pts = sorted(
                (num(r["load"]), num(r["ttft_p99_s"]))
                for r in select(cells, system=system, trace=trace)
            )
            if pts:
                color, marker = STYLE[system]
                ax.plot(
                    [p[0] for p in pts],
                    [p[1] for p in pts],
                    color=color,
                    marker=marker,
                    label=system,
                )
        ax.axhline(2.0, color=MUTED, linestyle=(0, (3, 2)), linewidth=0.8)
        ax.set_yscale("log")
        ax.set_title(trace)
        ax.set_xlabel("load (x native rate)")
    axes[0].set_ylabel("p99 TTFT (s)")
    axes[-1].legend(frameon=False, fontsize=6, loc="lower right")
    save(fig, "f3_ttft_load")


# ----------------------------------------------------------------------------
# E2/E3: flash traffic, endurance and policies
# ----------------------------------------------------------------------------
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


def fig_policies(rows):
    systems = ("8H+SSD4", "4H+4F", "8H+4F")
    if not select(rows, experiment="E3"):
        return
    table = []
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.0))
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    width = 0.16
    for i, policy in enumerate(POLICIES):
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
        xs = [j + (i - 2) * width for j in range(len(TRACES))]
        axes[0].bar(
            xs,
            writes,
            width=width - 0.02,
            color=colors[i],
            label=POLICY_LABEL[policy],
            zorder=3,
        )
        axes[1].bar(xs, ttft, width=width - 0.02, color=colors[i], zorder=3)
    for ax, title in zip(
        axes, ("flash bytes written vs drop-in", "mean TTFT vs drop-in")
    ):
        ax.set_xticks(range(len(TRACES)), TRACES)
        ax.set_title(title)
        ax.axhline(1.0, color=MUTED, linewidth=0.8)
    axes[0].set_yscale("log")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=5, loc="outside upper center")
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
                        (
                            f"{num(cell['life_years']):.1f}"
                            if num(cell["life_years"]) < 1e4
                            else "> 10k"
                        ),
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
                    tlc.append(
                        life * 3_000 / pe
                    )  # TLC endurance, as HBF Sucks? assumes
            if lives:
                fmt = lambda v: f"{v:.1f}" if v < 1e4 else "> 10k"  # noqa: E731
                out.append(
                    [
                        system,
                        POLICY_LABEL[policy],
                        f"{statistics.median(per_day):.0f}",
                        f"{statistics.median(dwpd):.2f}",
                        fmt(min(lives)),
                        fmt(min(tlc)) if tlc else "n/a",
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
                compact.append([policy, ssd[2], ssd[4], hbf[2], hbf[4], hbf[5]])
        write_table(
            "t_endurance_compact",
            [
                "policy",
                "SSD TB/day",
                "SSD life (y)",
                "HBF TB/day",
                "SLC life (y)",
                "TLC life (y)",
            ],
            compact,
        )


# ----------------------------------------------------------------------------
# E4: eviction and admission
# ----------------------------------------------------------------------------
def fig_eviction(rows):
    """Flash-served tokens per eviction policy and admission rule (E4)."""
    from matplotlib.patches import Patch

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
                            f"{100 * num(r['evicted_unread_blocks']) / max(1.0, num(r['evicted_blocks'])):.0f}",
                            f"{num(r['e2e_mean_s']):.2f}",
                        ]
                    )
            ax.bar(xs, ys, width=0.14, color=colors[i], zorder=3)
        ax.set_xticks(
            range(len(groups)),
            ["A, always", "A, 2nd hit", "coder, always", "coder, 2nd hit"],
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


# ----------------------------------------------------------------------------
# E5: device sensitivity
# ----------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------
# E6: MoE weights in HBF and EPLB
# ----------------------------------------------------------------------------
def reclaim_life(cells):
    """Shortest weights read-reclaim life over a MoE arm's loads within the SLO."""
    lives = [
        weights_reclaim_life(r)
        for r in cells
        if num(r["slo_pct"]) >= SLO_SHARE
        and num(r.get("hbf_weight_bytes_per_gpu") or 0) > 0
    ]
    lives = [v for v in lives if not math.isnan(v)]
    return f"{min(lives):.1f}" if lives else "n/a"


def fig_moe(rows):
    """Qwen3-235B-A22B SLO share against load, by package and weight placement."""
    cells = select(rows, experiment=lambda e: e in ("E6", "E6B"), model="qwen3-235b")
    if not cells:
        return
    # (system, label, legend, color, marker, panel); a color names one placement.
    arms = [
        ("8H+SSD4", "w0", "8H+SSD4, weights in HBM", "#257de0", "o", (0, 1)),
        ("4H+SSD4", "w0", "4H+SSD4, weights in HBM", "#f47230", "s", ()),
        ("4H+4F", "w0", "4H+4F, weights in HBM", "#00b894", "^", (0,)),
        ("4H+4F", "w50", "4H+4F, half the experts in HBF", "#f2a600", "D", (0,)),
        ("4H+4F", "w100", "4H+4F, all experts in HBF", "#ee7fac", "v", (0,)),
        ("2H+6F", "w100", "2H+6F, all experts in HBF", "#008a17", "P", (0,)),
        ("8H+4F", "w100", "8H+4F, all experts in HBF", "#6a4ce2", "X", (0,)),
        ("4H+4F-consensus", "w0", "4H+4F, weights in HBM", "#00b894", "^", (1,)),
        ("4H+4F-consensus", "w100", "4H+4F, all experts in HBF", "#ee7fac", "v", (1,)),
        ("2H+6F-consensus", "w100", "2H+6F, all experts in HBF", "#008a17", "P", (1,)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3), sharey=True)
    table = []
    for system, label, legend, color, marker, panels in arms:
        arm = select(cells, system=system, label=label)
        pts = sorted((num(r["load"]), num(r["slo_pct"])) for r in arm)
        if not pts:
            continue
        for panel in panels:
            axes[panel].plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                color=color,
                marker=marker,
                label=legend,
            )
        load, censored = slo_capacity(pts)
        weights = legend.split(", ", 1)[1]
        stack = (
            "consensus"
            if "consensus" in system
            else ("HBFSim" if "F" in system else "")
        )
        table.append(
            [
                system.replace("-consensus", ""),
                stack,
                weights,
                f"{load * NATIVE_QPS['traceA']:.2f}" + ("*" if censored else ""),
                f"{num(arm[0]['kv_capacity_tokens_per_gpu']) / 1e6:.2f}",
                f"{num(arm[0].get('hbf_weight_bytes_per_gpu') or 0) / 1e9:.0f}",
                reclaim_life(arm),
            ]
        )
    for ax, title in zip(
        axes, ("HBFSim stacks (262 GB/s each)", "consensus stacks (1 TB/s each)")
    ):
        ax.axhline(SLO_SHARE, color=MUTED, linestyle=(0, (3, 2)), linewidth=0.8)
        ax.set_xlabel("load (x traceA native rate)")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=5.5, loc="lower left")
    axes[0].set_ylabel("requests within SLO (%)")
    save(fig, "f7_moe")
    write_table(
        "t_moe",
        [
            "system",
            "HBF stack",
            "weights",
            "SLO capacity (req/s)",
            "KV (M tok/GPU)",
            "HBF weights (GB/GPU)",
            "reclaim life (y)",
        ],
        table,
    )
    placement = []
    for strategy in ("linear", "round_robin", "eplb"):
        for cell in select(cells, system="8H+SSD4", label=f"place-{strategy}"):
            placement.append(
                [
                    strategy.replace("_", "-"),
                    cell["load"],
                    f"{num(cell['e2e_mean_s']):.2f}",
                    f"{num(cell['tbt_mean_s']) * 1e3:.1f}",
                    f"{num(cell['slo_pct']):.1f}",
                ]
            )
    if placement:
        write_table(
            "t_placement",
            ["placement", "load", "E2E (s)", "TBT (ms)", "in SLO (%)"],
            placement,
        )


# ----------------------------------------------------------------------------
# Intervals across windows
# ----------------------------------------------------------------------------
T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57}


def mean_ci(values):
    values = [v for v in values if not math.isnan(v)]
    if len(values) < 2:
        return (values[0] if values else math.nan), math.nan
    half = T95.get(len(values), 2.0) * statistics.stdev(values) / math.sqrt(len(values))
    return statistics.fmean(values), half


def fig_windows(rows):
    cells = select(rows, experiment="WINDOWS")
    if not cells:
        return
    table = []
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.0), sharex=True)
    for ax, load in zip(axes, ("1", "1.5")):
        for i, system in enumerate(SYSTEMS):
            at_load = lambda v, l=load: num(v) == num(l)  # noqa: E731
            base = {
                r["window"]: num(r["e2e_mean_s"])
                for r in select(cells, system="8H+SSD4", load=at_load)
            }
            own = {
                r["window"]: num(r["e2e_mean_s"])
                for r in select(cells, system=system, load=at_load)
            }
            ratios = [own[w] / base[w] for w in own if w in base]
            mean, half = mean_ci(ratios)
            color, marker = STYLE[system]
            ax.errorbar(
                [i],
                [mean],
                yerr=[[half], [half]] if not math.isnan(half) else None,
                fmt=marker,
                color=color,
                capsize=3,
                markersize=5,
            )
            raw_mean, raw_half = mean_ci(list(own.values()))
            table.append(
                [
                    system,
                    load,
                    len(own),
                    f"{raw_mean:.2f} +- {raw_half:.2f}",
                    f"{mean:.3f} +- {half:.3f}",
                ]
            )
        ax.set_xticks(range(len(SYSTEMS)), SYSTEMS)
        ax.axhline(1.0, color=MUTED, linewidth=0.8)
        ax.set_title(f"traceA windows at {load}x load")
        ax.set_ylabel("E2E vs 8H+SSD4")
    save(fig, "f8_windows")
    write_table(
        "t_windows",
        [
            "system",
            "load",
            "windows",
            "mean E2E (s), 95% CI",
            "ratio to 8H+SSD4, 95% CI",
        ],
        table,
    )


# ----------------------------------------------------------------------------
# Cost
# ----------------------------------------------------------------------------
LAYOUT = {
    "8H+SSD4": (8, 0, 4),
    "4H+SSD4": (4, 0, 4),
    "4H+4F": (4, 4, 0),
    "8H+4F": (8, 4, 0),
    "2H+6F": (2, 6, 0),
    "8H+SSD16": (8, 0, 16),
}


def median_life(caps, system):
    """Median wear-out life (years) of a system's flash over its E2 cells."""
    lives = [
        num(c["life_years"])
        for t in TRACES
        for c in (caps.get((system, t)) or (0, 0, []))[2]
    ]
    lives = [v for v in lives if not math.isnan(v)]
    return statistics.median(lives) if lives else float("inf")


def fig_cost(rows, caps):
    """Cost per token relative to 8H+SSD4 across HBF prices.

    Cost per token = node $/hour over SLO capacity. Flash is amortized over
    five years or its median measured wear-out life, whichever is shorter.
    """
    if not caps:
        return
    out = []
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    base_life = median_life(caps, "8H+SSD4")
    base_node = cost.node_usd_per_hour(8, 0, 4, 0.0, flash_life_years=base_life)
    prices = cost.HBF_PRICE_SWEEP
    for system in ("4H+4F", "8H+4F", "2H+6F", "8H+SSD16"):
        color, marker = STYLE[system]
        ratios = []
        for trace in TRACES:
            base, own = caps.get(("8H+SSD4", trace)), caps.get((system, trace))
            if base and own and base[0] > 0 and not base[1] and not own[1]:
                ratios.append(own[0] / base[0])
        if not ratios:
            continue
        ratio = math.exp(statistics.fmean(math.log(r) for r in ratios))
        hbm, hbf, ssd = LAYOUT[system]
        life = median_life(caps, system)
        rel = [
            (
                cost.node_usd_per_hour(hbm, hbf, ssd, price, flash_life_years=life)
                / ratio
            )
            / base_node
            for price in prices
        ]
        ax.plot(prices, rel, color=color, marker=marker, label=system)
        p_star = (
            cost.break_even_hbf_price(
                ratio,
                hbm,
                hbf,
                baseline_flash_life_years=base_life,
                flash_life_years=life,
            )
            if hbf
            else float("nan")
        )
        out.append(
            [
                system,
                str(len(ratios)),
                f"{ratio:.3f}",
                f"{min(life, 99):.1f}",
                ("n/a" if not hbf else (f"{p_star:.0f}" if p_star > 0 else "none")),
                f"{100 * (rel[prices.index(1.55)] - 1):+.1f}%",
            ]
        )
    ax.axhline(1.0, color=MUTED, linewidth=0.8)
    ax.axvline(
        cost.HBF_CENTRAL_USD_PER_GB, color=MUTED, linestyle=(0, (3, 2)), linewidth=0.8
    )
    ax.set_xlabel("HBF price ($/GB)")
    ax.set_ylabel("cost per token vs 8H+SSD4")
    ax.legend(frameon=False, fontsize=6)
    save(fig, "f9_cost")
    write_table(
        "t_cost",
        [
            "system",
            "traces",
            "SLO capacity vs 8H+SSD4",
            "flash life (y)",
            "break-even HBF $/GB",
            "cost per token at $1.55/GB",
        ],
        out,
    )


def geo_ratio(caps, system, base="8H+SSD4"):
    """Geometric-mean capacity ratio over traces where neither estimate is censored."""
    ratios = []
    for trace in TRACES:
        a, b = caps.get((system, trace)), caps.get((base, trace))
        if a and b and b[0] > 0 and not a[1] and not b[1]:
            ratios.append(a[0] / b[0])
    return (
        math.exp(statistics.fmean(math.log(r) for r in ratios)) if ratios else math.nan
    )


# ----------------------------------------------------------------------------
# Extension: device-model ablation, block granularity, public traces
# ----------------------------------------------------------------------------
ABL_STEPS = ("none", "path", "overlap", "rw", "gc", "full", "gccopy")
ABL_LABEL = {
    "none": "TokenSim timing",
    "path": "+ access path",
    "overlap": "+ overlapped I/O",
    "rw": "+ read behind program",
    "gc": "+ erase-unit reclaim",
    "full": "+ read reclaim",
    "gccopy": "reclaim by copying",
}


def table_ablation(rows):
    """Largest mean-latency change each device piece adds, per system (ABL).

    Pieces are added in turn; each column is the change from the previous
    step, the largest in magnitude over traceA and coder at two loads.
    """
    cells = select(rows, experiment="ABL")
    if not cells:
        return []
    steps = ("none", "path", "overlap", "rw", "gc", "full")
    columns = [(t, l) for t in ("traceA", "coder") for l in (LOW[t], MID[t])]
    out = []
    for name in ("8H+SSD4", "4H+4F", "8H+4F"):
        row = [name]
        for prev, step in zip(steps, steps[1:]):
            changes = []
            for trace, load in columns:
                at = lambda v, l=load: num(v) == num(l)  # noqa: E731
                a = select(cells, system=f"{name}-dev-{prev}", trace=trace, load=at)
                b = select(cells, system=f"{name}-dev-{step}", trace=trace, load=at)
                if a and b:
                    changes.append(num(b[0]["e2e_mean_s"]) / num(a[0]["e2e_mean_s"]) - 1)
            row.append(f"{100 * max(changes, key=abs):+.1f}%" if changes else "n/a")
        out.append(row)
    write_table(
        "t_ablation",
        [
            "system",
            "access path",
            "overlapped I/O",
            "read behind program",
            "erase-unit reclaim",
            "read reclaim",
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
                    f"{load * NATIVE_QPS['traceA']:.2f}" + (" (>)" if censored == "high" else ""),
                    f"{num(r.get('gpu_prefix_hit_rate', 'nan')):.3f}",
                    f"{num(r.get('flash_hit_tokens', 'nan')) / 1e6:.2f}",
                    f"{num(r.get('flash_bytes_written_per_day', 'nan')) / 1e12:.0f}",
                    f"{num(r.get('e2e_mean_s', 'nan')):.2f}",
                ]
            )
    if not out:
        return {}
    write_table(
        "t_block",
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


TRACE_SHARE = 90.0  # public traces plateau below 95% (Section 6.2)


def fig_traces(rows):
    """Long-context SLO attainment against load on the public traces (CALX, X1).

    Some requests miss the SLO at any load, so attainment plateaus below 95%
    on two traces. The figure shows the whole curve and the table the largest
    load with at least 90% of requests in SLO.
    """
    import matrix

    traces = tuple(matrix.EXTERNAL)
    cells = select(
        rows, experiment=lambda e: e in ("CALX", "X1"), policy="dropin"
    )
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
            share = SLO_SHARE
            globals()["SLO_SHARE"] = TRACE_SHARE
            try:
                load, censored = slo_capacity(pts)
            finally:
                globals()["SLO_SHARE"] = share
            caps[(system, trace)] = (load * native_qps(trace), censored)
        ax.axhline(TRACE_SHARE, color=MUTED, linestyle=(0, (3, 2)), linewidth=0.8)
        ax.set_xscale("log")
        ax.set_title(trace)
        ax.set_xlabel("load (x native rate)")
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("requests within SLO (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=len(systems), loc="outside upper center")
    save(fig, "f11_traces")
    for trace in traces:
        table.append(
            [trace, f"{native_qps(trace):.2f}"]
            + [
                (
                    f"{caps[(s, trace)][0]:.2f}"
                    + {"high": " (>)", "low": " (<)"}.get(caps[(s, trace)][1], "")
                )
                if (s, trace) in caps
                else "n/a"
                for s in systems
            ]
        )
    write_table("t_traces", ["trace", "native req/s"] + systems, table)
    return caps


def table_trace_policies(rows):
    """Write policies on the public traces (X2), against drop-in at the same load."""
    import matrix

    cells = select(rows, experiment=lambda e: e in ("X1", "X2", "CALX"))
    out = []
    for trace in matrix.EXTERNAL:
        for system in ("8H+SSD4", "4H+4F", "8H+4F"):
            for r in select(cells, system=system, trace=trace, policy=lambda p: p != "dropin"):
                at = lambda v, l=r["load"]: num(v) == num(l)  # noqa: E731
                base = select(cells, system=system, trace=trace, policy="dropin", load=at)
                if not base:
                    continue
                b = base[0]
                written = num(b["flash_write_bytes"])
                out.append(
                    [
                        trace,
                        system,
                        r["load"],
                        POLICY_LABEL.get(r["policy"], r["policy"]),
                        f"{100 * (1 - num(r['flash_write_bytes']) / written):.0f}%"
                        if written
                        else "n/a",
                        f"{num(r['reads_per_write']):.2f}",
                        f"{100 * (num(r['e2e_mean_s']) / num(b['e2e_mean_s']) - 1):+.1f}%",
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
                cell = select(cells, system=f"4H+4F-{preset}", policy=policy, trace=trace)
                if base and cell:
                    change = num(cell[0]["e2e_mean_s"]) / num(base[0]["e2e_mean_s"]) - 1
                    row.append(f"{100 * change:+.1f}%")
                else:
                    row.append("")
        out.append(row)
    if any(any(c for c in r[1:]) for r in out):
        write_table(
            "t_presets",
            ["stack", "traceA drop-in", "coder drop-in", "traceA wb+reuse", "coder wb+reuse"],
            out,
        )
    return out


def weights_reclaim_life(row, pages_per_block=256, threshold=1e6):
    """Years until read-disturb reclaim alone wears out a GPU's HBF.

    Each block of ``pages_per_block`` pages is rewritten after ``threshold``
    page reads (Choi et al.), so reclaim writes are read bytes x N / T.
    """
    read = num(row.get("hbf_weight_read_bytes_per_gpu", "nan"))
    duration = num(row.get("duration_s", "nan"))
    capacity = num(row.get("flash_capacity_bytes", "nan")) / 8  # per GPU
    pe = num(row.get("pe_cycles", "nan"))
    if not (read > 0 and duration > 0 and capacity > 0 and pe > 0):
        return math.nan
    per_day = read * pages_per_block / threshold / duration * 86_400
    return capacity * pe / per_day / 365


def trace_stats_table():
    """Workload statistics for the Bailian and public traces the study replays."""
    import matrix

    files = {t: ROOT / f"dataset/bailian/qwen_{t}_blksz_16.jsonl" for t in TRACES}
    files.update({t: ROOT / "dataset/external" / f for t, f in matrix.EXTERNAL.items()})
    out = []
    for trace, path in files.items():
        if not path.exists():
            continue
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
    write_table(
        "t_trace_stats",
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
    return out


PCT = "\\%"


def write_numbers(rows, caps):
    """LaTeX macros for the numbers the report's text quotes (tables/numbers.tex)."""
    pct = lambda v: f"{100 * v:.0f}" + PCT if not math.isnan(v) else "n/a"  # noqa: E731
    values = {}
    # Paper as printed, traceA, loads where both systems meet the SLO.
    ratios = []
    for cell in select(
        rows, experiment="E1", system="paper-HBF2", trace="traceA", label=""
    ):
        base = select(
            rows,
            experiment="E1",
            system="paper-SSD12",
            trace="traceA",
            load=lambda v, l=cell["load"]: num(v) == num(l),
        )
        if (
            base
            and num(base[0]["slo_pct"]) >= SLO_SHARE
            and num(cell["slo_pct"]) >= SLO_SHARE
        ):
            ratios.append(num(cell["e2e_mean_s"]) / num(base[0]["e2e_mean_s"]))
    values["PAPERTRACEA"] = f"{statistics.fmean(ratios):.2f}" if ratios else "n/a"
    sweep = {(r[0], r[1]): r for r in media_sweep(rows)}
    printed = sweep.get(("paper tier as printed", "traceA"))
    fixed = sweep.get(("paper tier, full correction", "traceA"))
    values["MEDIAASPRINTED"] = printed[5].replace("%", PCT) if printed else "n/a"
    values["MEDIAFIXED"] = fixed[5].replace("%", PCT) if fixed else "n/a"
    values["PKGLOSS"] = pct(1 - geo_ratio(caps, "4H+SSD4"))
    values["MEDIAGAIN"] = pct(geo_ratio(caps, "8H+4F") - 1)
    values["SSDSIXTEENGAIN"] = pct(geo_ratio(caps, "8H+SSD16") - 1)
    values["HBFTWOLOSS"] = pct(1 - geo_ratio(caps, "4H+4F"))
    windows = select(rows, experiment="WINDOWS")
    for name, system in (("WINFOURFOUR", "4H+4F"), ("WINEIGHTFOUR", "8H+4F")):
        at1 = lambda v: num(v) == 1.0  # noqa: E731
        base = {
            r["window"]: num(r["e2e_mean_s"])
            for r in select(windows, system="8H+SSD4", load=at1)
        }
        own = {
            r["window"]: num(r["e2e_mean_s"])
            for r in select(windows, system=system, load=at1)
        }
        mean, half = mean_ci([own[w] / base[w] for w in own if w in base])
        values[name] = (
            f"{100 * abs(mean - 1):.0f}{PCT} ($\\pm${100 * half:.0f}{PCT})"
            if not math.isnan(mean)
            else "n/a"
        )
    for name, system in (("ASYNCSSD", "8H+SSD4"), ("ASYNCHBF", "8H+4F")):
        cell = policy_cell(rows, system, "async", "traceA", LOW["traceA"])
        values[name] = f"{num(cell['e2e_mean_s']):.2f}\\,s" if cell else "n/a"
    cuts = []
    for trace in TRACES:
        base = policy_cell(rows, "4H+4F", "dropin", trace, LOW[trace])
        for policy in ("selective", "writeback-reuse"):
            cell = policy_cell(rows, "4H+4F", policy, trace, LOW[trace])
            if base and cell and num(base["flash_write_bytes"]) > 0:
                cuts.append(
                    1 - num(cell["flash_write_bytes"]) / num(base["flash_write_bytes"])
                )
    values["WRITECUT"] = (
        f"{100 * min(cuts):.0f} to {100 * max(cuts):.0f}{PCT}" if cuts else "n/a"
    )
    moe = select(rows, experiment=lambda e: e in ("E6", "E6B"), model="qwen3-235b")

    def moe_cap(system, label):
        pts = [
            (num(r["load"]), num(r["slo_pct"]))
            for r in select(moe, system=system, label=label)
        ]
        return slo_capacity(pts)[0] if pts else math.nan

    values["MOEPKG"] = pct(1 - moe_cap("4H+4F", "w0") / moe_cap("8H+SSD4", "w0"))
    values["MOECONSHBM"] = (
        f"{moe_cap('4H+4F-consensus', 'w100') / moe_cap('4H+4F', 'w0'):.2f}"
    )
    with (TABLES / "t_cost.csv").open() as f:
        cost_rows = {r["system"]: r for r in csv.DictReader(f)}
    values["BREAKEVEN"] = "\\$" + cost_rows.get("8H+4F", {}).get(
        "break-even HBF $/GB", "n/a"
    )
    with (TABLES / "t_paper_fix.csv").open() as f:
        fixed_rows = [
            r for r in csv.DictReader(f) if r["accounting"] == "+ device model"
        ]
    by_trace = {r["trace"]: r for r in fixed_rows}
    a = by_trace.get("traceA", {})
    values["COMPAREFIXED"] = f"{a.get('E2E ratio (loads in SLO)', 'n/a')} times"
    caps_fixed = [(t, num(r["SLO capacity ratio"])) for t, r in by_trace.items()]
    lower = [f"{t} {100 * (1 - c):.0f}{PCT} lower" for t, c in caps_fixed if c < 0.995]
    higher = [
        f"{t} {100 * (c - 1):.0f}{PCT} higher" for t, c in caps_fixed if c > 1.005
    ]
    values["COMPARECAP"] = ", ".join(lower + higher) or "n/a"
    lines = ["\\newcommand{\\" + k + "}{" + v + "}" for k, v in values.items()]
    (TABLES / "numbers.tex").write_text("\n".join(lines) + "\n")
    return values


def main():
    rows = load_rows()
    fig_paper(rows)
    media_sweep(rows)
    table_paper_fix(rows)
    caps = fig_capacity(rows)
    fig_load_curves(rows)
    fig_policies(rows)
    table_traffic(rows)
    fig_endurance(rows)
    fig_eviction(rows)
    fig_sensitivity(rows)
    fig_moe(rows)
    fig_windows(rows)
    fig_cost(rows, caps)
    table_ablation(rows)
    table_block(rows)
    fig_traces(rows)
    table_trace_policies(rows)
    table_presets(rows)
    trace_stats_table()
    print(write_numbers(rows, caps))
    print("figures ->", FIGS, "tables ->", TABLES)


if __name__ == "__main__":
    main()
