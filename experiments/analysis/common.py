"""Paths, plot style and the table and capacity helpers every analysis uses.

``save`` and ``write_table`` read ``FIGS`` and ``TABLES`` when they write, so
assigning new paths to them (or passing ``figs`` and ``tables`` to
``analysis.main``) redirects the output.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "experiments/results/summary.csv"
FIGS = ROOT / "experiments/figures"
TABLES = ROOT / "experiments/tables"
SLO_SHARE = 95.0
TRACES = ("traceA", "traceB", "coder", "thinking")
# Full-trace request rates (requests per second) and mean output tokens.
# Public traces: requests over the span of the converted window
# (experiments/traces/, dataset/external/).
NATIVE_QPS = {
    "traceA": 43058 / 7199,
    "traceB": 172800 / 7200,
    "coder": 43011 / 7199,
    "thinking": 10812 / 7192,
    "conversation": 12031 / 3536.999,
    "toolagent": 23608 / 3536.999,
    "freeinference": 4737 / 7194.111,
    "weka": 3181 / 7194.476702,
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
# Package organizations compared for SLO capacity (E2, E2B).
SYSTEMS = ("8H+SSD4", "4H+SSD4", "4H+4F", "8H+4F", "2H+6F")
FIG2_ORDER = ("8H+4F", "8H+SSD16", "4H+SSD4", "4H+4F", "2H+6F")
SYSTEMS_ALL = SYSTEMS + ("8H+SSD16", "4H+SSD16")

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


def round_up(x: float, digits: int = 0) -> float:
    """``x`` rounded up to ``digits`` decimals, for a maximum the report states
    after "at most". A tolerance keeps exact values such as 2.0 from becoming 2.1."""
    scale = 10**digits
    return math.ceil(x * scale - 1e-9) / scale


def at_most(x: float, digits: int = 0) -> str:
    """``x`` rounded up and written with ``digits`` decimals, for a number the
    report states after "at most"."""
    return f"{round_up(x, digits):.{digits}f}"


def load_rows():
    with SUMMARY.open() as f:
        return list(csv.DictReader(f))


README_FIGURES = {"f2_capacity", "f4_policies"}  # also written as PNG
# Tables the report sets in LaTeX; every other table is written as CSV only.
REPORT_TABLES = {
    "t_paper_fix_wide",
    "t_media_wide",
    "t_capacity_policies",
    "t_closed_loop_compact",
    "t_endurance_compact",
    "t_moe",
    "t_cost",
    "t_block",
    "t_traces",
    "t_trace_stats",
    "t_dram_cost",
    "t_step_cost",
}


def save(fig, name):
    """Write ``name``.pdf without a timestamp, and a PNG for README figures."""
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIGS / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None}
    )
    if name in README_FIGURES:
        fig.savefig(FIGS / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


SYSTEM_NAMES = {
    "8H+SSD4",
    "4H+SSD4",
    "4H+4F",
    "8H+4F",
    "2H+6F",
    "8H+SSD16",
    "4H+SSD16",
    "7H+1F",
    "6H+2F",
    "5H+3F",
    "3H+5F",
    "8H+DRAM1T",
    "8H+DRAM2T",
}


def write_table(
    name, header, rows, caption_cols=None, header_tex=None, breaks=(), tex=True
):
    """Write ``name``.csv and a booktabs ``name``.tex.

    ``caption_cols`` is the column spec (default: first column left, the rest
    right). ``header_tex`` replaces the generated header row with raw LaTeX
    (for grouped headers), and ``breaks`` lists row indices preceded by a rule.
    ``tex=False`` writes only the CSV (long-form data the report does not set).
    System names are set in sans serif, a leading hyphen becomes a minus sign
    and a signed zero prints as 0.
    """
    TABLES.mkdir(parents=True, exist_ok=True)
    with (TABLES / f"{name}.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    if not tex or name not in REPORT_TABLES:
        (TABLES / f"{name}.tex").unlink(missing_ok=True)
        return
    cols = caption_cols or ("l" + "r" * (len(header) - 1))

    def tex_cell(cell):
        text = str(cell)
        if text in SYSTEM_NAMES:
            return f"\\textsf{{{text}}}"
        if re.fullmatch(r"[+-]?0(\.0+)?%?", text):
            return "0"
        for char in ("%", "_", "$", "#", "&"):
            text = text.replace(char, "\\" + char)
        text = text.replace("+-", "$\\pm$")
        if re.match(r"^-\d", text):
            text = "$-$" + text[1:]
        return text

    head = header_tex or [" & ".join(tex_cell(h) for h in header) + " \\\\"]
    lines = [f"\\begin{{tabular}}{{{cols}}}", "\\toprule", *head, "\\midrule"]
    for i, row in enumerate(rows):
        if i in breaks:
            lines.append("\\midrule")
        lines.append(" & ".join(tex_cell(c) for c in row) + " \\\\")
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


def slo_capacity(points, share=SLO_SHARE):
    """Largest load with >= ``share``% of requests in SLO, interpolated between grid points.

    ``points`` is [(load, slo_pct)]. Returns (load, censored): censored is
    "low" when even the lowest load fails and "high" when the highest passes.
    """
    points = sorted(points)
    if not points:
        return math.nan, "none"
    if points[0][1] < share:
        return points[0][0], "low"
    for (l0, s0), (l1, s1) in zip(points, points[1:]):
        if s0 >= share > s1:
            return l0 + (l1 - l0) * (s0 - share) / (s0 - s1), ""
    return points[-1][0], "high"


def native_qps(trace):
    """Requests per second at load 1."""
    return NATIVE_QPS[trace]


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
