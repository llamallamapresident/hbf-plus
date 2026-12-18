"""Shared helpers: load summary.csv, select rows, find SLO capacity, write tables and figures.

Every category module reads rows through these, so capacity and ratios mean the same everywhere.
"""

from __future__ import annotations

import csv
import math
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "experiments/results/summary.csv"
FIGS = ROOT / "experiments/figures"
TABLES = ROOT / "experiments/tables"
SLO_PERCENT = 95.0  # % of requests within the SLO for a load to count as sustained
LONG_SLO_PERCENT = 90.0  # the same on the public traces, whose attainment plateaus below 95%
TRACES = ("traceA", "traceB", "coder", "thinking")
BASELINE = "8H+SSD4"
# Requests per second at load 1: requests over the span of each trace file.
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
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
# Tables the paper inputs as LaTeX; the rest are CSV only.
REPORT_TABLES = {"t_cost", "t_endurance_compact"}
# Names set in sans serif in the LaTeX tables.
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


# parse a CSV field, NaN when empty
def num(x):
    """A CSV field as a float, NaN when empty or not a number."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


# round up for 'at most' numbers in the paper
def round_up(x: float, digits: int = 0) -> float:
    """``x`` rounded up to ``digits`` decimals; exact values such as 2.0 stay put."""
    scale = 10**digits
    return math.ceil(x * scale - 1e-9) / scale


# rounded-up text for 'at most' claims
def at_most(x: float, digits: int = 0) -> str:
    """``x`` rounded up as text, for a number the paper states after "at most"."""
    return f"{round_up(x, digits):.{digits}f}"


# read the committed summary.csv
def load_rows():
    """Every row of summary.csv as a dict of text fields."""
    with SUMMARY.open() as f:
        return list(csv.DictReader(f))


# filter rows by field values
def select(rows, **conditions):
    """Rows whose fields equal the given values; a callable value tests the field."""
    out = []
    for row in rows:
        if all(
            (row.get(k) == v) if not callable(v) else v(row.get(k))
            for k, v in conditions.items()
        ):
            out.append(row)
    return out


# interpolate the first downward crossing or report bounds
def slo_capacity(points, share=SLO_PERCENT):
    """Largest load with >= ``share``% of requests in SLO, interpolated between grid points.
    In: [(load, slo_pct)]. Out: (load, censored): "low" if the lowest load fails, "high" if the highest passes.
    """
    points = sorted(points)
    if not points:
        return math.nan, "none"
    # report a grid bound if even the lightest load misses the SLO target
    if points[0][1] < share:
        return points[0][0], "low"
    # interpolate the load at the first downward crossing of the SLO target
    for (l0, s0), (l1, s1) in zip(points, points[1:]):
        if s0 >= share > s1:
            return l0 + (l1 - l0) * (s0 - share) / (s0 - s1), ""
    # capacity is at least the highest tested load if no crossing was observed
    return points[-1][0], "high"


# convert load thresholds to requests per second
def capacity_table(
    rows,
    experiment,
    systems,
    policy="dropin",
    model="qwen3-32b",
    traces=TRACES,
    slo="slo_pct",
):
    """SLO capacity per (system, trace) from the cells of ``experiment`` (a name or tuple).

    Out: {(system, trace): (requests/s, censored, cells)}.
    """
    experiments = (experiment,) if isinstance(experiment, str) else tuple(experiment)
    result = {}
    for system in systems:
        for trace in traces:
            # compare loads with the model and write policy held fixed
            cells = select(
                rows,
                experiment=lambda e: e in experiments,
                system=system,
                trace=trace,
                policy=policy,
                model=model,
            )
            pts = [(num(r["load"]), num(r[slo])) for r in cells]  # load is a multiplier
            if pts:
                load, censored = slo_capacity(pts)
                # convert to requests per second and keep the source cells
                result[(system, trace)] = (load * NATIVE_QPS[trace], censored, cells)
    return result


# average ratios across traces
def geometric_mean(values):
    """The geometric mean of positive ``values``."""
    return math.exp(statistics.fmean(math.log(v) for v in values))


# normalize bracketed capacities to the matching baseline
def trace_ratios(caps, system, base=BASELINE, traces=TRACES):
    """{trace: capacity of ``system`` over ``base``} where neither side is censored or missing."""
    out = {}
    for trace in traces:
        a, b = caps.get((system, trace)), caps.get((base, trace))
        # require two bracketed crossings so a grid bound never sets the ratio
        if a and b and b[0] > 0 and not a[1] and not b[1]:
            out[trace] = a[0] / b[0]
    return out


# per-trace ratios in trace order, bounds left out
def capacity_ratios(caps, system, base=BASELINE):
    """The ``trace_ratios`` values in trace order; a censored or missing trace is left out,
    so the list's length is the number of traces used.
    """
    return list(trace_ratios(caps, system, base).values())


# one system's gain over the baseline, all traces
def geo_ratio(caps, system, base=BASELINE):
    """Geometric mean over the traces of ``capacity_ratios``; NaN when none is usable."""
    ratios = capacity_ratios(caps, system, base)
    return geometric_mean(ratios) if ratios else math.nan


# write a figure PDF reproducibly
def save(fig, name):
    """Write figure ``name``.pdf without a timestamp."""
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIGS / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None}
    )
    plt.close(fig)


# format one table cell for LaTeX
def tex_cell(cell) -> str:
    """One table cell as LaTeX: sans-serif system names, escaped symbols, a true minus."""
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


# write a table as CSV and LaTeX
def write_table(name, header, rows, header_tex=None):
    """Write ``name``.csv, and ``name``.tex for a table in REPORT_TABLES.

    ``header_tex`` replaces the LaTeX header row (for grouped headers).
    """
    TABLES.mkdir(parents=True, exist_ok=True)
    with (TABLES / f"{name}.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    if name not in REPORT_TABLES:
        (TABLES / f"{name}.tex").unlink(missing_ok=True)
        return
    cols = "l" + "r" * (len(header) - 1)
    head = header_tex or [" & ".join(tex_cell(h) for h in header) + " \\\\"]
    lines = [f"\\begin{{tabular}}{{{cols}}}", "\\toprule", *head, "\\midrule"]
    lines += [" & ".join(tex_cell(c) for c in row) + " \\\\" for row in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")


SAVES = {
    "dropin": "drop-in",
    "async": "asynchronous",
    "selective": "second-hit admission",
    "writeback-reuse": "write-back with reuse",
}
# A censored arm or control turns a ratio into a bound.
ARM_BOUND = {"high": ">", "low": "<"}
CONTROL_BOUND = {"high": "<", "low": ">"}


# one capacity ratio as text and value
def ratio(arm, control):
    """(text, value) of an arm's capacity over its control's; a bound has a NaN value.

    In: two capacity_table entries (capacity, censored, cells) or None.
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


# one table row: per-trace ratios and their mean
def ratio_row(label, arms, arm, controls, control, traces=TRACES):
    """``label``, one ratio per trace and their geometric mean; also the usable values."""
    cells, values = [], []
    for trace in traces:
        text, value = ratio(arms.get((arm, trace)), controls.get((control, trace)))
        cells.append(text)
        if not math.isnan(value):
            values.append(value)
    mean = f"{geometric_mean(values):.3f}" if values else "n/a"
    return [*label, *cells, mean], values


# ratios as a range of percent changes
def percent_range(values) -> str:
    """Changes from ratios to one decimal, as "0.5 to 22.8\\%"; signed when it crosses zero."""
    lo, hi = min(values) - 1, max(values) - 1
    form = "+.1f" if lo < 0 <= hi else ".1f"
    text = lambda v: f"{100 * v:{form}}".replace("-", "$-$")  # noqa: E731
    return f"{text(lo)} to {text(hi)}\\%"


# fraction as a whole LaTeX percentage
def whole_percent(v) -> str:
    """A fraction as a whole LaTeX percentage, "n/a" for NaN.
    A negative value prints as ``$-$n\\%`` like the signed macros, and one that rounds to 0 as ``0\\%``.
    """
    if math.isnan(v):
        return "n/a"
    digits = f"{100 * abs(v):.0f}"
    return f"$-${digits}\\%" if v < 0 and digits != "0" else f"{digits}\\%"
