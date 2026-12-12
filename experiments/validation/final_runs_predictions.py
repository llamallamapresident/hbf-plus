"""SLO capacities behind predictions P1 and P6 to P10 of experiments/final-runs-2026-12-11.md.

Run from the repository root after summarize.py:

    PYTHONPATH=$PWD/examples/storage/hbf python experiments/validation/final_runs_predictions.py

P2 to P5 are macros in tables/numbers.tex, read from its diff after analyze.py.
"""

import csv
import io
import math
import subprocess
import sys
from collections import defaultdict
from statistics import geometric_mean

sys.path.insert(0, "experiments")
import run  # noqa: E402
from analysis.common import slo_capacity  # noqa: E402

PLAN_COMMIT = "9dc8ae5"

BATCH23 = {
    "DRAM",
    "E6D",
    "SCEN",
    "TORNADO",
    "BUDGET",
    "E4D",
    "E6Z",
    "E6R",
    "E6P",
    "AGXW",
}
new = list(csv.DictReader(open(run.RESULTS / "summary.csv")))


def reference_rows():
    """The committed summary.csv the runs replace, read from git at the plan's commit."""
    text = subprocess.run(
        ["git", "show", f"{PLAN_COMMIT}:experiments/results/summary.csv"],
        capture_output=True,
        text=True,
        check=True,
        cwd=run.ROOT,
    ).stdout
    return list(csv.DictReader(io.StringIO(text)))


old = reference_rows()


def caps(rows, experiments=None):
    """SLO capacity in load units per (experiment, system, policy, label, trace)."""
    points = defaultdict(list)
    for r in rows:
        if experiments and r["experiment"] not in experiments:
            continue
        if r["slo_pct"] in ("", None):
            continue
        key = (r["experiment"], r["system"], r["policy"], r["label"], r["trace"])
        points[key].append((float(r["load"]), float(r["slo_pct"])))
    return {k: slo_capacity(p) for k, p in points.items() if len(p) >= 2}


def show(title, items):
    print(f"\n{title}")
    for line in items:
        print("  " + line)


# P1: every analytical batch 1 group with an interior capacity in both runs
analytical = lambda rows: [
    r for r in rows if r["experiment"] not in BATCH23 and "_vllm" not in r["cell"]
]  # noqa: E731
c_old, c_new = caps(analytical(old)), caps(analytical(new))
ratios = {
    k: c_new[k][0] / c_old[k][0]
    for k in c_old
    if k in c_new and not c_old[k][1] and not c_new[k][1]
}
censored = sum(1 for k in c_old if k in c_new and (c_old[k][1] or c_new[k][1]))
vals = sorted(ratios.values())
q = lambda p: vals[min(len(vals) - 1, int(p * len(vals)))]  # noqa: E731
show(
    "P1 SLO capacity, new / committed, analytical batch 1 groups",
    [
        f"{len(vals)} groups with interior capacities ({censored} censored in either run skipped)",
        f"geometric mean {geometric_mean(vals):.3f}; min {vals[0]:.3f}; 10th {q(0.1):.3f}; median {q(0.5):.3f}; 90th {q(0.9):.3f}; max {vals[-1]:.3f}",
        f"groups falling by more than 0.08: {sum(v < 0.92 for v in vals)}",
        f"groups in 1.04 to 1.10: {sum(1.04 <= v <= 1.10 for v in vals)}",
    ]
    + [
        f"FALL {k} {ratios[k]:.3f} ({c_old[k][0]:.3f} -> {c_new[k][0]:.3f})"
        for k in sorted(ratios, key=ratios.get)
        if ratios[k] < 0.92
    ],
)
by_system = defaultdict(list)
for k, v in ratios.items():
    by_system[k[1]].append(v)
show(
    "P1 by system (geometric mean, n)",
    [f"{s}: {geometric_mean(v):.3f} ({len(v)})" for s, v in sorted(by_system.items())],
)


# P6: life in the MID cells of E3
def life(rows):
    return {
        (r["system"], r["policy"], r["trace"], r["label"]): float(r["life_years"])
        for r in rows
        if r["experiment"] == "E3" and r["life_years"] not in ("", "inf", None)
    }


l_old, l_new = life(old), life(new)
lr = {
    k: l_new[k] / l_old[k]
    for k in l_old
    if k in l_new
    and l_old[k] > 0
    and math.isfinite(l_old[k])
    and math.isfinite(l_new[k])
}
show(
    "P6 E3 life_years, new / committed",
    [
        f"{len(lr)} cells; min {min(lr.values()):.3f}; max {max(lr.values()):.3f}; within +-15%: {sum(0.85 <= v <= 1.15 for v in lr.values())}; beyond +-30%: {sum(not 0.7 <= v <= 1.3 for v in lr.values())}"
    ]
    + [
        f"{k} {v:.3f}"
        for k, v in sorted(lr.items(), key=lambda kv: kv[1])
        if not 0.85 <= v <= 1.15
    ],
)

c = caps(new)


def cap(experiment, system, policy, trace, label=""):
    v = c.get((experiment, system, policy, label, trace))
    return v if v else (math.nan, "none")


def fmt(v):
    return f"{v[0]:.3f}{'(' + v[1] + ')' if v[1] else ''}"


TR = ("traceA", "traceB", "coder", "thinking")
# P7: DRAM1T in front of SSD4, against SSD4 (E2 drop-in, E3C async)
lines = []
for h in (8, 4):
    for policy, control in (("dropin", ("E2", "EXTRA")), ("async", ("E3C",))):
        for t in TR:
            d = cap("DRAM", f"{h}H+DRAM1T+SSD4", policy, t)
            s = next(
                (
                    cap(e, f"{h}H+SSD4", policy, t)
                    for e in control
                    if not math.isnan(cap(e, f"{h}H+SSD4", policy, t)[0])
                ),
                (math.nan, "none"),
            )
            lines.append(
                f"{h}H {policy:7s} {t:9s} DRAM1T+SSD4 {fmt(d)} / SSD4 {fmt(s)} = {d[0] / s[0]:.3f}"
            )
show("P7 DRAM1T+SSD4 / SSD4 SLO capacity", lines)

# P8: E6D dense weights in HBF against E2
lines = []
for system in ("4H+4F", "2H+6F", "8H+4F"):
    for label in ("w50", "w100"):
        for t in TR:
            w = cap("E6D", system, "dropin", t, label)
            e = cap("E2", system, "dropin", t)
            lines.append(
                f"{system} {label:4s} {t:9s} {fmt(w)} / E2 {fmt(e)} = {w[0] / e[0]:.3f}"
            )
show("P8 E6D / E2 SLO capacity", lines)

# P9: SCEN 8H+4F (and 4H+4F) across the sets, relative to 8H+SSD4
lines = []
for h in (8, 4):
    for policy in ("dropin", "writeback-reuse"):
        for t in ("traceA", "coder"):
            base = cap("SCEN", "8H+SSD4", policy, t)
            row = {
                s: cap("SCEN", f"{h}H+4F-{s}", policy, t)
                for s in ("base", "min", "max", "optimistic", "pessimistic")
            }
            v = [x[0] for x in row.values()]
            spread = (max(v) - min(v)) / row["base"][0]
            lines.append(
                f"{h}H+4F {policy:15s} {t:6s} 8H+SSD4 {fmt(base)} | "
                + " ".join(f"{s} {fmt(x)}" for s, x in row.items())
                + f" | spread/base {spread:.3f}; pess-base {(row['pessimistic'][0] - row['base'][0]) / base[0]:+.3f} of 8H+SSD4"
            )
show("P9 SCEN SLO capacity (load units)", lines)

# P10: TORNADO swing per parameter: capacity at max end minus min end, over 8H+SSD4
lines = []
for h in (8, 4):
    for policy in ("dropin", "writeback-reuse"):
        for t in ("traceA", "coder"):
            base = cap("SCEN", "8H+SSD4", policy, t)[0]
            center = cap("SCEN", f"{h}H+4F-base", policy, t)[0]
            swings = {}
            for k, v in c.items():
                if (
                    k[0] == "TORNADO"
                    and k[2] == policy
                    and k[4] == t
                    and k[1].startswith(f"{h}H+4F-")
                ):
                    swings.setdefault(k[1].split("-", 1)[1].rsplit("-", 1)[0], {})[
                        k[1].rsplit("-", 1)[1]
                    ] = v[0]
            ranked = sorted(
                (
                    (
                        max(list(e.values()) + [center])
                        - min(list(e.values()) + [center])
                    )
                    / base,
                    p,
                    e,
                )
                for p, e in swings.items()
            )[::-1]
            lines.append(
                f"{h}H+4F {policy:15s} {t:6s} center {center:.3f}: "
                + "; ".join(
                    f"{p} {s:.3f} ({', '.join(f'{k} {x:.3f}' for k, x in sorted(e.items()))})"
                    for s, p, e in ranked[:4]
                )
            )
show("P10 TORNADO swing over 8H+SSD4 capacity, largest four", lines)
