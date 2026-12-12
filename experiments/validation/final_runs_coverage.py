"""Measured results of the coverage experiments without a prediction (E4D, E6Z, E6R, E6P, AGXW, BUDGET SSD/TLC).

Run from the repository root after summarize.py:

    PYTHONPATH=$PWD/examples/storage/hbf python experiments/validation/final_runs_coverage.py
"""

import csv
import math
import sys
from collections import defaultdict

sys.path.insert(0, "experiments")
from analysis.common import slo_capacity  # noqa: E402
from analysis.traces import TRACE_SHARE  # noqa: E402

import run  # noqa: E402

rows = list(csv.DictReader(open(run.RESULTS / "summary.csv")))
f = lambda r, c: float(r[c]) if r.get(c) not in ("", None) else math.nan  # noqa: E731


def pick(**kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def cap(cells, slo="slo_pct", share=95.0, x=lambda r: float(r["load"])):
    pts = [(x(r), f(r, slo)) for r in cells]
    return slo_capacity(pts, share) if len(pts) >= 2 else (math.nan, "none")


def fmt(c):
    return f"{c[0]:.3f}{'(' + c[1] + ')' if c[1] else ''}"


# E4D against E4: the best rule per (system, trace, load)
print("E4D vs E4: best rule (most requests in SLO, then lowest mean latency)")
same = total = 0
keys = sorted({(r["system"], r["trace"], r["load"]) for r in pick(experiment="E4")})
for system, trace, load in keys:
    best = {}
    for exp in ("E4", "E4D"):
        cells = pick(experiment=exp, system=system, trace=trace, load=load)
        cells.sort(key=lambda r: (-f(r, "slo_pct"), f(r, "e2e_mean_s")))
        best[exp] = cells[0]
    total += 1
    same += best["E4"]["policy"] == best["E4D"]["policy"]
    print(
        f"  {system:22s} {trace:8s} {load:4s} E4 {best['E4']['policy']:18s} ({f(best['E4'], 'e2e_mean_s'):.2f}s) E4D {best['E4D']['policy']:18s} ({f(best['E4D'], 'e2e_mean_s'):.2f}s, slo {f(best['E4D'], 'slo_pct'):.1f})"
    )
print(f"  same best rule in {same} of {total}")

# E6Z and E6R: expert placement under heavier skew and more copies
imb = "moe_rank_imbalance" if "moe_rank_imbalance" in rows[0] else "moe_imbalance"
print(f"\nE6Z placement (8H+SSD4): {imb}, mean time between tokens at load 0.5 / 0.875")
for r in sorted(
    pick(experiment="E6Z", system="8H+SSD4"),
    key=lambda r: (r["label"], float(r["load"])),
):
    print(
        f"  {r['label']:24s} {r['load']:5s} {imb} {f(r, imb):.3f} tbt {1000 * f(r, 'tbt_mean_s'):.1f} ms e2e {f(r, 'e2e_mean_s'):.2f}s slo {f(r, 'slo_pct'):.1f}"
    )
print("\nE6Z experts in HBF (4H+4F, write-back with reuse)")
for r in sorted(
    pick(experiment="E6Z", system="4H+4F"),
    key=lambda r: (r["label"].split("-")[1], r["label"], float(r["load"])),
):
    print(
        f"  {r['label']:16s} {r['load']:5s} tbt {1000 * f(r, 'tbt_mean_s'):.1f} ms e2e {f(r, 'e2e_mean_s'):.2f}s slo {f(r, 'slo_pct'):.1f} hbf_weight_added_s {f(r, 'hbf_weight_added_s'):.1f}"
    )
print(f"\nE6R EPLB copies (8H+SSD4), with E6's EPLB arm: {imb}, tbt")
for r in sorted(
    pick(experiment="E6R")
    + [r for r in pick(experiment="E6") if r["label"].startswith("place-eplb")],
    key=lambda r: (r["label"].endswith("zipf1"), r["label"], float(r["load"])),
):
    print(
        f"  {r['experiment']:4s} {r['label']:18s} {r['load']:5s} {imb} {f(r, imb):.3f} tbt {1000 * f(r, 'tbt_mean_s'):.1f} ms"
    )

# E6P: prefetch off
print("\nE6P dense arms: SLO capacity with prefetch off over E6D w100 (prefetch on)")
for system in ("4H+4F", "2H+6F", "8H+4F"):
    for trace in ("traceA", "traceB", "coder", "thinking"):
        off = cap(pick(experiment="E6P", model="qwen3-32b", system=system, trace=trace))
        on = cap(pick(experiment="E6D", system=system, trace=trace, label="w100"))
        print(
            f"  {system} {trace:8s} off {fmt(off)} on {fmt(on)} ratio {off[0] / on[0]:.3f}"
        )
print(
    "\nE6P MoE arms (Qwen3-235B, traceA): mean time between tokens, prefetch off over on (E6)"
)
for r in sorted(
    pick(experiment="E6P", model="qwen3-235b"),
    key=lambda r: (r["system"], r["label"], float(r["load"])),
):
    on = pick(
        experiment="E6",
        system=r["system"],
        label=r["label"].replace("-noprefetch", ""),
        load=r["load"],
    )
    if on:
        print(
            f"  {r['system']} {r['label']:16s} {r['load']:5s} tbt {1000 * f(r, 'tbt_mean_s'):.1f} / {1000 * f(on[0], 'tbt_mean_s'):.1f} ms = {f(r, 'tbt_mean_s') / f(on[0], 'tbt_mean_s'):.2f}; slo {f(r, 'slo_pct'):.1f} / {f(on[0], 'slo_pct'):.1f}"
        )

# AGXW against AGX
conc = lambda r: int(r["label"].lstrip("c"))  # noqa: E731
print(
    f"\nAGXW: closed-loop capacity in concurrent trees ({TRACE_SHARE}% within the long-context SLO), flash writes at c32 over drop-in"
)
for system in ("8H+SSD4", "8H+4F", "8H+SSD16", "4H+SSD4", "4H+4F"):
    base = {
        conc(r): f(r, "flash_write_bytes")
        for r in pick(experiment="AGX", system=system, policy="dropin")
    }
    line = []
    for exp, policy in (
        ("AGX", "dropin"),
        ("AGX", "async"),
        ("AGXW", "selective"),
        ("AGXW", "writeback-reuse"),
    ):
        cells = pick(experiment=exp, system=system, policy=policy)
        c = cap(cells, "slo_long_pct", TRACE_SHARE, conc)
        w = {conc(r): f(r, "flash_write_bytes") for r in cells}
        missing = sorted(
            {16, 24, 32, 40, 48, 56, 64, 80, 96} - {conc(r) for r in cells}
        )
        wr = w.get(32, math.nan) / base.get(32, math.nan) if base.get(32) else math.nan
        line.append(
            f"{policy} {fmt(c)} writes {wr:.2f}"
            + (f" missing c{missing}" if missing else "")
        )
    print(f"  {system:9s} " + " | ".join(line))

# BUDGET SSD and TLC arms against the unbudgeted cells
print(
    "\nBUDGET: SLO capacity under the 5-year write budget over the unbudgeted control"
)
controls = {
    "dropin": lambda s, t: pick(experiment="E2", system=s, trace=t, policy="dropin"),
    "writeback-reuse": lambda s, t: pick(
        experiment="SCEN",
        system=(s if s == "8H+SSD4" else s + "-base"),
        trace=t,
        policy="writeback-reuse",
    ),
}
for system in ("8H+SSD4", "4H+4F-tlc", "8H+4F-tlc", "4H+4F", "8H+4F"):
    for policy in ("dropin", "writeback-reuse"):
        for trace in ("traceA", "traceB", "coder", "thinking"):
            cells = pick(
                experiment="BUDGET",
                system=system,
                trace=trace,
                policy=f"{policy}-life5y",
            )
            b = cap(cells)
            ctl = controls[policy](system.removesuffix("-tlc"), trace)
            u = cap(ctl) if ctl else (math.nan, "none")
            denied = sum(f(r, "budget_denied_blocks") for r in cells)
            print(
                f"  {system:10s} {policy:15s} {trace:8s} budget {fmt(b)} unbudgeted {fmt(u)} ratio {b[0] / u[0]:.3f} denied blocks {denied:.0f}"
            )
