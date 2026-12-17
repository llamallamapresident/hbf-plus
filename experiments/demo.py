"""A short tour of the pipeline: run a few cells live, check them against the committed rows, rebuild paper numbers.

    python experiments/demo.py            # about 2 minutes on a laptop (6 cells, 3 at a time)
    python experiments/demo.py --rows     # only part 3, from the committed summary.csv (seconds)

Part 1 runs six cells on traceA's first 20-minute window at 1.5 times its arrival rate.
Part 2 compares the three cells that WINDOWS also ran with their committed summary.csv rows.
Part 3 recomputes three paper numbers from the committed rows and prints the numbers.tex line next to each.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analysis.common import (  # noqa: E402
    NATIVE_QPS,
    SLO_PERCENT,
    TABLES,
    TRACES,
    capacity_table,
    load_rows,
    select,
    slo_capacity,
    num,
    trace_ratios,
    geometric_mean,
)
from analysis.package import SYSTEMS  # noqa: E402
from analysis.reproduction import in_slo_e2e_ratios  # noqa: E402
from cells import cell  # noqa: E402
from rerun_sample import compare_rows  # noqa: E402
from run import cell_dir, run_cell  # noqa: E402
from summarize import row_for  # noqa: E402
from systems import DEFAULT, System  # noqa: E402

OUT = Path("/tmp/hbfplus-demo")
WINDOW, LOAD = 0, 1.5


def demo_cells() -> list[dict]:
    """Six cells on one window and load: three as WINDOWS ran them, two with background writes, one with no tier."""
    on_window = dict(trace="traceA", window=WINDOW, load=LOAD)
    no_tier = System(name="8H", hbm_stacks=8, tier="none")
    return [
        cell("WINDOWS", DEFAULT["8H+SSD4"], **on_window),
        cell("WINDOWS", DEFAULT["8H+4F"], **on_window),
        cell("WINDOWS", DEFAULT["4H+SSD4"], **on_window),
        cell("DEMO", DEFAULT["8H+SSD4"], "async", **on_window),
        cell("DEMO", DEFAULT["8H+4F"], "async", **on_window),
        cell("DEMO", no_tier, "off", **on_window),
    ]


def run_live(cells: list[dict]) -> list[dict]:
    """Run the cells into OUT (a finished cell is reused) and return their summary rows."""
    with ThreadPoolExecutor(max_workers=3) as pool:
        for cell_id, status, wall in pool.map(lambda c: run_cell(c, OUT), cells):
            print(f"  {status:5s} {wall:5.0f} s  {cell_id}")
    return [row_for(cell_dir(c, OUT)) for c in cells]


def print_live_table(rows: list[dict]) -> None:
    """One line per cell: latency, share in SLO and the step time spent waiting on the tier."""
    print(f"\n  {'system':9s} {'writes':7s} {'mean E2E':>9s} {'in SLO':>8s} {'write wait':>11s} {'read wait':>10s} {'tokens read back':>17s}")
    for r in rows:
        print(
            f"  {r['system']:9s} {r['policy']:7s} {num(r['e2e_mean_s']):8.2f}s {num(r['slo_pct']):7.2f}% "
            f"{num(r['save_wait_s']):10.1f}s {num(r['load_wait_s']):9.1f}s {num(r.get('flash_hit_tokens')) or 0:17,.0f}"
        )
    by = {(r["system"], r["policy"]): r for r in rows}
    wait = lambda s, p: num(by[(s, p)]["save_wait_s"])  # noqa: E731
    e2e = lambda s, p: num(by[(s, p)]["e2e_mean_s"])  # noqa: E731
    print(
        f"\n  Drop-in: steps wait {wait('8H+SSD4', 'dropin'):.1f} s in total on SSD writes and"
        f" {wait('8H+4F', 'dropin'):.1f} s on HBF writes; mean E2E {e2e('8H+SSD4', 'dropin'):.2f} s against"
        f" {e2e('8H+4F', 'dropin'):.2f} s."
    )
    print(
        f"  Async: the write waits are {wait('8H+SSD4', 'async'):.1f} s and {wait('8H+4F', 'async'):.1f} s, and mean E2E is"
        f" {e2e('8H+SSD4', 'async'):.2f} s and {e2e('8H+4F', 'async'):.2f} s; with no tier at all it is {e2e('8H', 'off'):.2f} s."
    )
    print(
        f"  Half the HBM (4H+SSD4): mean E2E {e2e('4H+SSD4', 'dropin'):.2f} s, and"
        f" {num(by[('4H+SSD4', 'dropin')]['flash_hit_tokens']):,.0f} prompt tokens come back from the SSDs"
        f" because less KV fits in HBM."
    )


def part_reproduce(rows: list[dict]) -> None:
    """Compare the live WINDOWS cells with their committed summary.csv rows, column by column."""
    committed = {(r["experiment"], r["cell"]): r for r in load_rows()}
    for r in rows:
        if r["experiment"] != "WINDOWS":
            continue
        reference = committed[("WINDOWS", r["cell"])]
        diffs = compare_rows(reference, r)
        verdict = "equal" if not diffs else f"{len(diffs)} columns differ: {sorted(diffs)}"
        print(f"  {r['cell']}: {verdict} ({len(reference)} columns, wall time and code version left out)")


def numbers_tex(name: str) -> str:
    """The numbers.tex line that defines ``name``."""
    for line in (TABLES / "numbers.tex").read_text().splitlines():
        if line.startswith(f"\\newcommand{{\\{name}}}"):
            return line
    return f"(no {name} in numbers.tex)"


def part_paper_numbers() -> None:
    """Rebuild 1.22, traceA's 8H+SSD4 capacity and the 13% from the committed rows."""
    rows = load_rows()

    print("\n  a) HBF Sucks?'s HBF-2 over SSD12, mean latency on traceA (E1), at loads where both meet the SLO")
    for load in ("0.5", "1.0", "1.25", "1.5"):
        h = select(rows, experiment="E1", system="paper-HBF2", trace="traceA", load=load)[0]
        s = select(rows, experiment="E1", system="paper-SSD12", trace="traceA", load=load)[0]
        both = min(num(h["slo_pct"]), num(s["slo_pct"])) >= SLO_PERCENT
        print(
            f"     load {load:4s}  HBF-2 {num(h['e2e_mean_s']):6.3f} s ({num(h['slo_pct']):6.2f}% in SLO)"
            f"  SSD12 {num(s['e2e_mean_s']):6.3f} s  ratio {num(h['e2e_mean_s']) / num(s['e2e_mean_s']):.4f}"
            f"  {'kept' if both else 'dropped: below 95% in SLO'}"
        )
    ratios = in_slo_e2e_ratios(rows, "E1", "paper-SSD12", "paper-HBF2", "traceA")
    print(f"     mean of the kept ratios = {sum(ratios) / len(ratios):.4f}    {numbers_tex('PAPERTRACEA')}")

    print("\n  b) SLO capacity: the largest load with 95% of requests in SLO, 8H+SSD4 drop-in on traceA (E2)")
    pts = sorted((num(r["load"]), num(r["slo_pct"])) for r in select(
        rows, experiment="E2", system="8H+SSD4", trace="traceA", policy="dropin"))
    print("     " + "  ".join(f"{l:g}x: {s:.2f}%" for l, s in pts))
    (l0, s0), (l1, s1) = next((a, b) for a, b in zip(pts, pts[1:]) if a[1] >= SLO_PERCENT > b[1])
    load, _ = slo_capacity(pts)
    print(f"     {l0:g} + ({l1:g} - {l0:g}) x ({s0:.3f} - 95) / ({s0:.3f} - {s1:.3f}) = {load:.4f} times traceA's rate")
    print(f"     x {NATIVE_QPS['traceA']:.3f} requests/s = {load * NATIVE_QPS['traceA']:.2f} requests/s    {numbers_tex('BASECAPS')}")

    print("\n  c) 8H+4F over 8H+SSD4 in SLO capacity with drop-in writes, geometric mean over the four traces (E2, E2B)")
    caps = capacity_table(rows, ("E2", "E2B"), SYSTEMS)
    per_trace = trace_ratios(caps, "8H+4F")
    for trace in TRACES:
        print(f"     {trace:8s} {caps[('8H+4F', trace)][0]:7.3f} / {caps[('8H+SSD4', trace)][0]:7.3f} requests/s = {per_trace[trace]:.4f}")
    gain = geometric_mean(list(per_trace.values()))
    print(f"     geometric mean {gain:.4f}, a gain of {100 * (gain - 1):.1f}%    {numbers_tex('MEDIAGAIN')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", action="store_true", help="only part 3, from the committed rows")
    args = parser.parse_args()
    if not args.rows:
        print(f"1) Six cells on traceA window {WINDOW} at {LOAD}x its arrival rate, run now into {OUT}")
        rows = run_live(demo_cells())
        print_live_table(rows)
        print("\n2) The three cells WINDOWS also ran, against their committed summary.csv rows")
        part_reproduce(rows)
    print("\n3) Paper numbers rebuilt from the committed summary.csv")
    part_paper_numbers()


if __name__ == "__main__":
    main()
