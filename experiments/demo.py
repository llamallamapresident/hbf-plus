"""A short tour: run the drop-in and background-write comparison live, check it by hand, and rebuild paper numbers.

    python experiments/demo.py               # load 1.5, the load WINDOWS stored (about a minute)
    python experiments/demo.py --load 1.2    # any load the TA picks (about a minute); 1.0 to 1.5 lands between stored rows
    python experiments/demo.py --rows        # only the paper numbers, from the committed summary.csv (seconds)
    python experiments/demo.py --full        # Figure 1's traceA points from 16 full-trace runs (about 20 minutes)

The live part replays traceA's first 20-minute window on five systems and prints, in order:
the mean request latency of each, the write time computed by hand from the model and device numbers next to the
simulator's, and a comparison with the committed summary.csv rows.

--full reruns all of traceA for four systems with each write mode, at the two loads around each system's
committed SLO crossing, and computes their SLO capacity relative to 8H+SSD4 from the new runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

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
from rerun_sample import compare_rows, matrix_cells  # noqa: E402
from run import ROOT, cell_dir, run_cell  # noqa: E402
from summarize import row_for  # noqa: E402
from systems import DEFAULT, GPUS, System  # noqa: E402
from tokensim_hbf.presets import PRESETS  # noqa: E402

OUT = ROOT / "tmp/demo"  # git ignores tmp/
WINDOW = 0
STORED_LOADS = (1.0, 1.5)  # the loads WINDOWS ran on window 0
WRITES = {"dropin": "the next step starts after the KV write finishes", "async": "KV writes run in the background"}


# isolate media and write timing at fixed hbm
def demo_cells(load: float) -> list[dict]:
    """Five cells: 8H+SSD4 and 8H+4F with each write mode, and 8H with no store. Drop-in cells match WINDOWS's."""
    on_window = dict(trace="traceA", window=WINDOW, load=load)
    # use the stored experiment label for matching drop-in runs
    experiment = "WINDOWS" if load in STORED_LOADS else "DEMO"
    no_store = System(name="8H", hbm_stacks=8, tier="none")
    return [
        # hold HBM fixed to compare SSD and HBF at each write timing
        cell(experiment, DEFAULT["8H+SSD4"], **on_window),
        cell(experiment, DEFAULT["8H+4F"], **on_window),
        cell("DEMO", DEFAULT["8H+SSD4"], "async", **on_window),
        cell("DEMO", DEFAULT["8H+4F"], "async", **on_window),
        # use the no-store run to see the cost of external KV traffic
        cell("DEMO", no_store, "off", **on_window),
    ]


# resume simulations and collect paper summary rows
def run_cells(cells: list[dict], workers: int) -> list[dict]:
    """Run the cells into OUT (a finished cell is reused, shown as skip), and return their summary rows."""
    # run unfinished cells in separate simulator processes
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for cell_id, status, wall in pool.map(lambda c: run_cell(c, OUT), cells):
            print(f"  {status:5s} {wall:4.0f} s  {cell_id}", flush=True)
    # use the same row builder as the committed summary
    return [row_for(cell_dir(c, OUT)) for c in cells]


# index window results by system and write policy
def run_live(cells: list[dict]) -> dict:
    """Run the five cells at once, and return their rows by (system, policy)."""
    return {(r["system"], r["policy"]): r for r in run_cells(cells, 5)}


# retrieve the simulator value for the hand check
def simulated_kv_bytes_per_token(load: float) -> int:
    """The KV bytes per token per GPU that the simulator used, from the 8H+SSD4 cell's result.json."""
    result = json.loads((cell_dir(demo_cells(load)[0], OUT) / "result.json").read_text())
    return result["kv_cache_bytes_per_token_per_rank"]


# put request latencies on a shared visual scale
def bar(seconds: float, longest: float, width: int = 40) -> str:
    """A bar whose length is proportional to ``seconds``."""
    return "#" * round(width * seconds / longest)


# compare mean request latency across write modes
def show_latency(rows: dict) -> None:
    """Mean time from arrival to last token, as bars on one scale, grouped by write mode."""
    longest = max(num(r["e2e_mean_s"]) for r in rows.values())
    for policy, label in (("dropin", WRITES["dropin"]), ("async", WRITES["async"]), ("off", "no store at all")):
        print(f"\n  {label}:")
        for (system, p), r in rows.items():
            if p == policy:
                e2e = num(r["e2e_mean_s"])
                print(f"    {system:8s} {e2e:5.2f} s  {bar(e2e, longest)}")
    worst = min(num(r["slo_pct"]) for r in rows.values())
    print(f"\n  In every run at least {worst:.2f}% of requests met the SLO (first token within 2 s, at most 0.2 s between tokens).")


# derive cache size from model dimensions and sharding
def kv_bytes_per_token_per_gpu() -> int:
    """K and V for every layer and KV head, from the model file, split over the GPUs."""
    model = yaml.safe_load((ROOT / "data/models/qwen3-32b.yaml").read_text())
    assert model["kv_cache_dtype"] == "bf16"
    return 2 * model["num_layers"] * model["num_key_value_heads"] * model["head_dim"] * 2 // GPUS


# account for shared drives and per-gpu stacks
def write_rate_per_gpu(name: str) -> tuple[float, str]:
    """Bytes per second one GPU can write to the system's store, from the device preset and the device count."""
    system = DEFAULT[name]
    per_device = PRESETS[system.preset]["seq_write_bandwidth_bytes_per_s"]
    rate = per_device * system.rank_devices
    if system.tier == "ssd":
        how = f"{system.devices:g} drives x {per_device / 1e9:g} GB/s shared by {GPUS} GPUs"
    else:
        how = f"{system.devices:g} stacks x {per_device / 1e9:g} GB/s on each GPU"
    return rate, f"{how} = {rate / 1e9:.2f} GB/s"


# compare bandwidth lower bounds with step stalls
def show_write_check(rows: dict, load: float) -> None:
    """The write time by hand (bytes written / write rate) next to the time the simulator held steps back for writes."""
    # derive the rank's KV size from model dimensions to check the simulator
    by_hand = kv_bytes_per_token_per_gpu()
    print("\n  KV stored per token on one GPU, by hand:")
    print(f"    2 (K and V) x 64 layers x 8 KV heads x 128 values x 2 bytes / {GPUS} GPUs = {by_hand:,} bytes")
    print(f"    simulator: {simulated_kv_bytes_per_token(load):,} bytes")
    # compare the bandwidth-only lower bound with the drop-in step wait
    for name in ("8H+SSD4", "8H+4F"):
        r = rows[(name, "dropin")]
        written = num(r["flash_write_bytes"]) / GPUS  # node bytes to rank bytes
        rate, how = write_rate_per_gpu(name)
        print(f"\n  {name}: one GPU wrote {written / 1e9:.1f} GB of KV to the store during the run (simulator count)")
        print(f"    write rate, by hand: {how}")
        print(f"    so the writes need at least {written / 1e9:.1f} GB / {rate / 1e9:.2f} GB/s = {written / rate:.1f} s")
        print(f"    simulator: steps held back {num(r['save_wait_s']):.1f} s in total waiting for writes")
    # report the larger background-write stall across the two systems
    held = max(num(rows[(n, "async")]["save_wait_s"]) for n in ("8H+SSD4", "8H+4F"))
    print(f"\n  With background writes, steps are held back {held:.1f} s, so both systems match the server with no store.")


# check exact reruns or bracket new latencies
def show_against_stored(rows: dict, load: float) -> None:
    """At a stored load: column-by-column equality with summary.csv. Elsewhere: the result between the stored loads."""
    committed = load_rows()
    for name in ("8H+SSD4", "8H+4F"):
        live = rows[(name, "dropin")]
        # at the same load, compare outputs and skip run metadata
        if load in STORED_LOADS:
            reference = select(committed, experiment="WINDOWS", cell=live["cell"])[0]
            diffs = compare_rows(reference, live)
            verdict = "every column equal" if not diffs else f"{len(diffs)} columns differ: {sorted(diffs)}"
            print(f"  {name}: {verdict} ({len(reference)} columns; wall time and code version left out)")
            continue
        # at a new load, use the two stored window runs as reference points
        stored = {
            l: num(select(committed, experiment="WINDOWS", trace="traceA", window=str(WINDOW), load=str(l),
                          system=name, policy="dropin")[0]["e2e_mean_s"])
            for l in STORED_LOADS
        }
        e2e = num(live["e2e_mean_s"])
        lo, hi = STORED_LOADS
        # only expect latency to fall between the references inside their load range
        between = stored[lo] <= e2e <= stored[hi] if lo <= load <= hi else None
        verdict = {True: "between them, as expected", False: "NOT between them", None: "outside the stored range"}[between]
        print(f"  {name}: {e2e:.2f} s at load {load:g}; stored {stored[lo]:.2f} s at {lo:g} and {stored[hi]:.2f} s at {hi:g}: {verdict}")


# fetch the published macro for comparison
def numbers_tex(name: str) -> str:
    """The numbers.tex line that defines ``name``."""
    for line in (TABLES / "numbers.tex").read_text().splitlines():
        if line.startswith(f"\\newcommand{{\\{name}}}"):
            return line
    return f"(no {name} in numbers.tex)"


# derive the latency ratio and capacity claims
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


FULL_SYSTEMS = ("8H+SSD4", "4H+SSD4", "4H+4F", "8H+4F")  # Figure 1's base, half HBM, half HBM + HBF, HBF beside full HBM
FULL_SETS = {"dropin": "E2", "async": "E3C"}  # the experiment holding each write mode's traceA cells


# select loads bracketing crossings for the capacity figure
def full_cells() -> list[dict]:
    """traceA's cells at the two committed loads around each system's first SLO crossing, per write mode.
    Every lower load keeps at least 95% in the SLO, so these two loads alone give the same interpolated capacity.
    """
    committed, cells = load_rows(), matrix_cells()
    picked = []
    for policy, experiment in FULL_SETS.items():
        for system in FULL_SYSTEMS:
            # find the SLO bracket separately for each system and write timing
            pts = sorted(select(committed, experiment=experiment, trace="traceA", system=system, policy=policy),
                         key=lambda r: num(r["load"]))
            i = next(i for i, (a, b) in enumerate(zip(pts, pts[1:]))
                     if num(a["slo_pct"]) >= SLO_PERCENT > num(b["slo_pct"]))
            # recover the original configs for the loads on either side
            picked += [cells[(experiment, r["cell"])] for r in pts[i:i + 2]]
    return picked


# verify reruns and reconstruct normalized figure capacities
def show_full(live: list[dict]) -> None:
    """Each new run against its committed row, then SLO capacity relative to 8H+SSD4 from the new runs and the committed ones."""
    committed = load_rows()
    print("\n1) Each new run against its committed summary.csv row")
    # check each rerun's summary against the committed row
    for r in live:
        reference = select(committed, experiment=r["experiment"], cell=r["cell"])[0]
        diffs = compare_rows(reference, r)
        verdict = "every column equal" if not diffs else f"{len(diffs)} columns differ: {sorted(diffs)}"
        print(f"  {r['system']:8s} {r['policy']:6s} load {num(r['load']):4g}  {num(r['slo_pct']):6.2f}% in SLO  {verdict}")
    print("\n2) traceA's SLO capacity (requests/s at 95% in SLO) relative to 8H+SSD4 with the same write timing")
    print("   Figure 1 plots this ratio for each trace; its dots are the geometric mean over four traces.")
    for policy, experiment in FULL_SETS.items():
        # interpolate from the rerun bracket and from the stored load grid
        new = capacity_table(live, experiment, FULL_SYSTEMS, policy=policy, traces=("traceA",))
        old = capacity_table(committed, experiment, FULL_SYSTEMS, policy=policy, traces=("traceA",))
        print(f"\n  {WRITES[policy]}:")
        for system in FULL_SYSTEMS:
            # normalize to the SSD baseline with the same write timing
            new_ratio = trace_ratios(new, system, traces=("traceA",))["traceA"]
            old_ratio = trace_ratios(old, system, traces=("traceA",))["traceA"]
            print(f"    {system:8s} {new[(system, 'traceA')][0]:6.2f} requests/s  ratio {new_ratio:.3f}"
                  f"  (committed rows: {old_ratio:.3f})")


# dispatch the walkthrough selected on the command line
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--load", type=float, default=1.5, help="arrival rate as a multiple of the trace's (default 1.5)")
    parser.add_argument("--rows", action="store_true", help="only the paper numbers, from the committed rows")
    parser.add_argument("--full", action="store_true", help="Figure 1's traceA points from full-trace runs")
    parser.add_argument("--workers", type=int, default=8, help="simulations at once for --full (default 8)")
    args = parser.parse_args()
    if args.full:
        cells = full_cells()
        print(f"Qwen3-32B on 8 B200 GPUs. All of traceA, {len(cells)} simulations, {args.workers} at once, into {OUT}:")
        show_full(run_cells(cells, args.workers))
        return
    if not args.rows:
        print(f"Qwen3-32B on 8 B200 GPUs. traceA's first 20 minutes, replayed at {args.load:g} times its arrival rate.")
        print(f"Five simulations at once, into {OUT}:")
        rows = run_live(demo_cells(args.load))
        print("\n1) Mean time from a request's arrival to its last token")
        show_latency(rows)
        print("\n2) Why the systems differ only when writes hold the next step: write time by hand and in the simulator")
        show_write_check(rows, args.load)
        print("\n3) The drop-in runs against the committed summary.csv")
        show_against_stored(rows, args.load)
    print("\n4) Paper numbers rebuilt from the committed summary.csv")
    part_paper_numbers()


if __name__ == "__main__":
    main()
