"""The paper's HBF-2 and SSD12 in our fork on the snapshot's input, with and without the fixed per-step cost.

    python experiments/snapshot/fork.py

Runs paper-HBF2 and paper-SSD12 (experiments/systems.py) on the first 1,200 traceA requests at 1 request a second,
the input of experiments/snapshot/run.py, once with the default latency model and once with the `nofixed` step-cost
profile (no launch time, no exposed all-reduce). Prints each cell's mean latency and HBF-2 over SSD12.
"""

import json
import statistics
import subprocess
import sys
from pathlib import Path

S = Path(__file__).resolve().parent
ROOT = S.parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import run  # noqa: E402
from cells import cell  # noqa: E402
from systems import PAPER  # noqa: E402

WINDOW = sys.argv[1] if len(sys.argv) > 1 else None  # optional: replay dataset/windows/traceA_w<N>.jsonl
TRACE = ROOT / ("dataset/bailian/qwen_traceA_blksz_16.jsonl" if WINDOW is None else f"dataset/windows/traceA_w{WINDOW}.jsonl")
OUT = S / ("runs_fork" if WINDOW is None else f"runs_fork_w{WINDOW}")


def args_for(c, profile):
    args = run.prepare(c, OUT)
    i = args.index("--dataset_path")
    args[i + 1] = str(TRACE)
    args[args.index("--request_count") + 1] = "1200"
    j = args.index("--trace_timestamp_scale")
    del args[j : j + 2]
    args += ["--trace_target_qps", "1"]
    if profile:
        args += ["--step_cost_profile", profile]
    return args


procs = {}
for profile in (None, "nofixed"):
    for name in ("paper-HBF2", "paper-SSD12"):
        c = cell("SNAPFORK", PAPER[name], label=profile or "default")
        out = run.cell_dir(c, OUT)
        if not (out / "res").exists():
            args = args_for(c, profile)
            procs[c["id"]] = subprocess.Popen(args, stdout=open(out / "log.txt", "w"), stderr=subprocess.STDOUT)
        procs.setdefault(c["id"], None)
for cid, p in procs.items():
    if p is not None and p.wait() != 0:
        sys.exit(f"{cid} failed: see {OUT}/SNAPFORK/{cid}/log.txt")


def mean_e2e(cid):
    result = next((OUT / "SNAPFORK" / cid / "res").rglob("*.json"))
    return statistics.fmean(json.loads(result.read_text())["hbfplus_request_latencies"]["e2e_s"])


for label in ("default", "nofixed"):
    ids = {n: f"qwen3-32b_traceA_wfull_x1_{n}_dropin_{label}" for n in ("paper-HBF2", "paper-SSD12")}
    hbf, ssd = mean_e2e(ids["paper-HBF2"]), mean_e2e(ids["paper-SSD12"])
    print(f"fork {label}: HBF-2 {hbf:.4f} s, SSD12 {ssd:.4f} s, ratio {hbf / ssd:.4f}")
