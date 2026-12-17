"""HBF-2 over SSD12 in the snapshot, per traceA window, without and with the fixed 7.8 ms, from runs/*_w<N>/."""

import json
import statistics
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"


def mean(name):
    """The mean request latency of one snapshot run."""
    return json.loads((RUNS / name / "timing.json").read_text())["mean_request_s"]


for fixed in ("0", "7.8"):
    r = [mean(f"hbf2_fixed{fixed}_w{w}") / mean(f"ssd12_fixed{fixed}_w{w}") for w in range(5)]
    print(f"snapshot fixed {fixed} ms: " + " ".join(f"{x:.3f}" for x in r)
          + f"  mean {statistics.fmean(r):.3f}, range {min(r):.3f} to {max(r):.3f}")
