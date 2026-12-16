"""Run one cell of HBF Sucks?'s TokenSim snapshot (0b8d751) on 1,200 traceA requests at 1 request a second.

    python experiments/snapshot/run.py <hbf2|ssd12> [--fixed_ms X]

hbf2 is half HBM with HBF behind it, ssd12 full HBM with four SSDs, both with the snapshot's own 8-B200 cluster and
Qwen3-32B files at TP 8. --fixed_ms adds X ms to every decode step, the fixed cost (all-reduces and kernel launches)
the snapshot's roofline leaves out. Writes experiments/snapshot/runs/<kv>_fixed<X>/timing.json with the mean request
latency and the decode steps' count and total time.
"""

import argparse
import json
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

S = Path(__file__).resolve().parent
ROOT = S.parents[1]

if os.environ.get("_SNAP_CHILD") != "1":
    p = argparse.ArgumentParser()
    p.add_argument("kv", choices=["hbf2", "ssd12"])
    p.add_argument("--fixed_ms", type=float, default=0.0)
    p.add_argument("--window", type=int, help="replay dataset/windows/traceA_w<N>.jsonl instead of the full trace")
    a = p.parse_args()
    assert (S / "ts_snap").is_dir(), "run experiments/snapshot/setup.sh first"
    name = "dataset/bailian/qwen_traceA_blksz_16.jsonl" if a.window is None else f"dataset/windows/traceA_w{a.window}.jsonl"
    trace = ROOT / name
    assert trace.exists(), f"{trace} missing: download it as in experiments/README.md"
    out = S / "runs" / (f"{a.kv}_fixed{a.fixed_ms:g}" + ("" if a.window is None else f"_w{a.window}"))
    out.mkdir(parents=True, exist_ok=False)
    args = ["benchmark.py", "--batching", "paged-attn", "--block_size", "16", "--workload_type", "qwen_jsonl",
            "--dataset_path", str(trace), "--request_count", "1200", "--trace_target_qps", "1", "--verbose", "none",
            "--results_path", str(out / "res"), "--qps", "1", "--cluster", "data/clusters/8_b200/h8.json",
            "--kv_transfer_config", str(S / "configs" / f"{a.kv}.json"), "--model", "data/psla/qwen3-32b.json",
            "--tensor_parallel_size", "8", "--max_parallem_sum", "99999"]
    t0 = time.time()
    env = dict(os.environ, _SNAP_CHILD="1", SNAP_OUT=str(out), SNAP_FIXED_MS=str(a.fixed_ms), OMP_NUM_THREADS="1",
               MPLCONFIGDIR=str(out / ".mpl"))
    with open(out / "log.txt", "w") as log:
        rc = subprocess.run([str(S / ".venv/bin/python"), "-I", __file__, *args], stdout=log,
                            stderr=subprocess.STDOUT, env=env).returncode
    print(out.name, f"rc={rc}", f"wall_s={time.time() - t0:.0f}", (out / "timing.json").read_text())
    sys.exit(rc)

# Child: run the snapshot's benchmark.py from its own folder, with the fixed cost added to each decode step.
out, fixed_s = Path(os.environ["SNAP_OUT"]), float(os.environ["SNAP_FIXED_MS"]) / 1000
sys.path.insert(0, str(S / "ts_snap"))
os.chdir(S / "ts_snap")
sys.argv = sys.argv[1:]
from TokenSim.latency import roofline  # noqa: E402

OBS = {"decode_steps": 0, "decode_s": 0.0}
_step = roofline.RooflineLatencyBackend.estimate_step_latency


def step(self, requests):
    v = _step(self, requests)
    build = bool(requests) and (requests[0].is_prefill or getattr(requests[0], "needs_recompute", False))
    if requests and not build and v > 0:
        v += fixed_s
        OBS["decode_steps"] += 1
        OBS["decode_s"] += v
    return v


roofline.RooflineLatencyBackend.estimate_step_latency = step
rc = 0
try:
    runpy.run_path("benchmark.py", run_name="__main__")
except SystemExit as e:
    rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
finally:
    from TokenSim.llm.llm_request import g_time

    times = [t.request_time for t in g_time.time]
    (out / "timing.json").write_text(json.dumps({"n": len(times), "mean_request_s": sum(times) / len(times), **OBS}))
sys.exit(rc)
