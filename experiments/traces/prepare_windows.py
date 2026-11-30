"""Cut each Bailian trace into non-overlapping windows with timestamps rebased to 0.

The WINDOWS experiment replays the five traceA windows to give results an
interval across workload samples (the simulator itself is deterministic, so
the workload is the source of variance). Every other Bailian cell replays
the full trace. The SMOKE experiment replays the first 400 requests of
traceA's first window, written as ``smoke_w0.jsonl``.

    python experiments/traces/prepare_windows.py     # 5 windows of 20 min per trace

Inputs: dataset/bailian/qwen_<trace>_blksz_16.jsonl from
https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon at commit
5f7439c51ec248a0c585f7d90a41a6f57773b912 (sha256 values in experiments/README.md).
Outputs: dataset/windows/<trace>_w<index>.jsonl, smoke_w0.jsonl and
windows.json (requests and mean lengths per window).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRACES = ("traceA", "traceB", "coder", "thinking")
SMOKE_REQUESTS = 400  # the SMOKE experiment's window: traceA window 0


def cut(trace: str, windows: int, minutes: float, out: Path) -> list[dict]:
    source = ROOT / f"dataset/bailian/qwen_{trace}_blksz_16.jsonl"
    rows = [json.loads(line) for line in source.open()]
    rows.sort(key=lambda r: r["timestamp"])
    t0, t1 = rows[0]["timestamp"], rows[-1]["timestamp"]
    span = minutes * 60.0
    # Spread the windows evenly over the trace; they never overlap.
    stride = (t1 - t0 - span) / max(1, windows - 1)
    if stride < span:
        raise SystemExit(f"{trace}: {windows} windows of {minutes} min overlap")
    summary = []
    for index in range(windows):
        start = t0 + index * stride
        chosen = [r for r in rows if start <= r["timestamp"] < start + span]
        path = out / f"{trace}_w{index}.jsonl"
        with path.open("w") as f:
            for row in chosen:
                row = dict(row)
                row["timestamp"] = round(row["timestamp"] - start, 6)
                f.write(json.dumps(row) + "\n")
        summary.append(
            {
                "trace": trace,
                "window": index,
                "start_s": round(start - t0, 1),
                "minutes": minutes,
                "requests": len(chosen),
                "mean_input": round(
                    sum(r["input_length"] for r in chosen) / len(chosen), 1
                ),
                "mean_output": round(
                    sum(r["output_length"] for r in chosen) / len(chosen), 1
                ),
            }
        )
    return summary


def write_smoke(out: Path) -> None:
    """The first SMOKE_REQUESTS requests of traceA's first window."""
    with (out / "traceA_w0.jsonl").open() as source:
        lines = [line for _, line in zip(range(SMOKE_REQUESTS), source)]
    (out / "smoke_w0.jsonl").write_text("".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", type=int, default=5)
    parser.add_argument("--minutes", type=float, default=20.0)
    parser.add_argument("--traces", nargs="*", default=list(TRACES))
    args = parser.parse_args()
    out = ROOT / "dataset/windows"
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for trace in args.traces:
        summary += cut(trace, args.windows, args.minutes, out)
    if "traceA" in args.traces:
        write_smoke(out)
    (out / "windows.json").write_text(json.dumps(summary, indent=1))
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
