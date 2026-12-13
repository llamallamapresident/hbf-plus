"""Request sets for the calibration loads (experiments/calibration/README.md).

A load is a multiplier on the window's own arrival rate, as in experiments/run.py:
arrival times are the window's timestamps, counted from its first request and
divided by the load (TokenSim's ``--trace_timestamp_scale 1/load``). Each load
replays the requests whose scaled arrival falls in the first ``minutes``. The
measured replay (replay.py) and the simulator (simulate.py) read the same subset
file, so both sides see the same requests in the same order.

    python experiments/calibration/loads.py \
      --window dataset/windows/traceA_w0.jsonl \
      --loads 0.05 0.1 0.15 0.2 \
      --out dataset/windows/calibration

The subsets go under dataset/windows/, which git ignores, because traces stay
out of the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

# Qwen3's configured context limit (max_position_embeddings), which vLLM uses as
# max_model_len. vLLM rejects longer requests, so neither side replays them.
MAX_CONTEXT = 40_960
MINUTES = 10.0


def read_rows(path: Path) -> list[dict]:
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def fits(row: dict, max_context: int = MAX_CONTEXT) -> bool:
    return int(row["input_length"]) + int(row["output_length"]) <= max_context


def subset(
    rows: list[dict],
    load: float,
    minutes: float = MINUTES,
    max_context: int = MAX_CONTEXT,
) -> tuple[list[dict], int]:
    """Rows whose scaled arrival is inside the first ``minutes``, and the number
    of rows in that span dropped for exceeding ``max_context``."""
    if load <= 0:
        raise ValueError("load must be positive")
    ordered = sorted(rows, key=lambda row: float(row["timestamp"]))
    t0 = float(ordered[0]["timestamp"])
    span = minutes * 60.0
    inside = [row for row in ordered if (float(row["timestamp"]) - t0) / load < span]
    kept = [row for row in inside if fits(row, max_context)]
    return kept, len(inside) - len(kept)


def scaled_arrivals(rows: list[dict], load: float) -> list[float]:
    """Arrival times in seconds from the first request, divided by the load."""
    t0 = min(float(row["timestamp"]) for row in rows)
    return [(float(row["timestamp"]) - t0) / load for row in rows]


def offered_rate(rows: list[dict], load: float) -> float:
    """Requests per second offered at this load: (n - 1) over the last arrival."""
    arrivals = scaled_arrivals(rows, load)
    last = max(arrivals)
    if len(arrivals) < 2 or last <= 0:
        raise ValueError("need at least two arrivals over a positive span")
    return (len(arrivals) - 1) / last


def subset_name(window: Path, load: float) -> str:
    return f"{window.stem}_x{load:g}.jsonl"


def write_subsets(
    window: Path, loads: list[float], out: Path, minutes: float = MINUTES
) -> list[dict]:
    """Write one subset file per load and return a manifest row for each."""
    rows = read_rows(window)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for load in loads:
        kept, dropped = subset(rows, load, minutes)
        path = out / subset_name(window, load)
        text = "".join(json.dumps(row) + "\n" for row in kept)
        path.write_text(text)
        manifest.append(
            {
                "window": window.name,
                "load": load,
                "minutes": minutes,
                "file": path.name,
                "requests": len(kept),
                "dropped_over_context": dropped,
                "offered_req_s": round(offered_rate(kept, load), 6),
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
        )
    (out / f"{window.stem}_manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=Path, required=True)
    parser.add_argument("--loads", type=float, nargs="+", required=True)
    parser.add_argument("--minutes", type=float, default=MINUTES)
    parser.add_argument("--out", type=Path, default=Path("dataset/windows/calibration"))
    args = parser.parse_args()
    for row in write_subsets(args.window, args.loads, args.out, args.minutes):
        print(json.dumps(row))


if __name__ == "__main__":
    main()
