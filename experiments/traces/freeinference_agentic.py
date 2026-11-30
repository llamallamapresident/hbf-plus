"""Convert the FreeInference agentic trace to TokenSim's 16-token JSONL format.

    python -I experiments/traces/freeinference_agentic.py              # busiest 2 h
    python -I experiments/traces/freeinference_agentic.py \
        --window-start 2026-08-31T14 --window-hours 2                  # explicit

Source: https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace
at revision bb26cf72c9c20f2b05f765d88548156a74d3c253, only the raw session
files ``release/<week>/traces/<day>.jsonl.zst`` and ``manifest.json`` (418 MB
for 16 weeks, 2026-05-17 to 2026-09-05). Download with

    hf download harvardMadsys/freeinference_agentic_trace --repo-type dataset \
      --revision bb26cf72c9c20f2b05f765d88548156a74d3c253 \
      --include "release/*/traces/*.jsonl.zst" --include "release/*/manifest.json" \
      --local-dir dataset/external/freeinference_agentic/raw

License: CC BY 4.0. Attribution: Nixon, Tian, Zheng, Gunawi and Yang, "From
Requests to Sessions: A Large-Scale Characterization of Human-Driven Agentic
Workloads", Zenodo, doi:10.5281/zenodo.23903440.

Raw schema: one agent session per line, requests in order, and a subagent
session nested under the tool call that launched it. Each request has
gateway ``start_ms`` (Unix ms), ``provider_tokens`` (provider tokenizer),
``role_tokens`` (o200k_base) and ``block_ids``, chained 16-token block ids of
the o200k_base-tokenized input (tool definitions, system prompt, messages)
with the partial final block dropped. Ids are week-local; each id has a single
predecessor (checked), so equal ids mean equal prefixes within a week.

Rule: input_length is the o200k_base count, sum(role_tokens), which equals
16 * len(block_ids) plus the dropped tail in every request checked. A block id
``b`` of week ``w`` (0-based) becomes ``w * 2**36 + b``. output_length is the
provider's completion count (the only output count released). ``timestamp``
is start_ms minus the window start. ``chat_id`` is the request's ordinal in
the deterministic walk of all files (week, day file, line, request order,
subagents depth-first after the spawning request); ``parent_chat_id`` is the
previous request of the same (sub)session, or the spawning request for a
subagent's first request; ``turn`` is turn_index + 1.

The full trace has 12.8 billion block ids, so the converter writes a window: by
default the aligned two-hour window with the most requests, a load comparable
to a Bailian window. Statistics cover the window and the whole trace; whole-
trace reuse is 1 - distinct/total block ids per week, which equals the hit
count of an unbounded prefix cache for chained ids in any arrival order.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import orjson
import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parent))

from trace_common import (  # noqa: E402
    ENGINE_BLOCK,
    EXTERNAL,
    PadIds,
    TraceStats,
    check_output,
    make_row,
    write_row,
    write_stats,
)

REVISION = "bb26cf72c9c20f2b05f765d88548156a74d3c253"
BASE = EXTERNAL / "freeinference_agentic"
WEEK_SHIFT = 36
HOUR_MS = 3_600_000


def day_files() -> list[tuple[int, Path]]:
    weeks = sorted((BASE / "raw" / "release").iterdir())
    return [
        (index, path)
        for index, week in enumerate(weeks)
        for path in sorted((week / "traces").glob("*.jsonl.zst"))
    ]


def iter_lines(path: Path):
    decompressor = zstandard.ZstdDecompressor(max_window_size=1 << 31)
    with path.open("rb") as raw, decompressor.stream_reader(raw) as stream:
        yield from io.BufferedReader(stream, 1 << 24)


def walk(session: dict, parent: int, counter: list[int], depth: int = 0):
    """Yield (ordinal, parent ordinal, depth, request) depth-first."""
    previous = parent
    for request in session["requests"]:
        ordinal = counter[0]
        counter[0] += 1
        yield ordinal, previous, depth, request
        previous = ordinal
        for call in request.get("tool_calls") or []:
            if call.get("subagent"):
                yield from walk(call["subagent"], ordinal, counter, depth + 1)


def input_length(request: dict) -> int:
    return sum(value for value in (request.get("role_tokens") or {}).values() if value)


def output_length(request: dict) -> int:
    return int((request.get("provider_tokens") or {}).get("completion") or 0)


def scan_week(job: tuple[int, list[tuple[int, Path]]]) -> dict:
    """Pass 1 for one week: statistics, hourly profile and session locations.

    Ordinals restart at 0 in each week and are offset when weeks are merged.
    """
    week, files = job
    stats = TraceStats()
    hourly_requests: dict[int, int] = defaultdict(int)
    hourly_blocks: dict[int, int] = defaultdict(int)
    sessions = []  # (file index, line index, first ordinal, min ms, max ms)
    counter = [0]
    totals = defaultdict(int)
    seen = np.zeros(1 << 24, dtype=bool)
    for file_index, path in files:
        for line_index, line in enumerate(iter_lines(path)):
            session = orjson.loads(line)
            first = counter[0]
            times = []
            for _, _, depth, request in walk(session, -1, counter):
                ids = np.asarray(request["block_ids"], dtype=np.int64)
                if len(ids) and ids.max() >= len(seen):
                    seen = np.concatenate(
                        [seen, np.zeros(int(ids.max()) + 1 - len(seen), bool)]
                    )
                seen[ids] = True
                start = request["start_ms"]
                times.append(start)
                hour = start // HOUR_MS
                hourly_requests[hour] += 1
                hourly_blocks[hour] += len(ids)
                tokens = request.get("provider_tokens") or {}
                totals["blocks"] += len(ids)
                totals["subagents"] += depth > 0 and request["step"] == 0
                totals["provider_prompt"] += tokens.get("prompt") or 0
                totals["provider_cached"] += tokens.get("cached") or 0
                totals["o200k"] += input_length(request)
                stats.add(
                    start / 1000.0,
                    input_length(request),
                    output_length(request),
                    session["session_id"],
                    len(ids),
                    0,
                )
            sessions.append((file_index, line_index, first, min(times), max(times)))
        print(f"scanned {path.name}: week {week}, {counter[0]} requests", flush=True)
    totals["distinct"] = int(np.count_nonzero(seen))
    return {
        "week": week,
        "count": counter[0],
        "stats": stats,
        "hourly_requests": dict(hourly_requests),
        "hourly_blocks": dict(hourly_blocks),
        "sessions": sessions,
        "totals": dict(totals),
    }


def scan(workers: int) -> dict:
    """Pass 1 over all weeks in parallel, merged in file order."""
    jobs: dict[int, list[tuple[int, Path]]] = defaultdict(list)
    for file_index, (week, path) in enumerate(day_files()):
        jobs[week].append((file_index, path))
    # Largest weeks first, so the slowest workers start early.
    order = sorted(
        jobs.items(), key=lambda job: -sum(path.stat().st_size for _, path in job[1])
    )
    with Pool(workers) as pool:
        parts = pool.map(scan_week, order, chunksize=1)
    parts.sort(key=lambda part: part["week"])
    stats = TraceStats()
    hourly_requests: dict[int, int] = defaultdict(int)
    hourly_blocks: dict[int, int] = defaultdict(int)
    sessions, totals, offset = [], defaultdict(int), 0
    for part in parts:
        for field in ("timestamps", "inputs", "outputs"):
            getattr(stats, field).extend(getattr(part["stats"], field))
        stats.sessions |= part["stats"].sessions
        stats.input_blocks += part["stats"].input_blocks
        for hour, value in part["hourly_requests"].items():
            hourly_requests[hour] += value
        for hour, value in part["hourly_blocks"].items():
            hourly_blocks[hour] += value
        sessions += [
            (f, n, first + offset, lo, hi) for f, n, first, lo, hi in part["sessions"]
        ]
        offset += part["count"]
        for key, value in part["totals"].items():
            totals[key] += value
    stats.reused_blocks = totals["blocks"] - totals["distinct"]
    whole = stats.to_dict(sessions_known=True)
    whole["subagent_sessions"] = totals["subagents"]
    whole["provider_cached_fraction"] = round(
        totals["provider_cached"] / totals["provider_prompt"], 4
    )
    whole["provider_over_o200k_prompt_tokens"] = round(
        totals["provider_prompt"] / totals["o200k"], 4
    )
    whole["reuse_rule"] = "1 - distinct/total block ids, per week (week-local ids)"
    weeks = sorted((BASE / "raw" / "release").iterdir())
    manifest = [
        json.loads((week / "manifest.json").read_text())["distinct_block_ids"]
        for week in weeks
    ]
    whole["distinct_ids_match_manifests"] = manifest == [
        part["totals"]["distinct"] for part in parts
    ]
    return {
        "whole": whole,
        "hourly_requests": dict(hourly_requests),
        "hourly_blocks": dict(hourly_blocks),
        "sessions": sessions,
    }


def cached_scan(rescan: bool, workers: int) -> dict:
    """Pass 1 reads 108 GB of JSON (about 15 min with 5 workers), so its result
    is kept in scan_cache.json; another window then takes a few minutes."""
    cache = BASE / "scan_cache.json"
    if cache.exists() and not rescan:
        result = json.loads(cache.read_text())
        for key in ("hourly_requests", "hourly_blocks"):
            result[key] = {int(hour): value for hour, value in result[key].items()}
        result["sessions"] = [tuple(item) for item in result["sessions"]]
        return result
    result = scan(workers)
    cache.write_text(json.dumps(result))
    return result


def busiest(hourly: dict[int, int], hours: int) -> int:
    """First hour of the aligned window of ``hours`` hours with the largest sum."""
    first, last = min(hourly), max(hourly)
    best, best_hour = -1, first
    for hour in range(first, last - hours + 2):
        total = sum(hourly.get(hour + k, 0) for k in range(hours))
        if total > best:
            best, best_hour = total, hour
    return best_hour


def write_window(scan_result: dict, start_ms: int, end_ms: int, name: str) -> dict:
    """Pass 2: re-read only the sessions that overlap [start_ms, end_ms)."""
    files = day_files()
    wanted = defaultdict(dict)
    for file_index, line_index, first, low, high in scan_result["sessions"]:
        if low < end_ms and high >= start_ms:
            wanted[file_index][line_index] = first
    rows = []
    for file_index in sorted(wanted):
        week, path = files[file_index]
        for line_index, line in enumerate(iter_lines(path)):
            first = wanted[file_index].get(line_index)
            if first is None:
                continue
            session = orjson.loads(line)
            counter = [first]
            for ordinal, parent, _, request in walk(session, -1, counter):
                start = request["start_ms"]
                if start_ms <= start < end_ms:
                    ids = [(week << WEEK_SHIFT) + b for b in request["block_ids"]]
                    rows.append((start, ordinal, parent, request, ids, session))
    rows.sort(key=lambda row: (row[0], row[1]))
    pad = PadIds()
    stats = TraceStats()
    seen: set[int] = set()
    out_path = BASE / f"{name}_blksz_16.jsonl"
    with out_path.open("w", newline="\n") as stream:
        for start, ordinal, parent, request, ids, session in rows:
            length = input_length(request)
            full = length // ENGINE_BLOCK
            if len(ids) < full:
                ids = ids + pad.take(full - len(ids))
            reused = sum(1 for block in ids if block in seen)
            seen.update(ids)
            timestamp = (start - start_ms) / 1000.0
            turn = int(request.get("turn_index") or 0) + 1
            row = make_row(
                ordinal, parent, timestamp, length, output_length(request), turn, ids
            )
            write_row(stream, row)
            stats.add(
                timestamp,
                length,
                output_length(request),
                session["session_id"],
                len(ids),
                reused,
            )
    check_output(out_path)
    return stats.to_dict(sessions_known=True)


def iso_hour(hour: int) -> str:
    moment = datetime.fromtimestamp(hour * 3600, tz=timezone.utc)
    return moment.strftime("%Y-%m-%dT%H")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--window-start", help="UTC hour, e.g. 2026-08-31T14")
    parser.add_argument("--window-hours", type=int, default=2)
    parser.add_argument(
        "--busiest-by", choices=("requests", "blocks"), default="requests"
    )
    parser.add_argument("--rescan", action="store_true", help="ignore scan_cache")
    parser.add_argument("--workers", type=int, default=5, help="weeks in parallel")
    args = parser.parse_args()
    result = cached_scan(args.rescan, args.workers)
    if args.window_start:
        moment = datetime.strptime(args.window_start, "%Y-%m-%dT%H")
        start_hour = int(moment.replace(tzinfo=timezone.utc).timestamp()) // 3600
        rule = "explicit"
    else:
        start_hour = busiest(result[f"hourly_{args.busiest_by}"], args.window_hours)
        rule = f"aligned {args.window_hours} h window with the most {args.busiest_by}"
    start_ms = start_hour * HOUR_MS
    end_ms = start_ms + args.window_hours * HOUR_MS
    name = f"freeinference_agentic_{iso_hour(start_hour).replace('-', '')}"
    name += f"_{args.window_hours}h"
    window = write_window(result, start_ms, end_ms, name)
    hours = sorted(result["hourly_requests"])
    write_stats(
        BASE / f"{name}_stats.json",
        {
            "name": name,
            "source": (
                "huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace"
                f"@{REVISION}"
            ),
            "trace_block_tokens": ENGINE_BLOCK,
            "tokenizer": "o200k_base (input); provider tokenizer (output)",
            "window": {
                "start_utc": iso_hour(start_hour),
                "hours": args.window_hours,
                "rule": rule,
            },
            **window,
            "reuse_order": "arrival order within the window, cold start",
            "whole_trace": result["whole"],
            "hourly_utc": {
                iso_hour(h): [
                    result["hourly_requests"].get(h, 0),
                    result["hourly_blocks"].get(h, 0),
                ]
                for h in range(hours[0], hours[-1] + 1)
            },
        },
    )


if __name__ == "__main__":
    main()
