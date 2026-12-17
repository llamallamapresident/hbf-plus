"""Convert the WEKA Claude Code traces (Apache 2.0) to open-loop TokenSim JSONL on ``--lanes`` lanes.
Source, revisions, checksums, schema and rules: experiments/traces/README.md.

    python -I experiments/traces/weka.py weka_042026     # busiest 2 h, 64 lanes
"""

from __future__ import annotations

import argparse
import heapq
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import orjson

sys.path.insert(0, str(Path(__file__).resolve().parent))

from trace_common import (  # noqa: E402
    ENGINE_BLOCK,
    EXTERNAL,
    PadIds,
    TraceStats,
    check_output,
    make_row,
    write_stats,
)

SOURCES = {
    "weka_042026": (
        "semianalysisai/cc-traces-weka-042026",
        "ae1ab9b568b8b5896c561692c40a6703cf5f8525",
    ),
    "weka_062126": (
        "semianalysisai/cc-traces-weka-062126",
        "23f152f6f0f9399a85901b89a6458def0ef16729",
    ),
}
EPSILON = 1e-6
TRACE_BLOCK = 64
WIDTH = TRACE_BLOCK // ENGINE_BLOCK


@dataclass
class Meta:
    trace: int
    stream: int
    index: int  # position in the stream, 0-based
    t: float
    input_length: int
    output_length: int
    api_time: float
    spawn: float | None  # spawn time for a subagent stream's requests
    hash_blocks: int
    keep: bool = True
    timestamp: float = 0.0
    chat_id: int = -1


def streams(tree: dict) -> list[list[dict]]:
    """Main stream first, then one stream per subagent, each in time order."""
    main, subs = [], []
    for entry in tree["requests"]:
        if entry["type"] == "subagent":
            spawn = entry["t"]
            inner = []
            for row in entry["requests"]:
                t = row["t"] + spawn if row["t"] + EPSILON < spawn else row["t"]
                inner.append({**row, "t": t, "_spawn": spawn})
            subs.append(sorted(inner, key=lambda row: row["t"]))
        else:
            main.append(entry)
    return [main] + subs


def scan(path: Path) -> tuple[list[Meta], list[tuple[float, float]], list[int]]:
    """Pass 1: request metadata, each trace's (first t, end) and distinct ids."""
    metas, spans, distinct = [], [], []
    with path.open("rb") as stream_file:
        for trace, line in enumerate(stream_file):
            tree = orjson.loads(line)
            ids, first, end = set(), float("inf"), 0.0
            for number, rows in enumerate(streams(tree)):
                for index, row in enumerate(rows):
                    ids.update(row["hash_ids"])
                    api = float(row.get("api_time") or 0.0)
                    first, end = min(first, row["t"]), max(end, row["t"] + api)
                    metas.append(
                        Meta(
                            trace,
                            number,
                            index,
                            row["t"],
                            row["in"],
                            row["out"],
                            api,
                            row.get("_spawn"),
                            len(row["hash_ids"]),
                        )
                    )
            spans.append((first, end))
            distinct.append(len(ids))
    return metas, spans, distinct


def cap_gaps(metas: list[Meta], spans, max_gap: float | None) -> None:
    """Shorten every idle gap longer than max_gap inside each trace."""
    if not max_gap:
        return
    by_trace: dict[int, list[Meta]] = {}
    for meta in metas:
        by_trace.setdefault(meta.trace, []).append(meta)
    for trace, items in by_trace.items():
        items.sort(key=lambda meta: meta.t)
        shift, previous = 0.0, items[0].t
        for meta in items:
            original = meta.t
            shift += max(0.0, original - previous - max_gap)
            previous = original
            meta.t = original - shift
            if meta.spawn is not None:
                meta.spawn -= shift
        first = items[0].t
        spans[trace] = (first, max(m.t + m.api_time for m in items))


def lay_out(metas: list[Meta], spans, lanes: int) -> None:
    """Assign each trace a start time on the first lane to become free.
    Lane j opens at j x mean duration / lanes, so the timeline is in steady state from the start.
    """
    mean = sum(end - first for first, end in spans) / len(spans)
    heap = [(lane * mean / lanes, lane) for lane in range(lanes)]
    offsets = []
    for first, end in spans:
        free, lane = heapq.heappop(heap)
        offsets.append(free - first)
        heapq.heappush(heap, (free + (end - first), lane))
    for meta in metas:
        meta.timestamp = meta.t + offsets[meta.trace]


def busiest_start_h(metas: list[Meta], hours: float) -> float:
    """Start of the hour-aligned window with the most kept requests."""
    counts: dict[int, int] = {}
    for meta in metas:
        if meta.keep:
            hour = int(meta.timestamp // 3600)
            counts[hour] = counts.get(hour, 0) + 1
    span = max(1, int(round(hours)))
    best = max(
        range(min(counts), max(counts) + 1),
        key=lambda h: (sum(counts.get(h + k, 0) for k in range(span)), -h),
    )
    return float(best)


def select(metas, max_context, window_start_h, window_hours) -> float | None:
    """Mark kept requests and rank them; return the window start in hours."""
    for meta in metas:
        total = meta.input_length + meta.output_length
        meta.keep = not (max_context and total > max_context)
    if window_hours:
        if window_start_h is None:
            window_start_h = busiest_start_h(metas, window_hours)
        low = window_start_h * 3600.0
        high = low + window_hours * 3600.0
        for meta in metas:
            meta.keep = meta.keep and low <= meta.timestamp < high
            meta.timestamp -= low
    kept = sorted(
        (meta for meta in metas if meta.keep),
        key=lambda meta: (meta.timestamp, meta.trace, meta.stream, meta.index),
    )
    for rank, meta in enumerate(kept):
        meta.chat_id = rank
    return window_start_h if window_hours else None


def parents(metas: list[Meta]) -> dict[int, int]:
    """Map id(meta) to the parent chat_id under the stream rule."""
    by_key = {(m.trace, m.stream, m.index): m for m in metas}
    main: dict[int, list[Meta]] = {}
    for meta in metas:
        if meta.stream == 0:
            main.setdefault(meta.trace, []).append(meta)
    result = {}
    for meta in metas:
        if not meta.keep:
            continue
        previous = None
        if meta.index > 0:
            previous = by_key[(meta.trace, meta.stream, meta.index - 1)]
        elif meta.stream > 0 and meta.spawn is not None:
            before = [
                m for m in main.get(meta.trace, []) if m.t <= meta.spawn + EPSILON
            ]
            previous = max(before, key=lambda m: m.t, default=None)
        result[id(meta)] = previous.chat_id if previous and previous.keep else -1
    return result


def write(path: Path, out_path: Path, metas, distinct, stats: TraceStats) -> None:
    """Pass 2: write kept rows unsorted to a temp file, then reorder by time."""
    offsets, total = [], 0
    for count in distinct:
        offsets.append(total)
        total += count
    parent_of = parents(metas)
    by_trace: dict[int, list[Meta]] = {}
    for meta in metas:
        by_trace.setdefault(meta.trace, []).append(meta)
    temp_path = out_path.with_suffix(".unsorted")
    index_rows = []  # (timestamp, chat_id, byte offset, length)
    pad = PadIds()
    with path.open("rb") as source, temp_path.open("wb") as temp:
        for trace, line in enumerate(source):
            items = by_trace.get(trace, [])
            if not any(meta.keep for meta in items):
                continue
            tree = orjson.loads(line)
            local: dict[int, int] = {}
            seen: set[int] = set()
            rows = [row for rows in streams(tree) for row in rows]
            pairs = sorted(zip(items, rows), key=lambda pair: pair[0].t)
            for meta, row in pairs:
                dense = [local.setdefault(h, len(local)) for h in row["hash_ids"]]
                if not meta.keep:
                    continue
                full = meta.input_length // ENGINE_BLOCK
                ids = [
                    (offsets[trace] + g) * WIDTH + i
                    for g in dense
                    for i in range(WIDTH)
                ][:full]
                if len(ids) < full:
                    ids.extend(pad.take(full - len(ids)))
                kept_trace_blocks = min(len(dense), full // WIDTH)
                reused = WIDTH * sum(1 for g in dense[:kept_trace_blocks] if g in seen)
                seen.update(dense[:kept_trace_blocks])
                record = make_row(
                    meta.chat_id,
                    parent_of[id(meta)],
                    meta.timestamp,
                    meta.input_length,
                    meta.output_length,
                    meta.index + 1,
                    ids,
                )
                data = orjson.dumps(record) + b"\n"
                index_rows.append(
                    (meta.timestamp, meta.chat_id, temp.tell(), len(data))
                )
                temp.write(data)
                stats.add(
                    meta.timestamp,
                    meta.input_length,
                    meta.output_length,
                    trace,
                    len(ids),
                    reused,
                )
    index_rows.sort()
    with temp_path.open("rb") as temp, out_path.open("wb") as out:
        for _, _, offset, length in index_rows:
            temp.seek(offset)
            out.write(temp.read(length))
    os.remove(temp_path)


def dataset_stats(metas: list[Meta], distinct: list[int]) -> dict:
    """Unfiltered statistics on the laid-out timeline, at 64-token blocks."""
    stats = TraceStats()
    for meta in metas:
        stats.add(
            meta.timestamp,
            meta.input_length,
            meta.output_length,
            meta.trace,
            meta.hash_blocks,
            0,
        )
    stats.reused_blocks = stats.input_blocks - sum(distinct)
    result = stats.to_dict(sessions_known=True)
    result["input_blocks_64"] = result.pop("input_blocks_16")
    result["prefix_reuse_ratio_64"] = result.pop("prefix_reuse_ratio")
    return result


def main() -> None:
    """Convert one WEKA trace and write the window and its statistics."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", choices=sorted(SOURCES))
    parser.add_argument("--lanes", type=int, default=64)
    parser.add_argument("--max-context", type=int, default=131072)
    parser.add_argument("--max-gap", type=float, default=None)
    parser.add_argument(
        "--window-start-h",
        type=float,
        default=None,
        help="window start on the laid-out timeline; default: busiest window",
    )
    parser.add_argument("--window-hours", type=float, default=2.0, help="0: all")
    args = parser.parse_args()
    base = EXTERNAL / args.name
    raw = base / "raw" / "traces.jsonl"
    metas, spans, distinct = scan(raw)
    cap_gaps(metas, spans, args.max_gap)
    lay_out(metas, spans, args.lanes)
    unfiltered = dataset_stats(metas, distinct)
    start_h = select(metas, args.max_context, args.window_start_h, args.window_hours)
    suffix = f"_lanes{args.lanes}"
    suffix += f"_ctx{args.max_context // 1024}k" if args.max_context else ""
    suffix += f"_gap{args.max_gap:g}s" if args.max_gap else ""
    if args.window_hours:
        suffix += f"_h{start_h:g}-{start_h + args.window_hours:g}"
    name = f"{args.name}{suffix}"
    out_path = base / f"{name}_blksz_16.jsonl"
    stats = TraceStats()
    write(raw, out_path, metas, distinct, stats)
    check_output(out_path)
    repo, revision = SOURCES[args.name]
    write_stats(
        base / f"{name}_stats.json",
        {
            "name": name,
            "source": f"huggingface.co/datasets/{repo}@{revision}",
            "trace_block_tokens": TRACE_BLOCK,
            "layout": {
                "lanes": args.lanes,
                "max_gap_s": args.max_gap,
                "max_context": args.max_context,
                "window_start_h": start_h,
                "window_hours": args.window_hours,
                "window_rule": (
                    None
                    if not args.window_hours
                    else (
                        "explicit"
                        if args.window_start_h is not None
                        else "hour-aligned window with the most kept requests"
                    )
                ),
            },
            **stats.to_dict(sessions_known=True),
            "reuse_order": "per trace (hash scope is local), kept requests only",
            "dropped_requests": sum(not meta.keep for meta in metas),
            "unfiltered": unfiltered,
        },
    )


if __name__ == "__main__":
    main()
