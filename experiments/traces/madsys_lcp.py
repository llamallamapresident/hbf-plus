"""Convert the harvardMadsys prefix-cache traces (lcp format) to TokenSim JSONL.

    python -I experiments/traces/madsys_lcp.py                 # both traces
    python -I experiments/traces/madsys_lcp.py --trace freeinference \
        --window-start-h 50 --window-hours 1                    # a chosen window

Source: https://huggingface.co/datasets/harvardMadsys/2026_prefixcache at
revision ba89a343a048073dda72617bb6087910da6214d0, files
``freeinference.lcp.zst`` (sha256 39f75bbb...5d1f7) and ``chutes.lcp.zst``
(sha256 da57f89c...9970b). Download with

    R=https://huggingface.co/datasets/harvardMadsys/2026_prefixcache/resolve
    curl -sSL -o dataset/external/madsys_prefixcache/raw/freeinference.lcp.zst \
      $R/ba89a343a048073dda72617bb6087910da6214d0/freeinference.lcp.zst

License: CC BY 4.0. Attribution: Liu, Yu and Yang, "When Fancy Eviction Fails:
Rethinking Cache Replacement For LLM Prefix Reuse", arXiv:2609.28870. The
format is PrefixSim's ``doc/lcp_format.md`` (github.com/cacheMon/PrefixSim at
160d5f81724dd9ec28b10d6abb64615e6adbb332): an 8 KiB header, then per request a
68-byte record and 16-byte block entries (block id, next-access delta).

Rule: the traces were tokenized with the Qwen3-Coder-30B-A3B tokenizer and cut
into 16-token blocks, and block ids are positionally encoded (two entries
share an id iff the block and its whole prefix are identical), so ids are
copied unchanged. Requests are stored in completion order and are re-sorted
by arrival (``start_time_us``). ``chat_id``, ``parent_chat_id`` and ``turn``
come from the record (-1 stays -1), with the 0-based turn made 1-based as
in the Bailian traces. A request whose block list is shorter than
input_length // 16 gets fresh padding ids for the rest.

The full traces hold 656M and 604M block ids, far more than TokenSim's JSONL
loader can hold in memory, so the converter writes a time window: by default
the one-hour window, aligned to whole hours of arrival time, with the most
input blocks (prompt tokens). Picking by request count instead lands on a
burst of one-token probes in freeinference. Statistics are written for the
window and, in file (completion) order, for the whole trace.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parent))

from trace_common import (  # noqa: E402
    ENGINE_BLOCK,
    EXTERNAL,
    PadIds,
    TraceStats,
    check_output,
    make_row,
    sha256_file,
    write_row,
    write_stats,
)

REVISION = "ba89a343a048073dda72617bb6087910da6214d0"
MAGIC = 0x6C63700000000001
HEADER = 8192
RECORD = struct.Struct("<qqqqqIIIiiii")
STAT_FIELDS = (
    "stat_version n_req n_block n_unique_block n_session n_user "
    "max_blocks_per_req first_complete_time_us last_complete_time_us "
    "block_size_tokens n_type"
).split()
BLOCK_DTYPE = np.dtype([("id", "<u8"), ("delta", "<i8")])


def read_exact(stream, size: int) -> bytes:
    data = stream.read(size)
    while len(data) < size:
        more = stream.read(size - len(data))
        if not more:
            raise SystemExit("lcp stream ended early")
        data += more
    return data


def iter_lcp(path: Path):
    """Yield (header, None) once, then one (record dict, block id array) each."""
    decompressor = zstandard.ZstdDecompressor(max_window_size=1 << 31)
    with path.open("rb") as raw, decompressor.stream_reader(raw) as stream:
        header = read_exact(stream, HEADER)
        magic, version = struct.unpack_from("<QQ", header, 0)
        end_magic = struct.unpack_from("<Q", header, HEADER - 8)[0]
        if magic != MAGIC or end_magic != MAGIC or version != 1:
            raise SystemExit(f"{path}: not an lcp v1 file")
        stat = dict(zip(STAT_FIELDS, struct.unpack_from("<11q", header, 16)))
        names = [
            header[16 + 88 + 32 * i : 16 + 88 + 32 * (i + 1)].split(b"\0")[0]
            for i in range(stat["n_type"])
        ]
        stat["type_names"] = [name.decode() for name in names]
        if stat["block_size_tokens"] != ENGINE_BLOCK:
            raise SystemExit(f"{path}: block size {stat['block_size_tokens']}")
        yield stat, None
        for _ in range(stat["n_req"]):
            fields = RECORD.unpack(read_exact(stream, RECORD.size))
            record = dict(
                zip(
                    "start_us complete_us chat_id parent_chat_id session_next "
                    "session user n_blocks input_length output_length turn "
                    "type_id".split(),
                    fields,
                )
            )
            blocks = np.frombuffer(
                read_exact(stream, 16 * record["n_blocks"]), dtype=BLOCK_DTYPE
            )["id"]
            yield record, blocks


def scan(path: Path) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """Whole-trace statistics in file order, plus every request's arrival time.

    Block ids are dense in first-appearance (file) order and positionally
    encoded, so a block repeats an earlier one iff its id is at most the
    largest id seen before its request, and that implies a prefix hit.
    """
    reader = iter_lcp(path)
    header, _ = next(reader)
    stats = TraceStats()
    starts, sizes = [], []
    largest = 0
    for record, blocks in reader:
        reused = int(np.count_nonzero(blocks <= largest)) if len(blocks) else 0
        if len(blocks):
            largest = max(largest, int(blocks.max()))
        stats.add(
            record["start_us"] / 1e6,
            record["input_length"],
            record["output_length"],
            record["session"],
            len(blocks),
            reused,
        )
        starts.append(record["start_us"])
        sizes.append(len(blocks))
    starts = np.asarray(starts, dtype=np.int64)
    whole = stats.to_dict(sessions_known=True)
    whole["reuse_order"] = "file order (completion time), as PrefixSim replays it"
    return header, whole, starts, np.asarray(sizes, dtype=np.int64)


def busiest_window(starts: np.ndarray, sizes: np.ndarray, hours: float) -> float:
    """Start (hours from first arrival) of the aligned window with most blocks."""
    origin = starts.min()
    span = int(hours * 3600e6)
    buckets = np.bincount((starts - origin) // span, weights=sizes)
    return float(np.argmax(buckets) * hours)


def write_window(path, out_path, start_us, end_us) -> dict:
    """Write requests arriving in [start_us, end_us), sorted by arrival."""
    reader = iter_lcp(path)
    next(reader)
    chosen = []
    for record, blocks in reader:
        if start_us <= record["start_us"] < end_us:
            chosen.append((record["start_us"], record, blocks.tolist()))
    chosen.sort(key=lambda item: item[0])
    pad = PadIds()
    stats = TraceStats()
    seen: set[int] = set()
    with out_path.open("w", newline="\n") as stream:
        for start, record, ids in chosen:
            full = record["input_length"] // ENGINE_BLOCK
            ids = ids[:full]
            if len(ids) < full:
                ids.extend(pad.take(full - len(ids)))
            reused = sum(1 for block in ids if block in seen)
            seen.update(ids)
            timestamp = (start - start_us) / 1e6
            row = make_row(
                record["chat_id"],
                record["parent_chat_id"],
                timestamp,
                record["input_length"],
                record["output_length"],
                record["turn"] + 1 if record["turn"] >= 0 else 1,
                ids,
            )
            write_row(stream, row)
            stats.add(
                timestamp,
                record["input_length"],
                record["output_length"],
                record["session"],
                len(ids),
                reused,
            )
    check_output(out_path)
    return stats.to_dict(sessions_known=True)


def convert(trace: str, window_start_h: float | None, window_hours: float) -> None:
    base = EXTERNAL / "madsys_prefixcache"
    raw = base / "raw" / f"{trace}.lcp.zst"
    header, whole, starts, sizes = scan(raw)
    origin = int(starts.min())
    hour_index = (starts - origin) // int(3600e6)
    hourly = np.bincount(hour_index)
    hourly_blocks = np.bincount(hour_index, weights=sizes).astype(np.int64)
    rule = "explicit"
    if window_start_h is None:
        rule = "aligned window with the most input blocks"
        window_start_h = busiest_window(starts, sizes, window_hours)
    start_us = origin + int(window_start_h * 3600e6)
    end_us = start_us + int(window_hours * 3600e6)
    tag = f"{trace}_h{window_start_h:g}-{window_start_h + window_hours:g}"
    name = f"madsys_{tag}"
    window = write_window(raw, base / f"{name}_blksz_16.jsonl", start_us, end_us)
    result = {
        "name": name,
        "source": f"huggingface.co/datasets/harvardMadsys/2026_prefixcache@{REVISION}",
        "raw_file": raw.name,
        "raw_sha256": sha256_file(raw),
        "trace_block_tokens": ENGINE_BLOCK,
        "tokenizer": "Qwen3-Coder-30B-A3B",
        "window": {
            "start_h_from_first_arrival": window_start_h,
            "hours": window_hours,
            "rule": rule,
        },
        **window,
        "reuse_order": "arrival order within the window, cold start",
        "whole_trace": whole,
        "lcp_header": header,
        "hourly_arrivals": hourly.tolist(),
        "hourly_input_blocks": hourly_blocks.tolist(),
    }
    write_stats(base / f"{name}_stats.json", result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trace", choices=("freeinference", "chutes"), action="append")
    parser.add_argument("--window-start-h", type=float, default=None)
    parser.add_argument("--window-hours", type=float, default=1.0)
    args = parser.parse_args()
    for trace in args.trace or ["freeinference", "chutes"]:
        convert(trace, args.window_start_h, args.window_hours)


if __name__ == "__main__":
    main()
