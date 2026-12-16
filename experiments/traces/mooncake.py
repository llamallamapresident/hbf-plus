"""Convert the Mooncake FAST'25 traces (Apache 2.0) to TokenSim's 16-token JSONL.
Source, revision, checksums, attribution, schema and conversion rule: experiments/traces/README.md.

    python -I experiments/traces/mooncake.py            # all four traces
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from trace_common import (  # noqa: E402
    ENGINE_BLOCK,
    EXTERNAL,
    PadIds,
    TraceStats,
    check_output,
    engine_ids,
    make_row,
    sha256_file,
    write_row,
    write_stats,
)

TRACE_BLOCK = 512
COMMIT = "1d0e4c7587b57b78a1997be370b349b79828c5dd"
TRACES = {
    "mooncake_conversation": "conversation_trace.jsonl",
    "mooncake_toolagent": "toolagent_trace.jsonl",
    "mooncake_synthetic": "synthetic_trace.jsonl",
    "mooncake_arxiv": "mooncake_trace.jsonl",
}


def convert(name: str, raw: Path, out_dir: Path) -> dict:
    """Convert one raw trace and return its statistics."""
    rows = [json.loads(line) for line in raw.open()]
    # Stable sort keeps the file order of equal timestamps.
    rows.sort(key=lambda row: row["timestamp"])
    t0 = rows[0]["timestamp"]
    pad = PadIds()
    stats = TraceStats()
    seen: set[int] = set()
    out_path = out_dir / f"{name}_blksz_16.jsonl"
    with out_path.open("w", newline="\n") as stream:
        for chat_id, row in enumerate(rows):
            length = row["input_length"]
            ids = engine_ids(row["hash_ids"], TRACE_BLOCK, length, pad)
            # Positional ids make "seen before" equal to a prefix hit, so the
            # reuse count works on trace ids weighted by their engine blocks.
            reused = 0
            for index, trace_id in enumerate(row["hash_ids"]):
                kept = min(TRACE_BLOCK, length - index * TRACE_BLOCK) // ENGINE_BLOCK
                if trace_id in seen:
                    reused += max(kept, 0)
                seen.add(trace_id)
            timestamp = (row["timestamp"] - t0) / 1000.0
            write_row(
                stream,
                make_row(chat_id, -1, timestamp, length, row["output_length"], 1, ids),
            )
            stats.add(timestamp, length, row["output_length"], None, len(ids), reused)
    check_output(out_path)
    result = {
        "name": name,
        "source": f"github.com/kvcache-ai/Mooncake@{COMMIT}",
        "raw_file": raw.name,
        "raw_sha256": sha256_file(raw),
        "trace_block_tokens": TRACE_BLOCK,
        **stats.to_dict(sessions_known=False),
        "sessions_note": "no session ids in the trace",
    }
    write_stats(out_dir / f"{name}_stats.json", result)
    return result


def main() -> None:
    """Convert all four traces."""
    base = EXTERNAL / "mooncake"
    for name, file_name in TRACES.items():
        result = convert(name, base / "raw" / file_name, base)
        print(json.dumps({k: result[k] for k in ("name", "requests")}))


if __name__ == "__main__":
    main()
