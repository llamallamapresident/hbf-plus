"""Convert the Mooncake FAST'25 traces to TokenSim's 16-token JSONL format.

    python -I experiments/traces/mooncake.py            # all four traces

Source: https://github.com/kvcache-ai/Mooncake, directory ``FAST25-release``
at commit 1d0e4c7587b57b78a1997be370b349b79828c5dd (the last commit touching
it, 2026-07-03). Download the raw files with

    C=1d0e4c7587b57b78a1997be370b349b79828c5dd
    B=https://raw.githubusercontent.com/kvcache-ai/Mooncake/$C/FAST25-release
    mkdir -p dataset/external/mooncake/raw && cd dataset/external/mooncake/raw
    for f in traces/conversation_trace.jsonl traces/toolagent_trace.jsonl \
             traces/synthetic_trace.jsonl arxiv-trace/mooncake_trace.jsonl; do
      curl -sSL -o "$(basename $f)" "$B/$f"; done

SHA-256 of the raw files:

    conversation_trace.jsonl  b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df
    toolagent_trace.jsonl     48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71
    synthetic_trace.jsonl     bd070915a98fc0ed264d7cfef2ce746002eb3076a695ec31ba2674c0111ec131
    mooncake_trace.jsonl      b434f1816a707f4bac697235588184ebc374c9907cb981bb65fb0643471fe711

License: Apache License 2.0 (the repository's LICENSE-APACHE). Attribution:
Qin et al., "Mooncake: Trading More Storage for Less Computation", FAST'25.

Raw schema: ``timestamp`` (ms from trace start), ``input_length``,
``output_length`` and ``hash_ids`` with one remapped id per 512-token block,
covering ceil(input_length / 512) blocks. The ids are positionally encoded
(each id has one predecessor and one position in all four files), and an id
of a partial last block is never reused as a full block and always has the
same tail length, so its full 16-token sub-blocks are shared exactly.

Rule: Mooncake id ``h`` becomes engine ids ``32 * h + i`` (i = 0..31), cut to
input_length // 16 ids. Timestamps become seconds. The traces carry no
session ids, so every request gets ``parent_chat_id = -1`` and ``turn = 1``.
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
    base = EXTERNAL / "mooncake"
    for name, file_name in TRACES.items():
        result = convert(name, base / "raw" / file_name, base)
        print(json.dumps({k: result[k] for k in ("name", "requests")}))


if __name__ == "__main__":
    main()
