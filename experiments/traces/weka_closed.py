"""Filter the raw WEKA trace trees for closed-loop AgentX replay at 16-token blocks.

    python -I experiments/traces/weka_closed.py weka_062126

TokenSim replays the raw trees with ``--workload_type agentx_weka``
(docs/agentx.md), which keeps each tree's dependencies: a request waits for its
predecessors and then for the recorded gap before it. The replay needs two
changes to the raw file for this study, and this script writes them to
``dataset/external/<name>/<name>_closed_ctx128k_blksz_16.jsonl``.

  * Context cap: requests whose input plus output exceeds ``--max-context``
    (default 131,072, Qwen3 with YaRN) are dropped, the same rule as weka.py.
    A dropped request's time stays in the gap before the stream's next kept
    request, so the replay waits as long as the recording did. A subagent
    without kept requests, or without a kept main-stream request before it
    (the turn that spawns it), is dropped. A tree without kept main-stream
    requests is dropped.
  * Block size: the trees hash 64-token blocks, and TokenSim's AgentX replay
    accepts an engine block only as a multiple of the trace block. Each
    64-token hash ``h`` becomes the 16-token hashes ``4h .. 4h+3`` and the tree
    declares ``block_size`` 16 (trace_common.engine_ids, the open-loop rule).
    Hash scope stays local to the tree, and the replay salts every tree play.

Every kept tree is checked with TokenSim's AgentX parser. Raw downloads are
untrusted data, so run this script with ``python -I``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import orjson

sys.path.insert(0, str(Path(__file__).resolve().parent))

from trace_common import (  # noqa: E402
    EXTERNAL,
    PadIds,
    TraceStats,
    engine_ids,
    write_stats,
)
from weka import SOURCES, TRACE_BLOCK  # noqa: E402

ENGINE_BLOCK = 16


def fits(row: dict, max_context: int) -> bool:
    return not max_context or row["in"] + row["out"] <= max_context


def convert_row(row: dict, pad: PadIds) -> dict:
    ids = engine_ids(row["hash_ids"], TRACE_BLOCK, row["in"], pad)
    return {**row, "hash_ids": ids}


def filter_tree(tree: dict, max_context: int, pad: PadIds) -> tuple[dict | None, dict]:
    """The tree with over-context requests removed and 16-token hash ids."""
    counts = {"raw_requests": 0, "dropped_requests": 0, "subagents_dropped": 0}
    entries, main_kept = [], False
    for entry in tree["requests"]:
        if entry["type"] == "subagent":
            rows = entry["requests"]
            kept = [convert_row(r, pad) for r in rows if fits(r, max_context)]
            counts["raw_requests"] += len(rows)
            counts["dropped_requests"] += len(rows) - len(kept)
            if kept and main_kept:
                entries.append({**entry, "requests": kept})
            elif kept:
                counts["dropped_requests"] += len(kept)
                counts["subagents_dropped"] += 1
            else:
                counts["subagents_dropped"] += 1
            continue
        counts["raw_requests"] += 1
        if fits(entry, max_context):
            entries.append(convert_row(entry, pad))
            main_kept = True
        else:
            counts["dropped_requests"] += 1
    if not main_kept:
        counts["dropped_requests"] = counts["raw_requests"]
        return None, counts
    return {**tree, "block_size": ENGINE_BLOCK, "requests": entries}, counts


def main() -> None:
    from TokenSim.errors import WorkloadValidationError
    from TokenSim.workload.agentx_support.parser import parse_trace_graph

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", choices=sorted(SOURCES))
    parser.add_argument("--max-context", type=int, default=131072)
    args = parser.parse_args()
    base = EXTERNAL / args.name
    raw = base / "raw" / "traces.jsonl"
    suffix = f"_ctx{args.max_context // 1024}k" if args.max_context else ""
    name = f"{args.name}_closed{suffix}"
    out_path = base / f"{name}_blksz_16.jsonl"
    stats, pad = TraceStats(), PadIds()
    totals = dict.fromkeys(
        ("trees", "trees_kept", "trees_unparsed", "raw_requests", "dropped_requests"), 0
    )
    totals["subagents_dropped"] = 0
    with raw.open("rb") as source, out_path.open("wb") as out:
        for line in source:
            tree, counts = filter_tree(orjson.loads(line), args.max_context, pad)
            totals["trees"] += 1
            for key, value in counts.items():
                totals[key] += value
            if tree is None:
                continue
            try:
                graph = parse_trace_graph(tree)
            except WorkloadValidationError as error:
                print(f"dropped tree {tree['id']}: {error}", file=sys.stderr)
                totals["trees_unparsed"] += 1
                totals["dropped_requests"] += sum(
                    len(e["requests"]) if e["type"] == "subagent" else 1
                    for e in tree["requests"]
                )
                continue
            totals["trees_kept"] += 1
            seen: set[int] = set()
            for turn in sorted(graph.all_turns(), key=lambda t: t.request.t):
                ids = turn.request.hash_ids
                reused = 0
                for h in ids:
                    if h not in seen:
                        break
                    reused += 1
                seen.update(ids)
                stats.add(
                    turn.request.t,
                    turn.request.input_length,
                    turn.request.output_length,
                    graph.trace_id,
                    len(ids),
                    reused,
                )
            out.write(orjson.dumps(tree) + b"\n")
    repo, revision = SOURCES[args.name]
    summary = stats.to_dict(sessions_known=True)
    # Request times are per tree, so a span or rate over all trees means nothing.
    for key in ("duration_s", "native_rate_rps"):
        summary.pop(key)
    write_stats(
        base / f"{name}_stats.json",
        {
            "name": name,
            "source": f"huggingface.co/datasets/{repo}@{revision}",
            "trace_block_tokens": TRACE_BLOCK,
            "engine_block_tokens": ENGINE_BLOCK,
            "max_context": args.max_context,
            **totals,
            **summary,
            "reuse_order": "per tree in recorded time order, kept requests only",
        },
    )


if __name__ == "__main__":
    main()
