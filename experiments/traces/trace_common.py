"""Shared helpers for converting public LLM serving traces to TokenSim JSONL.

Every converter in this directory writes the open-loop format that
``TokenSim/workload/loaders.py`` reads with ``--workload_type qwen_jsonl``: one
JSON object per line, sorted by ``timestamp`` (seconds from trace start), with
``chat_id``, ``parent_chat_id`` (-1 for none), ``input_length``,
``output_length``, ``type`` ("text"), ``turn`` and ``hash_ids``.
``hash_ids`` holds exactly one id per full 16-token block of the input, and two
requests share a block id only when the trace says their prefixes are
identical up to and including that block.

Expansion rule for a trace whose hash ids cover ``B`` tokens, ``B`` a multiple
of 16: trace block ``g`` (a dense, collision-free integer for the trace's id)
becomes the ``k = B // 16`` engine ids ``g * k + i`` for ``i`` in ``0..k-1``.
Only ids of full 16-token blocks within ``input_length`` are kept, so sharing
is preserved exactly at the trace's granularity. Engine blocks the trace does
not cover (an input tail shorter than ``B``) get fresh ids from ``PAD_BASE``
upwards, which never repeat.

TokenSim requires positive input and output lengths, so rows clamp a zero
length to 1 token; the statistics keep the raw lengths and count those rows.

Raw downloads are untrusted data, so run these scripts with ``python -I``.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = ROOT / "dataset" / "external"
ENGINE_BLOCK = 16
# Fresh ids for engine blocks without trace coverage live above every derived
# id (derived ids stay far below 2**40 for all traces converted here).
PAD_BASE = 1 << 40
# Context limits worth reporting: Qwen3 native (32K), the repo's qwen3-32b.yaml
# max_position_embeddings (40,960) and Qwen3 with YaRN scaling (128K).
CONTEXT_LIMITS = (32768, 40960, 131072)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def engine_ids(
    trace_ids: list[int], trace_block: int, input_length: int, pad: "PadIds"
) -> list[int]:
    """Expand dense trace block ids to one id per full 16-token input block."""
    if trace_block % ENGINE_BLOCK:
        raise ValueError(f"trace block size {trace_block} is not a multiple of 16")
    width = trace_block // ENGINE_BLOCK
    full = input_length // ENGINE_BLOCK
    out = [g * width + i for g in trace_ids for i in range(width)][:full]
    if len(out) < full:
        out.extend(pad.take(full - len(out)))
    return out


class PadIds:
    """Unique ids for engine blocks the trace does not describe."""

    def __init__(self) -> None:
        self.next = PAD_BASE

    def take(self, count: int) -> list[int]:
        start = self.next
        self.next += count
        return list(range(start, start + count))


class Interner:
    """Map hashable keys to dense integers in first-appearance order."""

    def __init__(self) -> None:
        self.ids: dict = {}

    def __call__(self, key) -> int:
        value = self.ids.get(key)
        if value is None:
            value = self.ids[key] = len(self.ids)
        return value


def percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolation percentile (numpy's default) of sorted data."""
    if not sorted_values:
        return float("nan")
    position = (len(sorted_values) - 1) * q / 100.0
    low = math.floor(position)
    high = min(low + 1, len(sorted_values) - 1)
    weight = position - low
    return sorted_values[low] * (1 - weight) + sorted_values[high] * weight


def summarize(values: list[int]) -> dict:
    ordered = sorted(values)
    return {
        "mean": round(sum(ordered) / len(ordered), 1),
        "p50": round(percentile(ordered, 50), 1),
        "p99": round(percentile(ordered, 99), 1),
        "max": ordered[-1],
    }


@dataclass
class TraceStats:
    """Accumulates the per-trace statistics written next to each JSONL file.

    ``reused_blocks`` counts input blocks whose prefix (that block and every
    block before it in the request) appeared in an earlier request, which is
    the hit count of an unbounded prefix cache filled in arrival order.
    Converters add those counts themselves, at the trace's own granularity.
    """

    timestamps: list[float] = field(default_factory=list)
    inputs: list[int] = field(default_factory=list)
    outputs: list[int] = field(default_factory=list)
    sessions: set = field(default_factory=set)
    input_blocks: int = 0
    reused_blocks: int = 0

    def add(self, timestamp, input_length, output_length, session, blocks, reused):
        self.timestamps.append(float(timestamp))
        self.inputs.append(int(input_length))
        self.outputs.append(int(output_length))
        self.sessions.add(session)
        self.input_blocks += blocks
        self.reused_blocks += reused

    def to_dict(self, sessions_known: bool = True) -> dict:
        count = len(self.timestamps)
        start, end = min(self.timestamps), max(self.timestamps)
        duration = end - start
        totals = [i + o for i, o in zip(self.inputs, self.outputs)]
        over = {}
        for limit in CONTEXT_LIMITS:
            over[f"input_gt_{limit}"] = sum(i > limit for i in self.inputs)
            over[f"input_plus_output_gt_{limit}"] = sum(t > limit for t in totals)
        return {
            "requests": count,
            "duration_s": round(duration, 3),
            # Same definition as the loader's trace_target_qps scaling.
            "native_rate_rps": round((count - 1) / duration, 4) if duration else None,
            "input_length": summarize(self.inputs),
            "output_length": summarize(self.outputs),
            "input_blocks_16": self.input_blocks,
            "prefix_reuse_ratio": (
                round(self.reused_blocks / self.input_blocks, 4)
                if self.input_blocks
                else None
            ),
            "sessions": len(self.sessions) if sessions_known else None,
            "requests_over_context": over,
            # Rows clamp these to 1 token, as TokenSim requires positive lengths.
            "zero_input_requests": sum(i < 1 for i in self.inputs),
            "zero_output_requests": sum(o < 1 for o in self.outputs),
        }


def write_row(stream, row: dict) -> None:
    stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def make_row(chat_id, parent, timestamp, input_length, output_length, turn, ids):
    """One output row; lengths below 1 become 1 because TokenSim rejects them."""
    return {
        "chat_id": chat_id,
        "parent_chat_id": parent,
        "timestamp": round(timestamp, 6),
        "input_length": max(1, int(input_length)),
        "output_length": max(1, int(output_length)),
        "type": "text",
        "turn": turn,
        "hash_ids": ids,
    }


def write_stats(path: Path, stats: dict) -> None:
    path.write_text(json.dumps(stats, indent=1) + "\n")
    print(f"wrote {path}", file=sys.stderr)


def check_output(path: Path) -> None:
    """Verify the format contract on a written file, streaming it once."""
    last = -math.inf
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if row["timestamp"] < last:
                raise SystemExit(f"{path}:{number}: timestamps decrease")
            last = row["timestamp"]
            if len(row["hash_ids"]) != row["input_length"] // ENGINE_BLOCK:
                raise SystemExit(f"{path}:{number}: hash_ids length mismatch")
