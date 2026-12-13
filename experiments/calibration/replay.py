"""Replay one load's request set against a real vLLM server and time each request.

It runs on the GPU instance, with only the Python standard library, against vLLM's
OpenAI-compatible ``/v1/completions`` endpoint:

- arrivals at the window's timestamps divided by the load (loads.py), the same
  scaling as TokenSim's ``--trace_timestamp_scale``;
- prompts of each request's exact length as token ids, built from its 16-token
  ``hash_ids``, so requests that share a prefix in the trace share it here and
  vLLM's prefix cache sees the reuse; no chat template is applied, because the
  trace's hashes were taken after one;
- outputs of the trace's exact length (``ignore_eos``), so decode work matches.

Per request it records the scheduled arrival, the send time, the first and last
token times and the token count. TTFT is counted from the scheduled arrival, as
TokenSim counts it from ``arrival_time``. TBT is (last - first) / (tokens - 1),
TokenSim's ``decode_time_sum / (steps - 1)``, and 0 for one-token outputs as in
TokenSim/llm/request_time.py.

    python3 replay.py --model Qwen/Qwen3-32B --load 0.1 \
      --trace traceA_w0_x0.1.jsonl --out run_x0.1.json
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

from loads import read_rows, scaled_arrivals  # beside this file in the kit

BLOCK_TOKENS = 16  # tokens per hash id in the Bailian traces (blksz_16)
VOCAB_LO, VOCAB_SPAN = 1000, 30000  # ids inside every Qwen3 tokenizer's vocabulary


def block_tokens(block_id) -> list[int]:
    """Sixteen token ids that depend only on the block id.

    Each token takes its own two bytes of the id's SHA-256 digest, so a block has
    about 30,000**16 possible encodings and two different ids practically never
    share one. Equal ids give equal blocks, so shared prefixes stay shared and
    distinct prefix paths stay distinct.
    """
    digest = hashlib.sha256(str(block_id).encode()).digest()
    return [
        VOCAB_LO + int.from_bytes(digest[2 * j : 2 * j + 2], "big") % VOCAB_SPAN
        for j in range(BLOCK_TOKENS)
    ]


def prompt_ids(row: dict) -> list[int]:
    """The prompt as token ids: one 16-token block per hash id, then a tail
    unique to this request for any tokens past the last full block."""
    ids: list[int] = []
    for block_id in row.get("hash_ids") or []:
        ids += block_tokens(block_id)
    length = int(row["input_length"])
    if len(ids) < length:
        tail = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).digest()
        ids += [
            VOCAB_LO + (tail[k % len(tail)] * 131 + k) % VOCAB_SPAN
            for k in range(length - len(ids))
        ]
    return ids[:length]


def request_body(row: dict, model: str) -> str:
    return json.dumps(
        {
            "model": model,
            "prompt": prompt_ids(row),
            "max_tokens": int(row["output_length"]),
            "min_tokens": int(row["output_length"]),
            "ignore_eos": True,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        }
    )


def completion_tokens(message: dict, seen: int) -> int:
    """Tokens generated so far, from vLLM's per-chunk usage counts."""
    usage = message.get("usage")
    if usage and "completion_tokens" in usage:
        return int(usage["completion_tokens"])
    return seen + 1 if message.get("choices") else seen


def send(url: str, body: str, record: dict) -> None:
    """Send one streaming request and record its send, first and last token times."""
    parts = urlparse(url)
    conn = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=3600)
    record["sent"] = time.perf_counter()
    try:
        conn.request(
            "POST",
            "/v1/completions",
            body=body,
            headers={"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        tokens, first, last, prompt = 0, None, None, None
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            message = json.loads(line[5:])
            prompt = (message.get("usage") or {}).get("prompt_tokens", prompt)
            count = completion_tokens(message, tokens)
            if count > tokens:
                now = time.perf_counter()
                first = first if first is not None else now
                last, tokens = now, count
        record.update(
            first=first,
            last=last,
            tokens=tokens,
            prompt_tokens=prompt,
            status=response.status,
        )
    except OSError as error:
        record.update(error=str(error))
    finally:
        conn.close()


def timings(record: dict) -> dict:
    """TTFT from the scheduled arrival and TBT as TokenSim defines them."""
    first, tokens = record.get("first"), record.get("tokens", 0)
    if first is None or tokens < 1:
        return {"ttft_s": None, "tbt_s": None}
    tbt = (record["last"] - first) / (tokens - 1) if tokens > 1 else 0.0
    return {"ttft_s": first - record["scheduled"], "tbt_s": tbt}


def replay(url: str, rows: list[dict], load: float, model: str) -> dict:
    arrivals = scaled_arrivals(rows, load)
    bodies = [request_body(row, model) for row in rows]  # built before the clock
    records = [
        {"i": i, "arrival_s": a, "input_length": int(row["input_length"])}
        for i, (row, a) in enumerate(zip(rows, arrivals))
    ]
    start = time.perf_counter()
    threads = []
    for record, body, arrival in zip(records, bodies, arrivals):
        record["scheduled"] = start + arrival
        delay = record["scheduled"] - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        thread = threading.Thread(target=send, args=(url, body, record), daemon=True)
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()
    end = time.perf_counter()
    for record, row in zip(records, rows):
        record["output_length"] = int(row["output_length"])
        record["send_lag_s"] = record["sent"] - record["scheduled"]
        record.update(timings(record))
        for key in ("scheduled", "sent", "first", "last"):
            if record.get(key) is not None:
                record[key] -= start
    return {"load": load, "duration_s": end - start, "requests": records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--load", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="replay only the requests arriving before this (the smoke probe)",
    )
    args = parser.parse_args()
    rows = read_rows(args.trace)
    if args.max_seconds is not None:
        arrivals = scaled_arrivals(rows, args.load)
        rows = [row for row, a in zip(rows, arrivals) if a < args.max_seconds]
    result = replay(args.url, rows, args.load, args.model)
    result["trace"] = args.trace.name
    args.out.write_text(json.dumps(result, indent=1))
    done = sum(1 for r in result["requests"] if r["ttft_s"] is not None)
    print(
        json.dumps(
            {"load": args.load, "requests": len(result["requests"]), "done": done}
        )
    )


if __name__ == "__main__":
    main()
