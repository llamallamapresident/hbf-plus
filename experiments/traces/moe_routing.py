"""Per-layer expert selection statistics from real MoE routing traces.

    python -I experiments/traces/moe_routing.py                        # defaults
    python -I experiments/traces/moe_routing.py --raw <dir> --out <json>

Source: https://huggingface.co/datasets/core12345/MoE_expert_selection_trace at
revision 27febb7b2d24169560a9f6f83d38eb53f94916cf, model directory
``Qwen/Qwen3-235B-A22B-FP8`` (Yu et al., "Patterns behind Chaos: Forecasting
Data Movement for Efficient Large-Scale MoE LLM Inference", arXiv:2510.05497).
The repository declares no license and is gated: Hugging Face asks each user
to sign in and accept the access conditions, which shares the account's
contact information with the authors. Do that yourself, then download the
documented subset (about 0.82 GB):

    hf download core12345/MoE_expert_selection_trace --repo-type dataset \
      --revision 27febb7b2d24169560a9f6f83d38eb53f94916cf \
      --include "Qwen/Qwen3-235B-A22B-FP8/mmlu/abstract_algebra/*" \
      --include "Qwen/Qwen3-235B-A22B-FP8/mmlu/college_computer_science/*" \
      --include "Qwen/Qwen3-235B-A22B-FP8/HuggingFaceH4/aime_2024/*" \
      --local-dir dataset/external/moe_routing/raw

Raw format: one JSON file per query, a list with one element per output token.
Element 0 is the prefill step and maps each layer to an [input_tokens][top_k]
matrix of expert ids; later elements are decode steps (at most 128) whose
matrix has one row. Layers without experts map to null.

Output (``dataset/external/moe_routing/qwen3-235b-a22b_expert_freq.json``):
per-layer expert selection counts for prefill and decode, the Zipf exponent
``s`` fitted per layer to the rank-frequency curve (least squares of log count
on log rank over the experts with nonzero count, the form of the fork's
``zipf`` routing, load proportional to 1 / rank ** s), the distinct experts
per layer of each prefill step, and the mean distinct experts per layer when
``B`` decode tokens drawn at random (seeded) from all queries run in one step.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from trace_common import EXTERNAL, summarize, write_stats  # noqa: E402

REVISION = "27febb7b2d24169560a9f6f83d38eb53f94916cf"
MODEL = "Qwen/Qwen3-235B-A22B-FP8"
BATCH_SIZES = (1, 8, 32, 64, 128, 256)


def layer_index(key: str) -> int:
    match = re.search(r"\d+", str(key))
    if match is None:
        raise SystemExit(f"cannot read a layer index from key {key!r}")
    return int(match.group())


def rows(matrix) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.int64)
    return array.reshape(-1, array.shape[-1])


def zipf_exponent(counts: np.ndarray) -> float | None:
    ordered = np.sort(counts[counts > 0])[::-1]
    if len(ordered) < 3:
        return None
    ranks = np.log(np.arange(1, len(ordered) + 1))
    slope = np.polyfit(ranks, np.log(ordered), 1)[0]
    return round(float(-slope), 4)


def collect(files: list[Path]):
    prefill, decode = {}, {}
    prefill_distinct: list[float] = []
    decode_tokens: list[dict[int, np.ndarray]] = []
    top_k = 0
    for path in files:
        steps = json.loads(path.read_text())
        for number, step in enumerate(steps):
            token_rows = {}
            distinct = []
            for key, matrix in step.items():
                if matrix is None:
                    continue
                layer = layer_index(key)
                selected = rows(matrix)
                top_k = max(top_k, selected.shape[1])
                target = prefill if number == 0 else decode
                ids, counts = np.unique(selected, return_counts=True)
                bucket = target.setdefault(layer, {})
                for expert, count in zip(ids.tolist(), counts.tolist()):
                    bucket[expert] = bucket.get(expert, 0) + count
                if number == 0:
                    distinct.append(len(ids))
                else:
                    token_rows[layer] = selected[0]
            if distinct:
                prefill_distinct.append(sum(distinct) / len(distinct))
            if token_rows:
                decode_tokens.append(token_rows)
    return prefill, decode, prefill_distinct, decode_tokens, top_k


def dense(histograms: dict, layers: list[int], experts: int) -> np.ndarray:
    table = np.zeros((len(layers), experts), dtype=np.int64)
    for row, layer in enumerate(layers):
        for expert, count in histograms.get(layer, {}).items():
            table[row, expert] = count
    return table


def batch_distinct(decode_tokens, layers, sizes, samples, seed) -> dict:
    rng = np.random.default_rng(seed)
    result = {}
    for size in sizes:
        if size > len(decode_tokens):
            continue
        means = []
        for _ in range(samples):
            picks = rng.choice(len(decode_tokens), size=size, replace=False)
            per_layer = [
                len({int(e) for i in picks for e in decode_tokens[i].get(layer, ())})
                for layer in layers
            ]
            means.append(sum(per_layer) / len(per_layer))
        result[str(size)] = round(sum(means) / len(means), 2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=EXTERNAL / "moe_routing" / "raw")
    parser.add_argument(
        "--out",
        type=Path,
        default=EXTERNAL / "moe_routing" / "qwen3-235b-a22b_expert_freq.json",
    )
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    files = sorted(args.raw.rglob("*.json"))
    if not files:
        raise SystemExit(f"no trace files under {args.raw}; see the docstring")
    prefill, decode, prefill_distinct, decode_tokens, top_k = collect(files)
    layers = sorted(set(prefill) | set(decode))
    experts = max(
        args.experts,
        1 + max(max(h) for h in (*prefill.values(), *decode.values()) if h),
    )
    tables = {"prefill": dense(prefill, layers, experts)}
    tables["decode"] = dense(decode, layers, experts)
    tables["all"] = tables["prefill"] + tables["decode"]
    zipf = {
        phase: [zipf_exponent(row) for row in table] for phase, table in tables.items()
    }
    valid = [value for value in zipf["all"] if value is not None]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_stats(
        args.out,
        {
            "model": MODEL,
            "source": f"huggingface.co/datasets/core12345/MoE_expert_selection_trace@{REVISION}",
            "files": [path.relative_to(args.raw).as_posix() for path in files],
            "queries": len(files),
            "decode_tokens": len(decode_tokens),
            "layers": layers,
            "num_experts": experts,
            "top_k": top_k,
            "zipf_s_mean_over_layers": (
                round(sum(valid) / len(valid), 4) if valid else None
            ),
            "zipf_s_per_layer": zipf,
            "prefill_distinct_experts_per_layer": (
                summarize([round(v) for v in prefill_distinct])
                if prefill_distinct
                else None
            ),
            "decode_batch_distinct_experts_per_layer": batch_distinct(
                decode_tokens, layers, BATCH_SIZES, args.samples, args.seed
            ),
            "max_load_over_mean_per_layer": {
                phase: [
                    round(float(row.max() / row.mean()), 3) if row.sum() else None
                    for row in table
                ]
                for phase, table in tables.items()
            },
            "histograms": {
                phase: {str(layer): table[i].tolist() for i, layer in enumerate(layers)}
                for phase, table in tables.items()
            },
            "rule": (
                "counts of (token, layer, expert) selections; zipf s = -slope of "
                "log(count) on log(rank) over experts with nonzero count"
            ),
            "batch_samples": args.samples,
            "seed": args.seed,
        },
    )


if __name__ == "__main__":
    main()
