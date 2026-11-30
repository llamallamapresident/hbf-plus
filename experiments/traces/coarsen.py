"""Coarsen a 16-token-block trace to B-token blocks.

    python experiments/traces/coarsen.py dataset/bailian/qwen_traceA_blksz_16.jsonl 512

Writes dataset/external/coarse/<trace>_blksz_<B>.jsonl for a run with
``--block_size B``. A B-token block is shared only when every 16-token block
of the prefix up to and including it is shared, as in a prefix cache that pages
KV in B-token blocks. The trailing partial block is dropped, since paged caches
store only full blocks. HBF Sucks? runs the same study at 16, 128 and 512
tokens (its Section 7).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def coarsen(src: Path, block: int) -> Path:
    if block % 16:
        raise ValueError("block size must be a multiple of 16")
    width = block // 16
    ids: dict[tuple, int] = {}
    name = src.stem.replace("qwen_", "").replace("_blksz_16", "")
    out = ROOT / "dataset/external/coarse" / f"{name}_blksz_{block}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(src) as fin, open(out, "w", newline="\n") as fout:
        for line in fin:
            row = json.loads(line)
            fine = row["hash_ids"]
            full = min(len(fine) // width, row["input_length"] // block)
            coarse, prev = [], -1
            for i in range(full):
                key = (prev, tuple(fine[i * width : (i + 1) * width]))
                prev = ids.setdefault(key, len(ids))
                coarse.append(prev)
            row["hash_ids"] = coarse
            fout.write(json.dumps(row) + "\n")
    return out


if __name__ == "__main__":
    print(coarsen(Path(sys.argv[1]), int(sys.argv[2])))
