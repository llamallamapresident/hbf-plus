"""Drop requests longer than a model's context window.

    python experiments/traces/cap_context.py IN.jsonl 131072

Writes IN with ``_ctx<cap/1024>k`` before ``_blksz_`` and prints how many
requests it kept. Qwen3-32B serves 131,072 tokens with YaRN scaling, so the
extension's traces keep requests whose input plus output fit in 128K.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def cap(src: Path, limit: int) -> Path:
    out = src.with_name(src.name.replace("_blksz_", f"_ctx{limit // 1024}k_blksz_"))
    kept = total = 0
    with open(src) as fin, open(out, "w", newline="\n") as fout:
        for line in fin:
            total += 1
            row = json.loads(line)
            if row["input_length"] + row["output_length"] <= limit:
                kept += 1
                fout.write(line)
    print(f"{out}: kept {kept} of {total}")
    return out


if __name__ == "__main__":
    cap(Path(sys.argv[1]), int(sys.argv[2]))
