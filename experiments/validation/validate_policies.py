"""Check the eviction ports (TokenSim/hbfplus/eviction.py) against libCacheSim.

libCacheSim (github.com/1a1a11a/libCacheSim, Python package ``libcachesim``)
is the cache simulator the S3-FIFO authors built; it implements LRU, FIFO,
LFU, ARC and S3-FIFO in C. Both sides replay the same request streams into
caches of unit-size objects and report miss ratios.

    python experiments/validation/validate_policies.py make      # write the request streams
    python experiments/validation/validate_policies.py ours      # our policies
    python experiments/validation/validate_policies.py lcs       # libCacheSim (Linux; WSL on Windows)
    python experiments/validation/validate_policies.py compare   # table + experiments/validation/policies.csv

The streams and both sides' miss ratios go to a scratch directory, by default
``hbfplus-validate-policies`` under the system's temporary directory. Pass the
same ``--work DIR`` to every step when they run on different systems (for
example the ``lcs`` step under WSL). Only ``compare`` writes into the
repository, to experiments/validation/policies.csv.

Streams: two Zipf streams (alpha 0.8 and 1.0, 20,000 objects, 200,000
requests, seed 0) and the first 4,000 requests of Bailian traceA as KV block
accesses (each prompt's 16-token block ids, prefix-chained as TokenSim keys).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
WORK = Path(tempfile.gettempdir()) / "hbfplus-validate-policies"
POLICIES = ("lru", "fifo", "lfu", "arc", "s3fifo")
LCS_NAMES = {
    "lru": "LRU",
    "fifo": "FIFO",
    "lfu": "LFU",
    "arc": "ARC",
    "s3fifo": "S3FIFO",
}
SIZES = (0.01, 0.05, 0.1, 0.2)


def make(work: Path):
    work.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    for alpha in (0.8, 1.0):
        objects = 20_000
        weights = [1.0 / (i + 1) ** alpha for i in range(objects)]
        order = list(range(objects))
        rng.shuffle(order)
        stream = rng.choices(order, weights=weights, k=200_000)
        (work / f"zipf{alpha}.txt").write_text("\n".join(map(str, stream)))
    ids, stream = {}, []
    with open(ROOT / "dataset/bailian/qwen_traceA_blksz_16.jsonl") as f:
        for index, line in enumerate(f):
            if index >= 4000:
                break
            parent = None
            for block in json.loads(line)["hash_ids"]:
                parent = ids.setdefault((parent, block), len(ids))
                stream.append(parent)
    (work / "traceA_blocks.txt").write_text("\n".join(map(str, stream)))
    print("streams written to", work)


def streams(work: Path):
    return {
        p.stem: [int(x) for x in p.read_text().split()]
        for p in sorted(work.glob("*.txt"))
    }


def miss_ratio_ours(name, stream, capacity):
    sys.path.insert(0, str(ROOT))
    from TokenSim.hbfplus.eviction import make_eviction_policy

    policy = make_eviction_policy(name, capacity)
    misses = 0
    for key in stream:
        if key in policy:
            policy.access(key)
            continue
        misses += 1
        if len(policy) >= capacity:
            policy.victim(lambda _: True)
        policy.insert(key)
    return misses / len(stream)


def miss_ratio_lcs(name, stream, capacity):
    import libcachesim as lcs

    cache = getattr(lcs, LCS_NAMES[name])(cache_size=capacity)
    request = lcs.Request()
    request.obj_size = 1
    misses = 0
    for key in stream:
        request.obj_id = key
        misses += not cache.get(request)
    return misses / len(stream)


def run(work: Path, side: str):
    function = miss_ratio_ours if side == "ours" else miss_ratio_lcs
    rows = []
    for stream_name, stream in streams(work).items():
        unique = len(set(stream))
        for share in SIZES:
            capacity = max(10, int(unique * share))
            for policy in POLICIES:
                rows.append(
                    {
                        "stream": stream_name,
                        "size": share,
                        "capacity": capacity,
                        "policy": policy,
                        "miss_ratio": function(policy, stream, capacity),
                    }
                )
                print(rows[-1], flush=True)
    (work / f"{side}.json").write_text(json.dumps(rows, indent=1))


def compare(work: Path):
    ours = {
        (r["stream"], r["size"], r["policy"]): r
        for r in json.loads((work / "ours.json").read_text())
    }
    lcs = {
        (r["stream"], r["size"], r["policy"]): r
        for r in json.loads((work / "lcs.json").read_text())
    }
    rows = []
    for key, mine in sorted(ours.items()):
        theirs = lcs[key]["miss_ratio"]
        rows.append(
            {
                "stream": key[0],
                "size": key[1],
                "policy": key[2],
                "ours": round(mine["miss_ratio"], 4),
                "libcachesim": round(theirs, 4),
                "abs_diff": round(abs(mine["miss_ratio"] - theirs), 4),
            }
        )
    with (HERE / "policies.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for policy in POLICIES:
        diffs = [r["abs_diff"] for r in rows if r["policy"] == policy]
        print(
            f"{policy:7s} max |miss ratio difference| = {max(diffs):.4f}  mean = {sum(diffs) / len(diffs):.4f}"
        )


def main():
    steps = {
        "make": make,
        "ours": lambda work: run(work, "ours"),
        "lcs": lambda work: run(work, "lcs"),
        "compare": compare,
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=list(steps))
    parser.add_argument("--work", type=Path, default=WORK, help="scratch directory")
    args = parser.parse_args()
    steps[args.step](args.work)


if __name__ == "__main__":
    main()
