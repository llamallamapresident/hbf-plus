"""Measure the BF16 all-reduce between the instance's GPUs (README.md here).

vLLM 0.24.0 turns its custom all-reduce off on more than two GPUs without NVLink
and all-reduces with NCCL. This script times NCCL all-reduces through
torch.distributed, the same NCCL library the vLLM install loads, from 1 MiB to
1 GiB, and reports bus bandwidth as nccl-tests defines it (8 KiB to 1 GiB):
busbw = 2 (n - 1) / n x bytes / time. simulate.py's ``link`` arm takes the
largest message's bus bandwidth.

    torchrun --nproc_per_node 4 allreduce.py --out allreduce.json
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.distributed as dist

# 8 KiB to 1 GiB. Decode all-reduces are batch x 5,120 x 2 bytes for Qwen3-32B,
# 10 KiB at batch 1 to 2.6 MiB at batch 256, so the small sizes set TPOT.
SIZES = [2**k for k in range(13, 31)]
WARMUP, ITERS = 5, 20


def bus_bandwidth(nbytes: int, seconds: float, ranks: int) -> float:
    return 2 * (ranks - 1) / ranks * nbytes / seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="allreduce.json")
    args = parser.parse_args()
    dist.init_process_group("nccl")
    rank, ranks = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    rows = []
    for nbytes in SIZES:
        tensor = torch.ones(nbytes // 2, dtype=torch.bfloat16, device="cuda")
        for _ in range(WARMUP):
            dist.all_reduce(tensor)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(ITERS):
            dist.all_reduce(tensor)
        torch.cuda.synchronize()
        seconds = (time.perf_counter() - start) / ITERS
        rows.append(
            {
                "bytes": nbytes,
                "time_us": seconds * 1e6,
                "busbw_bytes_per_s": bus_bandwidth(nbytes, seconds, ranks),
            }
        )
    if rank == 0:
        record = {"ranks": ranks, "nccl": list(torch.cuda.nccl.version()), "rows": rows}
        with open(args.out, "w") as handle:
            json.dump(record, handle, indent=1)
        print(json.dumps(rows[-1]))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
