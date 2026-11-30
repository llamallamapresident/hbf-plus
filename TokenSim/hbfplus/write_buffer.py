"""Bounded memory for asynchronous KV writes (hbf-plus).

With ``save_async`` a step does not wait for its flash writes, but the KV it
writes must stay somewhere until the flash program completes. vLLM's
OffloadingConnector (vllm-project/vllm@6d779a4) keeps a store's source GPU
blocks fenced until the store finishes: a step that reallocates a fenced
block waits for its store job (``offloading/scheduler.py`` L1399-1411,
``offloading/worker.py`` L237-260). SGLang HiCache's ``write_back`` waits for
the device-to-host copy at eviction (``unified_radix_cache.py`` L1089-1093,
L4513-4525 at sgl-project/sglang@aa1fb70), and Mooncake keeps a write in a
DRAM segment until it is persisted.

``AsyncWriteBuffer`` models that memory as ``capacity_bytes`` per rank. Each
block of a write holds its bytes from the write's issue until the block's
own media write completes. When the bytes in flight exceed the capacity,
the step waits until the earliest blocks complete and the rest fit, as a
vLLM step waits for the stores of the blocks it reuses. A write larger than
the capacity therefore waits until all but ``capacity_bytes`` of it are
written. ``None`` never waits (unbounded), and 0 waits for every write to
complete, like a blocking save.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable


class AsyncWriteBuffer:
    """Bytes of one rank's asynchronous KV writes that have not completed."""

    def __init__(self, capacity_bytes: int | None):
        self.capacity_bytes = capacity_bytes
        self._blocks: list[tuple[float, int, int]] = []  # (done_at, order, bytes)
        self._order = 0
        self.bytes_in_flight = 0
        self.peak_bytes = 0

    def admit(self, now: float, blocks: Iterable[tuple[float, int]]) -> float:
        """Add a write's blocks as ``(done_at, nbytes)`` pairs.

        Returns the time from which the step may continue, ``now`` or later.
        """
        self._release(now)
        for done_at, nbytes in blocks:
            if nbytes > 0 and done_at > now:
                heapq.heappush(self._blocks, (done_at, self._order, int(nbytes)))
                self._order += 1
                self.bytes_in_flight += int(nbytes)
        resume = now
        if self.capacity_bytes is not None:
            while self.bytes_in_flight > self.capacity_bytes:
                done, _, size = heapq.heappop(self._blocks)
                self.bytes_in_flight -= size
                resume = max(resume, done)
        # The most bytes held once the step may continue (at most the bound).
        self.peak_bytes = max(self.peak_bytes, self.bytes_in_flight)
        return resume

    def _release(self, now: float) -> None:
        while self._blocks and self._blocks[0][0] <= now:
            _, _, size = heapq.heappop(self._blocks)
            self.bytes_in_flight -= size
