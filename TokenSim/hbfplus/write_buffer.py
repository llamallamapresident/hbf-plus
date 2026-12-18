"""Bounded memory that holds asynchronous KV writes until their programs complete.

Flow stage: KV store; with ``save_async`` a step waits only when the buffer is full
(docs/hbf-plus.md, Asynchronous write buffer).
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable


class AsyncWriteBuffer:
    """Bytes of one rank's asynchronous KV writes that have not completed.

    ``capacity_bytes`` None never waits; 0 waits for every write, like a blocking save.
    """

    def __init__(self, capacity_bytes: int | None):
        self.capacity_bytes = capacity_bytes
        self._blocks: list[tuple[float, int, int]] = []  # (done_at, order, bytes)
        self._order = 0
        self.bytes_in_flight = 0
        self.peak_bytes = 0  # most bytes held once a step may continue

    # bounded write buffer: step stalls only until pending writes fit
    def admit(self, now: float, blocks: Iterable[tuple[float, int]]) -> float:
        """Add a write's ``(done_at, nbytes)`` blocks; return when the step resumes.

        Over capacity, the step waits until the earliest blocks finish and the rest fit.
        """
        # reclaim staging bytes from writes that already finished
        self._release(now)
        # hold each pending block's bytes until its completion time
        for done_at, nbytes in blocks:
            if nbytes > 0 and done_at > now:
                heapq.heappush(self._blocks, (done_at, self._order, int(nbytes)))
                self._order += 1
                self.bytes_in_flight += int(nbytes)
        resume = now
        # stall the step until enough of the earliest completions free space
        if self.capacity_bytes is not None:
            while self.bytes_in_flight > self.capacity_bytes:
                done, _, size = heapq.heappop(self._blocks)
                self.bytes_in_flight -= size
                resume = max(resume, done)
        # measure occupancy after any backpressure wait
        self.peak_bytes = max(self.peak_bytes, self.bytes_in_flight)
        return resume

    def _release(self, now: float) -> None:
        """Drop the blocks whose writes completed by ``now``."""
        while self._blocks and self._blocks[0][0] <= now:
            _, _, size = heapq.heappop(self._blocks)
            self.bytes_in_flight -= size
