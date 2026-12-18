"""How long the offload tier's I/O takes: batched pricing, media lanes and plane waits.

Flow stage: flash tier. Mixed into OffloadTier (ssd.py); every default keeps TokenSim's
timing (docs/hbf-plus.md, Media lanes, Batched I/O).
"""

from __future__ import annotations

from contextlib import contextmanager


class MediaLanes:
    """I/O timing mixed into OffloadTier: batches, lanes, queue depth and plane waits.

    OffloadTier sets ``config``, ``capacity_blocks``, ``_busy_until`` and ``_latency`` before
    ``_fixed_latencies``, then ``_fixed`` from it and ``_planes`` (``_init_planes``).
    """

    def _fixed_latencies(self) -> dict[str, float]:
        """Fixed (first-byte) latency per direction, for queue depth and read_priority.

        Extrapolated to zero bytes from 1- and 2-byte estimates, which assumes the backend's
        latency is affine in bytes (fixed latency plus bytes over bandwidth).
        """
        return {
            op: (
                max(0.0, 2 * self._latency(op, 1) - self._latency(op, 2))
                if self.capacity_blocks > 0
                else 0.0
            )
            for op in ("read", "write")
        }

    @contextmanager
    def batch(self):
        """Price the operations inside as one I/O per direction (``batch_io``).

        Each block pays its marginal cost, so n blocks cost one fixed latency plus bytes.
        """
        if not self.config.batch_io or self._batch is not None:
            yield
            return
        self._batch = {}
        self._batch_issue = {}
        try:
            yield
        finally:
            self._batch = None
            self._batch_issue = {}

    def _first_issue(self, operation: str, issue_at: float) -> float:
        """When the batch holding this operation reached the device."""
        if self._batch is None:
            return issue_at
        return self._batch_issue.setdefault(operation, issue_at)

    # (first-byte latency, transfer time) of one I/O, marginal within the batch
    def _service(
        self, operation: str, nbytes: int, *, commit: bool = True, batched=True
    ) -> tuple[float, float]:
        """(fixed latency, transfer time) of an operation, marginal in a batch."""
        if nbytes <= 0:
            return 0.0, 0.0
        # unbatched: latency(nbytes), split into first-byte and transfer
        if self._batch is None or not batched:
            total = self._latency(operation, nbytes)
            fixed = min(total, self._fixed[operation])
            return fixed, total - fixed
        # batched: block time = latency(batch + nbytes) - latency(batch)
        before = self._batch.get(operation, 0)
        after = before + nbytes
        cost = self._latency(operation, after) - (
            self._latency(operation, before) if before else 0.0
        )
        if commit:  # commit=False times the block without growing the batch
            self._batch[operation] = after
        cost = max(0.0, cost)
        # first-byte latency goes to the batch's first block only
        fixed = 0.0 if before else min(cost, self._fixed[operation])
        return fixed, cost - fixed

    def _queued(self, operation, cost, issue_at, channel, planes=None, earliest=None):
        """(latency, queue wait) of one operation of ``cost`` = (fixed, transfer).

        ``planes`` is the key's (first plane, pages) or "all" (a striped weight read);
        ``earliest``: when its batch reached the device; docs/hbf-plus.md, Media lanes.
        """
        fixed, transfer = cost
        service = fixed + transfer
        earliest = issue_at if earliest is None else earliest
        mode = self.config.media_queue
        if mode == "none" or service <= 0:
            return service, 0.0
        where = channel if mode == "per_rank" else None
        lane = ("rw" if self.config.media_rw == "shared" else operation, where)
        start = max(issue_at, self._busy_until.get(lane, 0.0))
        media = self._command_start(operation, fixed, start, where)
        done = self._book_lane(lane, issue_at, start, media, fixed, transfer, service)
        if planes is not None and self._planes is not None:
            done = self._on_planes(operation, planes, done, transfer, earliest)
        latency = done - issue_at
        return latency, max(0.0, latency - service)

    def _command_start(self, operation, fixed, start, where) -> float:
        """When the medium lets an I/O's first command begin.

        Under ``read_priority`` a read waits out the page program in service.
        """
        if (
            self.config.media_rw == "read_priority"
            and operation == "read"
            and fixed > 0
        ):
            # Only an I/O's first command waits; the rest of a batch follows it.
            program = self._fixed["write"]
            busy = self._busy_until.get(("write", where), 0.0)
            if program > 0 and busy > start:
                # Programs run back to back; the one in service finishes first.
                return start + (busy - start) % program
        return start

    # command overlap: depth > 1 overlaps startups, bytes still share the lane
    def _book_lane(self, lane, issue_at, start, media, fixed, transfer, service):
        """Hold ``lane`` for the operation and return when it completes.

        Above ``media_queue_depth`` 1 fixed latency overlaps; only bytes hold the lane.
        ``start`` is when the lane frees and ``media`` when the medium lets the first command
        begin (later than ``start`` only when it waits out a program, ``_command_start``).
        """
        depth = self.config.media_queue_depth
        if depth > 1:
            # Fixed latency runs from issue, or from ``media`` when the command waited
            # out a program after the lane freed,
            # overlapped with up to ``depth`` commands; the bytes wait for the lane.
            first = media if media > start else issue_at
            done = max(first + fixed, start) + transfer
            # next command no sooner than first-byte latency / depth after start
            self._busy_until[lane] = max(done, start + fixed / depth)
        else:
            # depth 1: lane busy through first-byte latency and transfer
            done = media + service
            self._busy_until[lane] = done
        return done

    # flash planes: reads wait on busy planes, writes book program time
    def _on_planes(self, operation, planes, done, transfer, earliest):
        """Hold a read behind its planes' bookings, or book a write's programs.

        The lanes keep their own byte schedule, so a read waiting for a busy
        plane does not hold up reads of other planes.
        """
        full = self._fixed[operation]
        if operation == "read":
            # reads see plane contention only when media_rw is plane
            if self.config.media_rw != "plane":
                return done
            if planes == "all":
                # The last plane to free holds a few pages: one more sense.
                ready = self._planes.ready_all()
                return max(done, ready + full) if ready > earliest else done
            # read starts after programs and erases on its planes finish
            ready = self._planes.ready(*planes)
            if ready > earliest:
                done = max(done, ready + full + transfer)
            return done
        # book programs from the batch's arrival at the device at the latest
        arrived = min(done - full - transfer, earliest)
        return self._planes.program(*planes, arrived, done)
