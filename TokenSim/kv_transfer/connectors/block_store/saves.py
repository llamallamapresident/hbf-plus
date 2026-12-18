"""Writes from the GPU to the store: prompt saves and write-back demotions.

Flow stage: KV store; a step's saves follow its compute (docs/hbf-plus.md, Write path).
"""

from __future__ import annotations

from TokenSim.mooncake import Segment

# Freed entries leave the map of held blocks once it grows past this many (``_hold_times``).
HELD_PRUNE_SIZE = 65536


class SavePath:
    """Prices a step's saves and demotions (hbf-plus write path).

    With ``save_async`` a step waits only for room in the rank's write buffer.
    """

    def wait_for_save(self) -> float:
        """Run this step's prompt saves, then its demotions; return the step's wait."""
        latency = 0.0
        overlap = self.options.overlap_loads
        for plan in self._own_plans(self._metadata.saves):
            request = plan.extra.get("request")
            if request is not None and request.cancel_requested:
                continue
            latency = self._save_plan(plan, latency, overlap)
        latency = self._add_demotions(latency, overlap)
        if self.options.load_async and self.options.transfer_overlap:
            self.mooncake_stats.pending_async_jobs += len(self._metadata.saves)
            return 0.0
        return latency

    # translate a prompt write into step wait
    def _save_plan(self, plan, latency: float, overlap: bool) -> float:
        """Write one prompt save; return the step's wait ``latency`` including it.

        In turn, or with ``overlap_loads`` together with the step's other saves.
        """
        keys = self._pool_keys_from_plan(plan)
        # serial saves inherit the wait from the previous plans in this step
        start = plan.latency if overlap else latency + plan.latency
        store_timing = self.service.store.put_with_timing(
            keys,
            blocks=plan.blocks,
            now=self.simulation_time,
            initial_delay=start,
            stats=self.mooncake_stats,
            admission_policy=self.options.admission_policy,
            channel=self.config.kv_rank,
        )
        # local link bytes stream while the store serves the write
        link = plan.extra.get("link_s", 0.0)
        total_latency = plan.latency + max(store_timing.accounting_latency, link)
        blocking_latency = plan.latency + max(store_timing.blocking_latency, link)
        before = latency
        if self.options.save_async:
            # The step waits only for room in the write buffer; the block
            # still becomes readable when its write completes.
            done = start + max(store_timing.blocking_latency, link)
            latency += self._write_buffer_wait(keys, done, latency)
            # The part of the write that runs after the step continues.
            self.mooncake_stats.save_seconds_off_critical_path += max(
                0.0, done - latency
            )
        else:
            # accumulate the slowest parallel save or the sum of serial saves
            latency = (
                max(latency, blocking_latency)
                if overlap
                else latency + blocking_latency
            )
        # record transfer cost and this plan's share of the modeled save wait
        self._record_plan(plan, total_latency, latency - before, "save")
        return latency

    def _add_demotions(self, latency: float, overlap: bool) -> float:
        """The step's wait ``latency`` plus its write-back demotions."""
        if self.options.save_async:
            return latency + self._write_demotions(0.0 if overlap else latency, latency)
        if overlap:
            return max(latency, self._write_demotions(0.0))
        return latency + self._write_demotions(latency)

    def _write_demotions(self, start_delay: float, latency: float = 0.0) -> float:
        """Write this step's GPU-evicted blocks as one batched transfer.

        Returns the whole write when saves block, else the wait for write-buffer room.
        """
        keys = self._take_demotions()
        if not keys:
            return 0.0
        store = self.service.store
        transfer = self._demotion_transfer(len(keys))
        copy = self._transfer_latency(transfer, offload=self.options.enable_offload)
        timing = store.put_with_timing(
            keys,
            blocks=len(keys),
            now=self.simulation_time,
            initial_delay=start_delay + copy,
            stats=self.mooncake_stats,
            channel=self.config.kv_rank,
        )
        self.mooncake_stats.write_back_written_blocks += len(keys)
        # On the "local" path the host link's byte time overlaps the media
        # time, as in start_load_kv and wait_for_save.
        link = self._link_seconds(transfer, offload=self.options.enable_offload)
        blocking = copy + max(timing.blocking_latency, link)
        wait = blocking
        if self.options.save_async:
            wait = self._write_buffer_wait(keys, start_delay + blocking, latency)
        self.stats.record_transfer(
            blocks=len(keys),
            bytes_=len(keys) * self.block_bytes,
            latency=copy + timing.accounting_latency,
            kind="save",
            blocking_latency=wait,
        )
        if self.options.save_async:
            self.mooncake_stats.save_seconds_off_critical_path += max(
                0.0, start_delay + blocking - (latency + wait)
            )
        return wait

    def _take_demotions(self) -> list:
        """The pending demotions the store does not hold yet; clears the queue."""
        if not self._pending_demotions:
            return []
        store = self.service.store
        keys = [
            self._pending_demotions[i]
            for i in store.missing_indices(self._pending_demotions)
        ]
        self._pending_demotions = []
        return keys

    def _demotion_transfer(self, blocks: int):
        """A store transfer of ``blocks`` blocks from this worker's GPU."""
        return self.transfer_engine.create_transfer(
            source_segment=Segment(name=f"worker-{self.config.kv_rank}", tier="vram"),
            target_segment=Segment(name="store-memory", tier="dram"),
            blocks=blocks,
            bytes_=blocks * self.block_bytes,
            kind="store",
            topology="cross_node",
        )

    def _write_buffer_wait(self, keys, done: float, latency: float) -> float:
        """Seconds beyond ``latency`` the step waits to hold an async write.

        ``done`` (whole write complete) and ``latency`` count from the step's save time.
        """
        buffer = self._write_buffer
        now = self.simulation_time + latency
        ready = self._hold_times(keys, now, done)
        resume = buffer.admit(now, [(at, self.block_bytes) for at in ready])
        stats = self.mooncake_stats
        # Peak since the stats were last reset, so warmup does not count.
        stats.async_write_peak_bytes = max(
            stats.async_write_peak_bytes, buffer.bytes_in_flight
        )
        wait = max(0.0, resume - now)
        if wait > 0.0:
            stats.write_buffer_wait_seconds += wait
            stats.write_buffer_waits += 1
        return wait

    def _hold_times(self, keys, now: float, done: float) -> list[float]:
        """When each newly held block frees: readable, or the whole write for the last.

        A block an earlier write in flight already holds is not held twice.
        """
        objects = self.service.store.objects
        held = self._held_until
        if len(held) > HELD_PRUNE_SIZE:
            for name in [n for n, at in held.items() if at <= now]:
                del held[name]
        ready = []
        for key in keys:
            name = key.to_string()
            obj = objects.get(name)
            if obj is None or held.get(name, -1.0) > now:
                continue
            held[name] = obj.ready_at
            ready.append(obj.ready_at)
        if ready:
            last = max(range(len(ready)), key=ready.__getitem__)
            ready[last] = max(ready[last], self.simulation_time + done)
        return ready
