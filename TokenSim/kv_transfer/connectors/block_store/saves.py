"""Writes from the GPU to the store: prompt saves and write-back demotions.

Flow stage: KV store; a step's saves follow its compute (docs/hbf-plus.md, Write path).
"""

from __future__ import annotations

from TokenSim.mooncake import Segment

# prune released hold entries above this threshold in _hold_times
HELD_PRUNE_SIZE = 65536


class SavePath:
    """Prices a step's saves and demotions (hbf-plus write path).

    With ``save_async`` a step waits only for room in the rank's write buffer.
    """

    # run saves and demotions and return step wait
    def wait_for_save(self) -> float:
        """Run this step's prompt saves, then its demotions; return the step's wait."""
        latency = 0.0
        overlap = self.options.overlap_loads
        # issue this connector's saves, skipping canceled requests
        for plan in self._own_plans(self._metadata.saves):
            request = plan.extra.get("request")
            if request is not None and request.cancel_requested:
                continue
            latency = self._save_plan(plan, latency, overlap)
        # include write_back demotions in the step wait
        latency = self._add_demotions(latency, overlap)
        # load_async with transfer_overlap reports pending jobs and zero step wait
        if self.options.load_async and self.options.transfer_overlap:
            self.mooncake_stats.pending_async_jobs += len(self._metadata.saves)
            return 0.0
        return latency

    # background writes: drop-in waits for the put, save_async only for buffer room
    def _save_plan(self, plan, latency: float, overlap: bool) -> float:
        """Write one prompt save; return the step's wait ``latency`` including it.

        In turn, or with ``overlap_loads`` together with the step's other saves.
        """
        keys = self._pool_keys_from_plan(plan)
        # start the put after path latency and any prior serial save wait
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
        # overlap local link byte time with store accounting and blocking times
        link = plan.extra.get("link_s", 0.0)
        total_latency = plan.latency + max(store_timing.accounting_latency, link)
        blocking_latency = plan.latency + max(store_timing.blocking_latency, link)
        before = latency
        if self.options.save_async:
            # hbf-plus save_async: step waits only for write-buffer room
            done = start + max(store_timing.blocking_latency, link)
            latency += self._write_buffer_wait(keys, done, latency)
            # count write time remaining after the step resumes
            self.mooncake_stats.save_seconds_off_critical_path += max(
                0.0, done - latency
            )
        else:
            # drop-in: step waits for the whole put, max if overlapped, else summed
            latency = (
                max(latency, blocking_latency)
                if overlap
                else latency + blocking_latency
            )
        # record transfer time and incremental step wait
        self._record_plan(plan, total_latency, latency - before, "save")
        return latency

    # include batched demotions in the step wait
    def _add_demotions(self, latency: float, overlap: bool) -> float:
        """The step's wait ``latency`` plus its write-back demotions."""
        # start together or after saves, then add only the buffer wait
        if self.options.save_async:
            return latency + self._write_demotions(0.0 if overlap else latency, latency)
        # blocking demotions overlap saves or add their full duration
        if overlap:
            return max(latency, self._write_demotions(0.0))
        return latency + self._write_demotions(latency)

    # write evicted blocks and return their wait
    def _write_demotions(self, start_delay: float, latency: float = 0.0) -> float:
        """Write this step's GPU-evicted blocks as one batched transfer.

        Returns the whole write when saves block, else the wait for write-buffer room.
        """
        # drain the demotion queue and keep missing store keys
        keys = self._take_demotions()
        if not keys:
            return 0.0
        # issue one batched write after start_delay and path latency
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
        # local host bytes overlap media i/o as in start_load_kv and wait_for_save
        link = self._link_seconds(transfer, offload=self.options.enable_offload)
        blocking = copy + max(timing.blocking_latency, link)
        # wait for write completion or async buffer room
        wait = blocking
        if self.options.save_async:
            wait = self._write_buffer_wait(keys, start_delay + blocking, latency)
        # record transfer time and the selected step wait
        self.stats.record_transfer(
            blocks=len(keys),
            bytes_=len(keys) * self.block_bytes,
            latency=copy + timing.accounting_latency,
            kind="save",
            blocking_latency=wait,
        )
        # count async demotion time remaining after the step resumes
        if self.options.save_async:
            self.mooncake_stats.save_seconds_off_critical_path += max(
                0.0, start_delay + blocking - (latency + wait)
            )
        return wait

    # drain queued demotions and return missing keys
    def _take_demotions(self) -> list:
        """The pending demotions the store does not hold yet; clears the queue."""
        if not self._pending_demotions:
            return []
        # select keys still absent from the store
        store = self.service.store
        keys = [
            self._pending_demotions[i]
            for i in store.missing_indices(self._pending_demotions)
        ]
        self._pending_demotions = []
        return keys

    # describe a gpu-to-store demotion transfer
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

    # compute extra wait for async write capacity
    def _write_buffer_wait(self, keys, done: float, latency: float) -> float:
        """Seconds beyond ``latency`` the step waits to hold an async write.

        ``done`` (whole write complete) and ``latency`` count from the step's save time.
        """
        # admit new block holds at the step's current resume time
        buffer = self._write_buffer
        now = self.simulation_time + latency
        ready = self._hold_times(keys, now, done)
        resume = buffer.admit(now, [(at, self.block_bytes) for at in ready])
        stats = self.mooncake_stats
        # track peak occupancy since the last stats reset, excluding warmup
        stats.async_write_peak_bytes = max(
            stats.async_write_peak_bytes, buffer.bytes_in_flight
        )
        # record any added wait for capacity
        wait = max(0.0, resume - now)
        if wait > 0.0:
            stats.write_buffer_wait_seconds += wait
            stats.write_buffer_waits += 1
        return wait

    # compute release times for new block holds
    def _hold_times(self, keys, now: float, done: float) -> list[float]:
        """When each newly held block frees: readable, or the whole write for the last.

        A block an earlier write in flight already holds is not held twice.
        """
        objects = self.service.store.objects
        held = self._held_until
        # prune expired entries once the hold map exceeds HELD_PRUNE_SIZE
        if len(held) > HELD_PRUNE_SIZE:
            for name in [n for n, at in held.items() if at <= now]:
                del held[name]
        # hold present blocks until readable, skipping blocks already held
        ready = []
        for key in keys:
            name = key.to_string()
            obj = objects.get(name)
            if obj is None or held.get(name, -1.0) > now:
                continue
            held[name] = obj.ready_at
            ready.append(obj.ready_at)
        # keep the latest buffer slot until the whole write completes
        if ready:
            last = max(range(len(ready)), key=ready.__getitem__)
            ready[last] = max(ready[last], self.simulation_time + done)
        return ready
