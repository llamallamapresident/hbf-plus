"""Writes from the GPU to the store: prompt saves and write-back demotions."""

from __future__ import annotations

from TokenSim.mooncake import Segment


class SavePath:
    """Prices a step's saves and demotions (hbf-plus write path).

    With ``save_async`` a write leaves the step's critical path, but its
    bytes occupy the rank's asynchronous write buffer until the media write
    completes (``async_write_buffer_bytes``, TokenSim/hbfplus/write_buffer.py).
    A step waits only when the buffer is full. Without a bound the step
    never waits, which is the behavior of hbf-plus before the buffer.
    """

    def wait_for_save(self) -> float:
        latency = 0.0
        overlap = self.options.overlap_loads
        for plan in self._own_plans(self._metadata.saves):
            request = plan.extra.get("request")
            if request is not None and request.cancel_requested:
                continue
            keys = self._pool_keys_from_plan(plan)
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
            link = plan.extra.get("link_s", 0.0)
            total_latency = plan.latency + max(store_timing.accounting_latency, link)
            blocking_latency = plan.latency + max(store_timing.blocking_latency, link)
            before = latency
            if self.options.save_async:
                # hbf-plus: the step waits only for room in the write buffer;
                # the block still becomes readable when its write completes.
                done = start + max(store_timing.blocking_latency, link)
                latency += self._write_buffer_wait(keys, done, latency)
                # The part of the write that runs after the step continues.
                self.mooncake_stats.save_seconds_off_critical_path += max(
                    0.0, done - latency
                )
            else:
                latency = (
                    max(latency, blocking_latency)
                    if overlap
                    else latency + blocking_latency
                )
            blocking_latency = latency - before  # this save's share of the step
            self.stats.record_transfer(
                blocks=plan.blocks,
                bytes_=plan.bytes,
                latency=total_latency,
                kind="save",
                blocking_latency=blocking_latency,
            )
            self.mooncake_stats.record_transfer(
                bytes_=plan.bytes,
                latency=total_latency,
                kind="store_save",
                blocking_latency=(
                    0.0
                    if plan.async_transfer and self.options.transfer_overlap
                    else blocking_latency
                ),
            )
            self.mooncake_stats.record_pool_keys(plan.keys)
        if self.options.save_async:
            latency += self._write_demotions(0.0 if overlap else latency, latency)
        elif overlap:
            latency = max(latency, self._write_demotions(0.0))
        else:
            latency += self._write_demotions(latency)
        if self.options.load_async and self.options.transfer_overlap:
            self.mooncake_stats.pending_async_jobs += len(self._metadata.saves)
            return 0.0
        return latency

    def _write_demotions(self, start_delay: float, latency: float = 0.0) -> float:
        """Write this step's GPU-evicted blocks as one batched transfer.

        Returns the step's added wait: the whole write when saves block, or
        the wait for room in the write buffer (``latency`` is the step's wait
        so far) when they are asynchronous.
        """
        if not self._pending_demotions:
            return 0.0
        store = self.service.store
        keys = [
            self._pending_demotions[i]
            for i in store.missing_indices(self._pending_demotions)
        ]
        self._pending_demotions = []
        if not keys:
            return 0.0
        transfer = self.transfer_engine.create_transfer(
            source_segment=Segment(name=f"worker-{self.config.kv_rank}", tier="vram"),
            target_segment=Segment(name="store-memory", tier="dram"),
            blocks=len(keys),
            bytes_=len(keys) * self.block_bytes,
            kind="store",
            topology="cross_node",
        )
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

    def _write_buffer_wait(self, keys, done: float, latency: float) -> float:
        """Seconds beyond ``latency`` the step waits to hold an async write.

        ``keys`` are the write's blocks, ``done`` is when the whole write
        completes and ``latency`` the step's wait so far, both measured from
        the step's save time. Each block is held until the store reports it
        readable, and the last one until the write completes.
        """
        buffer = self._write_buffer
        now = self.simulation_time + latency
        objects = self.service.store.objects
        # A block that an earlier write in flight already holds is not held
        # twice: two saves of one step can share a prefix block that only the
        # first one writes.
        held = self.__dict__.setdefault("_held_until", {})
        if len(held) > 65536:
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
