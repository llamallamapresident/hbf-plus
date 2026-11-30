"""Erase-unit reclaim of the offload tier's flash log (hbf-plus ``gc_mode``).

The tier is a log of erase units. ``gc_unit: stripe`` (default) makes a unit
one erase block on every plane of every device: the OCP specification has no
device GC, so the host reclaims whole erase units. ``gc_unit: block`` follows
HBFSim (MBZUAI), which reclaims one erase block on one plane
(``src/host/hbf_gc.cpp``). HBFSim stripes a key's pages over consecutive
planes, so the blocks that hold one key's pages on its planes hold the same
keys and die together. A unit is those blocks, one erase block on each plane
of a group as wide as a key, and the groups take keys in turn.

Writes append to their group's open unit and eviction only invalidates. When
a group has fewer than two free units, its unit with the fewest live blocks
is reclaimed: "drop" evicts the live blocks and "copy" reads and rewrites
them (write amplification). ``gc_reserve`` or ``gc_reserve_blocks`` (HBFSim's
``hbf-gc-reserved-free-blocks-per-plane``, 2) sets the slack.
"""

from __future__ import annotations

import math
from collections import deque

from TokenSim.errors import ConfigurationError

# Erase unit assumed when a device preset gives no geometry: 256 MiB per stack.
DEFAULT_SEGMENT_BYTES = 256 << 20


class EraseUnitLog:
    """Erase-unit bookkeeping mixed into OffloadTier."""

    def _flash_geometry(self) -> tuple[int, int, int]:
        """(planes in the tier, pages per erase block, page bytes)."""
        profile = self.profile
        page = int(profile.get("page_bytes") or 4096)
        pages_per_block = int(profile.get("pages_per_block") or 256)
        if profile.get("planes"):
            planes = profile["planes"] * float(profile.get("stacks") or 1.0)
        else:
            # The planes that sustain the program rate: rate x program time / page.
            bounds = (profile.get("binding_bounds") or {}).get("write") or {}
            rate = bounds.get("array") or profile.get("seq_write_bandwidth_bytes_per_s")
            planes = (rate or 0.0) * self._fixed["write"] / page
        return max(1, round(planes)) * self.channels, pages_per_block, page

    def _init_segments(self) -> None:
        self.gc = self.config.gc_mode
        self.groups = 1
        if self.gc == "none" or self.capacity_blocks <= 0:
            self.gc = "none"
            self.logical_capacity = self.capacity_blocks
            return
        if self.config.gc_unit == "block":
            planes, pages_per_block, page = self._flash_geometry()
            self.groups = max(1, planes // -(-self.block_bytes // page))
            width = planes // self.groups
            block_unit = pages_per_block * page
            self.seg_blocks = max(1, width * block_unit // self.block_bytes)
            capacity = self.backend.capacity_bytes * self.channels
            rows = int(capacity // (planes * block_unit))
        else:
            geometry = (
                self.profile.get("planes"),
                self.profile.get("pages_per_block"),
                self.profile.get("page_bytes") or 4096,
            )
            stacks = float(self.profile.get("stacks") or 1.0) * self.channels
            if geometry[0] and geometry[1]:
                segment_bytes = stacks * geometry[0] * geometry[1] * geometry[2]
            else:
                segment_bytes = stacks * DEFAULT_SEGMENT_BYTES
            self.seg_blocks = max(1, int(segment_bytes // self.block_bytes))
            rows = self.capacity_blocks // self.seg_blocks
        # Over-provisioning per group: ``reserve`` units of slack plus the open
        # unit and one free unit that relocation may need. Reclaim runs only
        # when fewer than two units are free, so FIFO eviction, which empties
        # the oldest unit as fast as the log fills, never copies.
        reserve = self.config.gc_reserve_blocks
        if reserve is None:
            reserve = max(1, math.ceil(rows * self.config.gc_reserve))
        if rows < reserve + 4:
            raise ConfigurationError(
                f"gc_mode needs at least {reserve + 4} erase units; the tier has {rows}"
            )
        self.reserve_segments = 2
        self.seg_rows = rows
        self.logical_capacity = self.groups * (rows - reserve - 2) * self.seg_blocks
        self._seg_of: dict[str, int] = {}
        self._seg_valid = [0] * (self.groups * rows)
        self._seg_keys: list[set[str]] = [set() for _ in range(self.groups * rows)]
        self._free = [
            deque(range(g * rows + 1, (g + 1) * rows)) for g in range(self.groups)
        ]
        self._closed: list[set[int]] = [set() for _ in range(self.groups)]
        self._open = [g * rows for g in range(self.groups)]
        self._fill = [0] * self.groups

    def _place(self, key, blocks, now, op, channel, group) -> None:
        if self.gc == "none":
            return
        self._append(key, blocks, group)
        stalled = False
        while len(self._free[group]) < self.reserve_segments:
            before = self._free_blocks(group)
            self._collect(group, now, op, channel, force=stalled)
            # One-block keys always gain space. Multi-block keys can strand
            # the tail of a unit, or every live key can be pinned; after a
            # pass that gains nothing the next victim is dropped outright.
            stalled = self._free_blocks(group) <= before

    def _free_blocks(self, group) -> int:
        return (len(self._free[group]) + 1) * self.seg_blocks - self._fill[group]

    def _append(self, key, blocks, group) -> None:
        if self._fill[group] + blocks > self.seg_blocks:
            self._close_open(group)
            self._open[group] = self._free[group].popleft()
            self._fill[group] = 0
        unit = self._open[group]
        self._seg_of[key] = unit
        self._seg_valid[unit] += blocks
        self._seg_keys[unit].add(key)
        self._fill[group] += blocks

    def _close_open(self, group) -> None:
        unit = self._open[group]
        if self._seg_valid[unit] == 0:
            self._free[group].append(unit)
        else:
            self._closed[group].add(unit)

    def _collect(self, group, now, op, channel=None, force=False) -> None:
        closed = self._closed[group]
        victim = min(closed, key=self._seg_valid.__getitem__)
        closed.remove(victim)
        op.gc_segments += 1
        # A fully live victim frees nothing by copying, so it is dropped.
        drop = self.gc == "drop" or self._seg_valid[victim] >= self.seg_blocks
        for key in list(self._seg_keys[victim]):
            blocks = self._blocks[key]
            pinned = self._protected_until.get(key, 0) > now
            fits = self._fill[group] + blocks <= self.seg_blocks or bool(
                self._free[group]
            )
            self._seg_valid[victim] -= blocks
            self._seg_keys[victim].discard(key)
            del self._seg_of[key]
            if (drop and not pinned) or force or not fits:
                op.gc_dropped += blocks
                op.evicted_unread += self._reads.get(key, 0) == 0
                op.evicted_keys.append(key)
                self._remove_existing(key)
                continue
            op.gc_copied += blocks
            self._relocate(key, blocks, now, channel, group)
        self._free[group].append(victim)

    def _relocate(self, key, blocks, now, channel, group) -> None:
        """Copy a live key: read it, then program it into the open unit.

        HBFSim copies every live page through HBM, a page read followed by
        a page program (``hbf_gc.cpp``, lines 710-743). The copy occupies the
        read and program lanes, and their planes, like host I/O.
        """
        nbytes = blocks * self.block_bytes
        read = self._service("read", nbytes, batched=False)
        latency, _ = self._queued("read", read, now, channel, self._placement(key))
        planes = self._claim(key, blocks, group)
        write = self._service("write", nbytes, batched=False)
        self._queued("write", write, now + latency, channel, planes)
        self._append(key, blocks, group)

    def _unplace(self, key: str) -> None:
        if self.gc == "none":
            return
        unit = self._seg_of.pop(key, None)
        if unit is None:
            return
        self._seg_valid[unit] -= self._blocks.get(key, 0)
        self._seg_keys[unit].discard(key)
        group = unit // self.seg_rows
        if unit in self._closed[group] and self._seg_valid[unit] == 0:
            self._closed[group].remove(unit)
            self._free[group].append(unit)
