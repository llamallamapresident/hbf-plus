"""The offload tier's flash log of erase units and its reclaim (``gc_mode``).

Flow stage: flash tier; writes append to a group's open unit, eviction only invalidates,
and reclaim takes the unit with the fewest live blocks; docs/hbf-plus.md, Space reclaim.
"""

from __future__ import annotations

import math
from collections import deque

from TokenSim.errors import ConfigurationError

# Erase unit assumed when a device preset gives no geometry: 256 MiB per stack.
DEFAULT_SEGMENT_BYTES = 256 << 20
# Reclaim runs while a group has fewer free erase units than this (``_place``);
# they are left out of the logical capacity.
FREE_UNITS_KEPT = 2
# The fewest erase units a group may have beyond its reserve (``_reserve_units``).
MIN_UNITS_OVER_RESERVE = 4


class EraseUnitLog:
    """Erase-unit bookkeeping mixed into OffloadTier.

    OffloadTier sets ``config``, ``profile``, ``backend``, ``channels``, ``block_bytes``,
    ``capacity_blocks``, ``_blocks``, ``_reads``, ``_protected_until`` and ``_fixed`` before
    ``_init_segments``, and supplies ``_queued``, ``_service``, ``_claim``, ``_placement`` and
    ``_remove_existing``.
    """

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
        """Lay out the erase units, or keep the whole capacity without ``gc_mode``."""
        self.gc = self.config.gc_mode
        self.groups = 1
        if self.gc == "none" or self.capacity_blocks <= 0:
            self.gc = "none"
            self.logical_capacity = self.capacity_blocks
            return
        if self.config.gc_unit == "block":
            rows = self._block_units()
        else:
            rows = self._stripe_units()
        reserve = self._reserve_units(rows)
        self.reserve_segments = FREE_UNITS_KEPT
        self.seg_rows = rows
        self.logical_capacity = (
            self.groups * (rows - reserve - FREE_UNITS_KEPT) * self.seg_blocks
        )
        self._open_log(rows)

    def _block_units(self) -> int:
        """``gc_unit: block``: an erase block per plane of a key-wide group (HBFSim).

        Sets the groups and blocks per unit; returns the units per group.
        """
        planes, pages_per_block, page = self._flash_geometry()
        self.groups = max(1, planes // -(-self.block_bytes // page))
        width = planes // self.groups
        block_unit = pages_per_block * page
        self.seg_blocks = max(1, width * block_unit // self.block_bytes)
        capacity = self.backend.capacity_bytes * self.channels
        return int(capacity // (planes * block_unit))

    def _stripe_units(self) -> int:
        """``gc_unit: stripe``: one erase block on every plane of every device.

        Sets the blocks per unit; returns the units in the tier.
        """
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
        return self.capacity_blocks // self.seg_blocks

    def _reserve_units(self, rows: int) -> int:
        """Slack units per group from ``gc_reserve_blocks`` or ``gc_reserve``.

        Each group also keeps its open unit and one free unit for relocation.
        """
        reserve = self.config.gc_reserve_blocks
        if reserve is None:
            reserve = max(1, math.ceil(rows * self.config.gc_reserve))
        if rows < reserve + MIN_UNITS_OVER_RESERVE:
            raise ConfigurationError(
                f"gc_mode needs at least {reserve + MIN_UNITS_OVER_RESERVE} erase units; "
                f"the tier has {rows}"
            )
        return reserve

    def _open_log(self, rows: int) -> None:
        """Empty units for every group, each with its first unit open."""
        self._seg_of: dict[str, int] = {}
        self._seg_valid = [0] * (self.groups * rows)
        # Keys per unit in write order: reclaim visits them the same way every run.
        self._seg_keys: list[dict[str, None]] = [{} for _ in range(self.groups * rows)]
        self._free = [
            deque(range(g * rows + 1, (g + 1) * rows)) for g in range(self.groups)
        ]
        self._closed: list[set[int]] = [set() for _ in range(self.groups)]
        self._open = [g * rows for g in range(self.groups)]
        self._fill = [0] * self.groups

    def _place(self, key, blocks, now, op, channel, group) -> None:
        """Append a key to its group's log; reclaim while under ``FREE_UNITS_KEPT`` free units."""
        if self.gc == "none":
            return
        self._append(key, blocks, group)
        stalled = False
        while len(self._free[group]) < self.reserve_segments:
            before = self._free_blocks(group)
            self._collect(group, now, op, channel, force=stalled)
            # A pass can gain nothing (stranded unit tails, pinned keys); the
            # next pass then drops its victim outright.
            stalled = self._free_blocks(group) <= before

    def _free_blocks(self, group) -> int:
        """Blocks still writable in ``group``: free units plus the open unit's rest."""
        return (len(self._free[group]) + 1) * self.seg_blocks - self._fill[group]

    def _append(self, key, blocks, group) -> None:
        """Write ``key`` into the open unit, opening a free one when it is full."""
        if self._fill[group] + blocks > self.seg_blocks:
            self._close_open(group)
            self._open[group] = self._free[group].popleft()
            self._fill[group] = 0
        unit = self._open[group]
        self._seg_of[key] = unit
        self._seg_valid[unit] += blocks
        self._seg_keys[unit][key] = None
        self._fill[group] += blocks

    def _close_open(self, group) -> None:
        """Close the open unit, or free it at once when nothing in it is live."""
        unit = self._open[group]
        if self._seg_valid[unit] == 0:
            self._free[group].append(unit)
        else:
            self._closed[group].add(unit)

    # garbage collection: reclaim the closed unit with the fewest live blocks
    def _collect(self, group, now, op, channel=None, force=False) -> None:
        """Reclaim the closed unit with the fewest live blocks, dropping or copying."""
        victim = self._pick_victim(group)
        op.gc_segments += 1
        # A fully live victim frees nothing by copying, so it is dropped.
        drop = self.gc == "drop" or self._seg_valid[victim] >= self.seg_blocks
        # each live key is copied to the open unit, or dropped from the store
        for key in list(self._seg_keys[victim]):
            blocks = self._blocks[key]
            pinned = self._protected_until.get(key, 0) > now
            fits = self._fill[group] + blocks <= self.seg_blocks or bool(
                self._free[group]
            )
            self._seg_valid[victim] -= blocks
            self._seg_keys[victim].pop(key, None)
            del self._seg_of[key]
            if (drop and not pinned) or force or not fits:
                op.gc_dropped += blocks
                op.evicted_unread += self._reads.get(key, 0) == 0
                op.evicted_keys.append(key)
                self._remove_existing(key)
                continue
            # copy: read it, then program it again (_relocate)
            op.gc_copied += blocks
            self._relocate(key, blocks, now, channel, group)
        self._free[group].append(victim)

    def _pick_victim(self, group) -> int:
        """Remove and return the closed unit of ``group`` with the fewest live blocks."""
        closed = self._closed[group]
        victim = min(closed, key=self._seg_valid.__getitem__)
        closed.remove(victim)
        return victim

    def _relocate(self, key, blocks, now, channel, group) -> None:
        """Copy a live key: read it, then program it into the open unit.

        As HBFSim copies pages through HBM (``hbf_gc.cpp`` 710-743), on the I/O lanes.
        """
        nbytes = blocks * self.block_bytes
        read = self._service("read", nbytes, batched=False)
        latency, _ = self._queued("read", read, now, channel, self._placement(key))
        planes = self._claim(key, blocks, group)
        write = self._service("write", nbytes, batched=False)
        self._queued("write", write, now + latency, channel, planes)
        self._append(key, blocks, group)

    def _unplace(self, key: str) -> None:
        """Invalidate ``key``'s blocks; a closed unit with nothing live becomes free."""
        if self.gc == "none":
            return
        unit = self._seg_of.pop(key, None)
        if unit is None:
            return
        self._seg_valid[unit] -= self._blocks.get(key, 0)
        self._seg_keys[unit].pop(key, None)
        group = unit // self.seg_rows
        if unit in self._closed[group] and self._seg_valid[unit] == 0:
            self._closed[group].remove(unit)
            self._free[group].append(unit)
