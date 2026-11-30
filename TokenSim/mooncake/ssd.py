from __future__ import annotations

import math
from collections import deque
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field

from TokenSim.errors import ConfigurationError, SimulationStateError
from TokenSim.hbfplus.admission import WriteBudget, make_admission_rule
from TokenSim.hbfplus.eviction import make_eviction_policy
from TokenSim.storage import IOCost, IORequest, StorageBackendFactory
from TokenSim.storage.ssd import legacy_ssd_backend, legacy_ssd_profile
from TokenSim.mooncake.config import MooncakeConfig

# Erase unit assumed when a device preset gives no geometry: 256 MiB per stack.
DEFAULT_SEGMENT_BYTES = 256 << 20


@dataclass
class OffloadOperation:
    tier: str
    blocks: int
    bytes: int
    latency: float
    evicted_keys: list[str] = field(default_factory=list)
    # hbf-plus: why a write was refused ("admission", "budget", "capacity"),
    # keys this write evicted that were never read, and time spent queued.
    rejected_by: str | None = None
    evicted_unread: int = 0
    queue_wait: float = 0.0
    # hbf-plus device model: erase-unit reclaim done by this write, and the
    # expected read-disturb reclaim bytes caused by this read.
    gc_copied: int = 0
    gc_dropped: int = 0
    gc_segments: int = 0
    reclaim_bytes: float = 0.0


SSDOperation = OffloadOperation


class OffloadTier:
    """Offload tier simulated at block-count granularity.

    Only per-key block counts are tracked; per-block offsets/addressing are
    intentionally not simulated because no exported metric consumes them.

    hbf-plus makes these behaviors configurable (TokenSim/hbfplus,
    docs/hbf-plus.md). Policies: ``offload_eviction_policy`` picks the victim
    order (default ``lru``, the original behavior), ``offload_admission_policy``
    filters writes and ``write_budget_dwpd`` caps the write rate. Device model:
    ``media_queue`` makes operations wait for a busy medium, ``media_queue_depth``
    overlaps fixed latency across outstanding I/Os, ``media_rw`` decides how
    reads and programs share the medium, ``gc_mode`` reclaims the flash log by
    erase unit, and ``read_reclaim_threshold`` counts read-disturb rewrites.
    Every default keeps TokenSim's timing.
    """

    def __init__(self, config: MooncakeConfig, block_bytes: int):
        self.config = config
        self.block_bytes = max(1, int(block_bytes))
        self.legacy_ssd = config.offload is None
        self.tier = "ssd" if self.legacy_ssd else config.offload.name
        self.reference = "ssd" if self.legacy_ssd else config.offload.backend
        self.backend = (
            legacy_ssd_backend(config, self.block_bytes)
            if self.legacy_ssd
            else StorageBackendFactory.create(config.offload)
        )
        # hbf-plus: with per-rank media the backend is one channel (one GPU's
        # devices) and the tier pools media_channels of them.
        self.channels = config.media_channels
        self.capacity_blocks = (
            self.backend.capacity_bytes * self.channels // self.block_bytes
        )
        self.profile = deepcopy(self.backend.describe())
        self._blocks: dict[str, int] = {}
        self._reads: dict[str, int] = {}
        self._used_blocks = 0
        self._protected_until = {}
        self._busy_until: dict[tuple[str, object], float] = {}
        # hbf-plus batch_io: bytes already priced in the current batch per
        # direction, or None outside a batch.
        self._batch: dict[str, int] | None = None
        # Fixed (first-byte) latency per direction, for queue-depth overlap
        # and the program a read waits behind.
        # Extrapolated to zero bytes from 1- and 2-byte estimates (affine there).
        self._fixed = {
            op: (
                max(0.0, 2 * self._latency(op, 1) - self._latency(op, 2))
                if self.capacity_blocks > 0
                else 0.0
            )
            for op in ("read", "write")
        }
        self._init_segments()
        self.policy = make_eviction_policy(
            config.offload_eviction_policy, max(1, self.logical_capacity)
        )
        self.admission = make_admission_rule(
            config.offload_admission_policy,
            max(1, self.logical_capacity),
            threshold=config.offload_admission_threshold,
            history_factor=config.offload_admission_history_factor,
        )
        self.budget = (
            WriteBudget(
                config.write_budget_dwpd,
                self.backend.capacity_bytes * self.channels,
                self.block_bytes,
                config.write_budget_burst_s,
            )
            if config.write_budget_dwpd
            else None
        )
        pages = self.profile.get("pages_per_block") or 256
        threshold = config.read_reclaim_threshold
        # Expected rewrite bytes per byte read: a block of N pages is rewritten
        # once per ``threshold`` page reads (Choi et al., IEEE CAL 2026).
        self._reclaim_per_byte = pages / threshold if threshold else 0.0

    # ------------------------------------------------------------------
    # Erase-unit reclaim (gc_mode). The tier is a log of segments, each one
    # erase block on every plane of every device (the OCP spec has no device
    # GC; the host reclaims whole erase units). Writes append to the open
    # segment; eviction only invalidates. When free segments fall below the
    # reserve, the segment with the fewest live blocks is reclaimed: "drop"
    # evicts its live blocks, "copy" rewrites them (write amplification).

    def _init_segments(self) -> None:
        self.gc = self.config.gc_mode
        if self.gc == "none" or self.capacity_blocks <= 0:
            self.gc = "none"
            self.logical_capacity = self.capacity_blocks
            return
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
        segments = self.capacity_blocks // self.seg_blocks
        # Over-provisioning: ``reserve`` units of slack plus the open unit and
        # one free unit that relocation may need. Reclaim runs only when fewer
        # than two units are free, so FIFO eviction, which empties the oldest
        # unit as fast as the log fills, never copies.
        reserve = max(1, math.ceil(segments * self.config.gc_reserve))
        if segments < reserve + 4:
            raise ConfigurationError(
                f"gc_mode needs at least {reserve + 4} erase units; the tier has {segments}"
            )
        self.reserve_segments = 2
        self.logical_capacity = (segments - reserve - 2) * self.seg_blocks
        self._seg_of: dict[str, int] = {}
        self._seg_valid = [0] * segments
        self._seg_keys: list[set[str]] = [set() for _ in range(segments)]
        self._free = deque(range(1, segments))
        self._closed: set[int] = set()
        self._open = 0
        self._fill = 0

    def _place(
        self, key: str, blocks: int, now: float, op: OffloadOperation, channel=None
    ) -> None:
        if self.gc == "none":
            return
        self._append(key, blocks)
        stalled = False
        while len(self._free) < self.reserve_segments:
            before = self._free_blocks()
            self._collect(now, op, channel, force=stalled)
            # One-block keys always gain space. Multi-block keys can strand
            # the tail of a unit, or every live key can be pinned; after a
            # pass that gains nothing the next victim is dropped outright.
            stalled = self._free_blocks() <= before

    def _free_blocks(self) -> int:
        return (len(self._free) + 1) * self.seg_blocks - self._fill

    def _append(self, key: str, blocks: int) -> None:
        if self._fill + blocks > self.seg_blocks:
            self._close_open()
            self._open = self._free.popleft()
            self._fill = 0
        self._seg_of[key] = self._open
        self._seg_valid[self._open] += blocks
        self._seg_keys[self._open].add(key)
        self._fill += blocks

    def _close_open(self) -> None:
        if self._seg_valid[self._open] == 0:
            self._free.append(self._open)
        else:
            self._closed.add(self._open)

    def _collect(
        self, now: float, op: OffloadOperation, channel=None, force=False
    ) -> None:
        victim = min(self._closed, key=self._seg_valid.__getitem__)
        self._closed.remove(victim)
        op.gc_segments += 1
        # A fully live victim frees nothing by copying, so it is dropped.
        drop = self.gc == "drop" or self._seg_valid[victim] >= self.seg_blocks
        for key in list(self._seg_keys[victim]):
            blocks = self._blocks[key]
            pinned = self._protected_until.get(key, 0) > now
            fits = self._fill + blocks <= self.seg_blocks or bool(self._free)
            self._seg_valid[victim] -= blocks
            self._seg_keys[victim].discard(key)
            del self._seg_of[key]
            if (drop and not pinned) or force or not fits:
                op.gc_dropped += blocks
                op.evicted_unread += self._reads.get(key, 0) == 0
                op.evicted_keys.append(key)
                self._remove_existing(key)
                continue
            # Relocate: the copy occupies the program lane like a host write.
            op.gc_copied += blocks
            copy = self._service("write", blocks * self.block_bytes, batched=False)
            self._queued("write", copy, now, channel)
            self._append(key, blocks)
        self._free.append(victim)

    def _unplace(self, key: str) -> None:
        if self.gc == "none":
            return
        segment = self._seg_of.pop(key, None)
        if segment is None:
            return
        self._seg_valid[segment] -= self._blocks.get(key, 0)
        self._seg_keys[segment].discard(key)
        if segment in self._closed and self._seg_valid[segment] == 0:
            self._closed.remove(segment)
            self._free.append(segment)

    # ------------------------------------------------------------------

    @contextmanager
    def batch(self):
        """Price the operations inside as one I/O per direction (``batch_io``).

        Each operation pays the marginal cost along one batched request, so a
        batch of n blocks costs the backend's estimate for n blocks: one fixed
        latency plus the bytes at the batch's effective bandwidth. This models
        a deep-queue device (NVMe, or HBF's many outstanding page commands)
        serving a request's blocks together. Without ``batch_io`` every block
        pays the full fixed latency in turn, TokenSim's original behavior.
        """
        if not self.config.batch_io or self._batch is not None:
            yield
            return
        self._batch = {}
        try:
            yield
        finally:
            self._batch = None

    def _service(
        self, operation: str, nbytes: int, *, commit: bool = True, batched=True
    ) -> tuple[float, float]:
        """(fixed latency, transfer time) of an operation, marginal in a batch."""
        if nbytes <= 0:
            return 0.0, 0.0
        if self._batch is None or not batched:
            total = self._latency(operation, nbytes)
            fixed = min(total, self._fixed[operation])
            return fixed, total - fixed
        before = self._batch.get(operation, 0)
        after = before + nbytes
        cost = self._latency(operation, after) - (
            self._latency(operation, before) if before else 0.0
        )
        if commit:
            self._batch[operation] = after
        cost = max(0.0, cost)
        fixed = 0.0 if before else min(cost, self._fixed[operation])
        return fixed, cost - fixed

    def contains(self, key: str) -> bool:
        return key in self._blocks

    def read(self, key: str, *, now: float = 0.0, channel=None) -> SSDOperation:
        blocks = self._blocks.get(key, 0)
        bytes_ = blocks * self.block_bytes
        if key in self._blocks:
            self.policy.access(key)
            self._reads[key] = self._reads.get(key, 0) + 1
        latency, wait = self._queued(
            "read", self._service("read", bytes_), now, channel
        )
        return OffloadOperation(
            tier=self.tier,
            blocks=blocks,
            bytes=bytes_,
            latency=latency,
            queue_wait=wait,
            reclaim_bytes=bytes_ * self._reclaim_per_byte,
        )

    def pin(self, key: str, until: float) -> None:
        self._protected_until[key] = max(self._protected_until.get(key, 0), until)

    def write(
        self, key: str, blocks: int, *, now: float = 0, issue_at=None, channel=None
    ) -> OffloadOperation:
        """Write ``key``; ``evicted_keys`` contains ``key`` itself when refused."""
        if self.capacity_blocks <= 0:
            raise ConfigurationError(
                f"{self.tier.upper()} tier is not enabled or has zero capacity"
            )
        blocks = int(blocks)
        if blocks > self.logical_capacity or (
            self.gc != "none" and blocks > self.seg_blocks
        ):
            return self._refused(key, "capacity")
        if key not in self._blocks:
            if not self.admission.admit(key):
                return self._refused(key, "admission")
            if self.budget is not None and not self.budget.take(now):
                return self._refused(key, "budget")
        bytes_ = blocks * self.block_bytes
        # Price the write before touching residents: a bad estimate must fail
        # without evicting anything.
        service = self._service("write", bytes_, commit=False)
        extra = blocks - self._blocks.get(key, 0)
        available = self.logical_capacity - self.used_blocks
        evicted: list[str] = []
        unread = 0

        def evictable(candidate):
            return candidate != key and self._protected_until.get(candidate, 0) <= now

        while extra > available:
            victim = self.policy.victim(evictable)
            if victim is None:
                break
            available += self._blocks.get(victim, 0)
            unread += self._reads.get(victim, 0) == 0
            self._remove_existing(victim, from_policy=False)
            evicted.append(victim)
        if extra > available:
            return self._refused(key, "capacity", evicted, unread)
        start = now if issue_at is None else issue_at
        if self._batch is not None:
            self._service("write", bytes_)  # commit this block to the batch
        latency, wait = self._queued("write", service, start, channel)
        rewrite = key in self._blocks
        self._remove_existing(key, from_policy=not rewrite)
        self._blocks[key] = blocks
        self._reads.setdefault(key, 0)
        self._used_blocks += blocks
        if rewrite:
            self.policy.access(key)
        else:
            self.policy.insert(key)
        op = OffloadOperation(
            tier=self.tier,
            blocks=blocks,
            bytes=bytes_,
            latency=latency,
            evicted_keys=evicted,
            evicted_unread=unread,
            queue_wait=wait,
        )
        self._place(key, blocks, start, op, channel)
        return op

    @property
    def used_blocks(self) -> int:
        return self._used_blocks

    def _refused(self, key, reason, evicted=None, unread=0) -> OffloadOperation:
        return OffloadOperation(
            tier=self.tier,
            blocks=0,
            bytes=0,
            latency=0.0,
            evicted_keys=list(evicted or []) + [key],
            rejected_by=reason,
            evicted_unread=unread,
        )

    def _remove_existing(self, key: str, *, from_policy: bool = True) -> None:
        self._unplace(key)
        self._used_blocks -= self._blocks.pop(key, 0)
        if from_policy:
            self.policy.remove(key)
        self._protected_until.pop(key, None)
        self._reads.pop(key, None)

    def _queued(self, operation, cost, issue_at, channel):
        """Latency of one operation including any wait for the medium.

        ``cost`` is (fixed latency, transfer time). With ``media_queue`` off
        the operation never waits (TokenSim). Otherwise each medium serves its
        lanes in issue order. ``media_rw`` picks the lanes: separate read and
        write lanes ("split"), one shared lane ("shared"), or separate lanes
        where a read still waits out the page program in service
        ("read_priority", flash without program suspend). With
        ``media_queue_depth`` above one, fixed latency overlaps across that
        many outstanding I/Os and only the transfer holds the lane.
        """
        fixed, transfer = cost
        service = fixed + transfer
        mode = self.config.media_queue
        if mode == "none" or service <= 0:
            return service, 0.0
        where = channel if mode == "per_rank" else None
        rw = self.config.media_rw
        lane = ("rw" if rw == "shared" else operation, where)
        start = max(issue_at, self._busy_until.get(lane, 0.0))
        if rw == "read_priority" and operation == "read" and fixed > 0:
            # Only an I/O's first command waits; the rest of a batch follows it.
            program = self._fixed["write"]
            busy = self._busy_until.get(("write", where), 0.0)
            if program > 0 and busy > start:
                # Programs run back to back; the one in service finishes first.
                start += (busy - start) % program
        depth = self.config.media_queue_depth
        if depth > 1:
            # The fixed latency runs from issue, overlapped with up to
            # ``depth`` outstanding commands; the bytes wait for the lane.
            done = max(issue_at + fixed, start) + transfer
            self._busy_until[lane] = max(done, start + fixed / depth)
        else:
            done = start + service
            self._busy_until[lane] = done
        latency = done - issue_at
        return latency, max(0.0, latency - service)

    def _read_latency(self, bytes_: int) -> float:
        return self._latency("read", bytes_)

    def _write_latency(self, bytes_: int) -> float:
        return self._latency("write", bytes_)

    def _latency(self, operation, nbytes):
        if nbytes <= 0:
            return 0.0
        cost = self.backend.estimate_io(IORequest(operation, nbytes))
        if not isinstance(cost, IOCost):
            raise SimulationStateError("storage backend estimate_io must return IOCost")
        return float(cost.service_seconds)

    def describe(self):
        if self.legacy_ssd:
            profile = legacy_ssd_profile(self.config)
        else:
            profile = {
                "tier": self.tier,
                "backend": self.reference,
                "memory_capacity_blocks": self.config.memory_capacity_blocks,
                "capacity_blocks": self.capacity_blocks,
                "profile": deepcopy(self.profile),
                "write_blocking": True,
                "write_persistence": "blocking",
            }
        profile["hbfplus"] = {
            "eviction_policy": self.config.offload_eviction_policy,
            "admission_policy": self.config.offload_admission_policy,
            "write_budget_dwpd": self.config.write_budget_dwpd,
            "media_queue": self.config.media_queue,
            "media_channels": self.channels,
            "batch_io": self.config.batch_io,
            "media_queue_depth": self.config.media_queue_depth,
            "media_rw": self.config.media_rw,
            "gc_mode": self.gc,
            "gc_reserve": self.config.gc_reserve,
            "logical_capacity_blocks": self.logical_capacity,
            "segment_blocks": getattr(self, "seg_blocks", None),
            "read_reclaim_threshold": self.config.read_reclaim_threshold,
            "offload_path": self.config.offload_path,
            "overlap_loads": self.config.overlap_loads,
        }
        return profile


SSDTier = OffloadTier
