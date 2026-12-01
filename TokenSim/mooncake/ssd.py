from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field

from TokenSim.errors import ConfigurationError, SimulationStateError
from TokenSim.hbfplus.admission import WriteBudget, make_admission_rule
from TokenSim.hbfplus.eviction import make_eviction_policy
from TokenSim.storage import IOCost, IORequest, StorageBackendFactory
from TokenSim.storage.ssd import legacy_ssd_backend, legacy_ssd_profile
from TokenSim.mooncake.config import MooncakeConfig
from TokenSim.mooncake.flash_log import EraseUnitLog
from TokenSim.mooncake.flash_planes import FlashPlanes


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


class OffloadTier(EraseUnitLog):
    """Offload tier simulated at block-count granularity.

    Only per-key block counts are tracked; per-block offsets/addressing are
    intentionally not simulated because no exported metric consumes them.

    hbf-plus makes these behaviors configurable (TokenSim/hbfplus,
    docs/hbf-plus.md). Policies: ``offload_eviction_policy`` picks the victim
    order (default ``lru``, the original behavior), ``offload_admission_policy``
    filters writes and ``write_budget_dwpd`` caps the write rate. Device model:
    ``media_queue`` makes operations wait for a busy medium, ``media_queue_depth``
    overlaps fixed latency across outstanding I/Os, ``media_rw`` decides how
    reads and programs share the medium (``plane`` books programs on the
    planes a key's pages occupy, flash_planes.py), ``media_erase`` erases each
    flash block before its first program, ``gc_mode`` reclaims the flash log by
    erase unit (flash_log.py), and ``read_reclaim_threshold`` counts
    read-disturb rewrites. Every default keeps TokenSim's timing.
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
        # direction, or None outside a batch, and when the batch was issued.
        self._batch: dict[str, int] | None = None
        self._batch_issue: dict[str, float] = {}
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
        self._planes = self._init_planes()
        self._plane_at: dict[str, int] = {}
        self._turn = 0
        self.policy = make_eviction_policy(
            config.offload_eviction_policy, max(1, self.logical_capacity)
        )
        self.admission = make_admission_rule(
            config.offload_admission_policy,
            max(1, self.logical_capacity),
            threshold=config.offload_admission_threshold,
            history_factor=config.offload_admission_history_factor,
        )
        # A DWPD rating is stated on the device's rated capacity when its
        # profile records one (dwpd_capacity_bytes), else on the modeled one.
        self.budget_capacity_bytes = (
            self.profile.get("dwpd_capacity_bytes") or self.backend.capacity_bytes
        ) * self.channels
        self.budget = (
            WriteBudget(
                config.write_budget_dwpd,
                self.budget_capacity_bytes,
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
    # Plane bookings (media_rw="plane", media_erase). A key's pages take the
    # next planes of its group in turn; programs and erases hold their planes.

    def _init_planes(self) -> FlashPlanes | None:
        if self.capacity_blocks <= 0 or not (
            self.config.media_rw == "plane" or self.config.media_erase
        ):
            return None
        planes, pages_per_block, page = self._flash_geometry()
        erase_us = (
            self.profile.get("erase_latency_us") if self.config.media_erase else 0
        )
        return FlashPlanes(
            planes,
            self.groups,
            pages_per_block,
            page,
            self._fixed["write"],
            (erase_us or 0.0) / 1e6,
        )

    def _group_turn(self) -> int:
        group = self._turn
        self._turn = (group + 1) % self.groups
        return group

    def _claim(self, key: str, blocks: int, group: int):
        """Stripe ``key``'s pages onto its group's next planes."""
        if self._planes is None:
            return None
        pages = self._planes.page_count(blocks * self.block_bytes)
        start = self._planes.claim(group, pages)
        self._plane_at[key] = start
        return start, pages

    def _placement(self, key: str):
        start = self._plane_at.get(key) if self._planes is not None else None
        if start is None:
            return None
        return start, self._planes.page_count(self._blocks[key] * self.block_bytes)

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
            "read",
            self._service("read", bytes_),
            now,
            channel,
            self._placement(key) if blocks else None,
            self._first_issue("read", now),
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
        rewrite = key in self._blocks
        self._remove_existing(key, from_policy=not rewrite)
        group = self._group_turn()
        planes = self._claim(key, blocks, group)
        latency, wait = self._queued(
            "write", service, start, channel, planes, self._first_issue("write", start)
        )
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
        self._place(key, blocks, start, op, channel, group)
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
        self._plane_at.pop(key, None)
        self._used_blocks -= self._blocks.pop(key, 0)
        if from_policy:
            self.policy.remove(key)
        self._protected_until.pop(key, None)
        self._reads.pop(key, None)

    def _queued(self, operation, cost, issue_at, channel, planes=None, earliest=None):
        """Latency of one operation including any wait for the medium.

        ``cost`` is (fixed latency, transfer time). With ``media_queue`` off
        the operation never waits (TokenSim). Otherwise each medium serves its
        lanes in issue order. ``media_rw`` picks the lanes: separate read and
        write lanes ("split"), one shared lane ("shared"), separate lanes
        where a read still waits out the page program in service
        ("read_priority", flash without program suspend), or separate lanes
        where a read waits for every program and erase booked on its planes
        ("plane"). With ``media_queue_depth`` above one, fixed latency
        overlaps across that many outstanding I/Os and only the transfer
        holds the lane. ``planes`` is the (first plane, pages) of the key,
        or "all" for a read striped over every plane (weights held in HBF),
        and ``earliest`` the time its batch reached the device.
        """
        fixed, transfer = cost
        service = fixed + transfer
        earliest = issue_at if earliest is None else earliest
        mode = self.config.media_queue
        if mode == "none" or service <= 0:
            return service, 0.0
        where = channel if mode == "per_rank" else None
        rw = self.config.media_rw
        lane = ("rw" if rw == "shared" else operation, where)
        start = max(issue_at, self._busy_until.get(lane, 0.0))
        # When the medium lets this I/O's command begin.
        media = start
        if rw == "read_priority" and operation == "read" and fixed > 0:
            # Only an I/O's first command waits; the rest of a batch follows it.
            program = self._fixed["write"]
            busy = self._busy_until.get(("write", where), 0.0)
            if program > 0 and busy > start:
                # Programs run back to back; the one in service finishes first.
                media = start + (busy - start) % program
        depth = self.config.media_queue_depth
        if depth > 1:
            # The fixed latency runs from issue, overlapped with up to
            # ``depth`` outstanding commands; the bytes wait for the lane. A
            # command held behind a program starts its fixed latency after it.
            first = media if media > start else issue_at
            done = max(first + fixed, start) + transfer
            self._busy_until[lane] = max(done, start + fixed / depth)
        else:
            done = media + service
            self._busy_until[lane] = done
        if planes is not None and self._planes is not None:
            done = self._on_planes(operation, planes, done, transfer, earliest)
        latency = done - issue_at
        return latency, max(0.0, latency - service)

    def _on_planes(self, operation, planes, done, transfer, earliest):
        """Hold a read behind its planes' bookings, or book a write's programs.

        The lanes keep their own byte schedule, so a read waiting for a busy
        plane does not hold up reads of other planes.
        """
        full = self._fixed[operation]
        if operation == "read":
            if self.config.media_rw != "plane":
                return done
            if planes == "all":
                # The last plane to free holds a few pages: one more sense.
                ready = self._planes.ready_all()
                return max(done, ready + full) if ready > earliest else done
            ready = self._planes.ready(*planes)
            if ready > earliest:
                done = max(done, ready + full + transfer)
            return done
        arrived = min(done - full - transfer, earliest)
        return self._planes.program(*planes, arrived, done)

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
            "media_erase": self.config.media_erase,
            "gc_unit": self.config.gc_unit,
            "gc_reserve_blocks": self.config.gc_reserve_blocks,
            "erase_unit_groups": self.groups,
            "tier_planes": self._planes.planes if self._planes is not None else None,
        }
        if self.budget is not None:
            # Only budgeted runs carry it, so other results keep their fields.
            profile["hbfplus"][
                "write_budget_capacity_bytes"
            ] = self.budget_capacity_bytes
        return profile


SSDTier = OffloadTier
