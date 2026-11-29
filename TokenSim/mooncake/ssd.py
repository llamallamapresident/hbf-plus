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


SSDOperation = OffloadOperation


class OffloadTier:
    """Offload tier simulated at block-count granularity.

    Only per-key block counts are tracked; per-block offsets/addressing are
    intentionally not simulated because no exported metric consumes them.

    hbf-plus makes four behaviors configurable (TokenSim/hbfplus):
    ``offload_eviction_policy`` picks the victim order (default ``lru``, the
    original behavior), ``offload_admission_policy`` filters writes,
    ``write_budget_dwpd`` caps the write rate with a token bucket, and
    ``media_queue`` makes operations wait for a busy medium (``none`` keeps
    the original contention-free timing).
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
        self.policy = make_eviction_policy(
            config.offload_eviction_policy, max(1, self.capacity_blocks)
        )
        self.admission = make_admission_rule(
            config.offload_admission_policy,
            max(1, self.capacity_blocks),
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
        self._busy_until: dict[tuple[str, object], float] = {}
        # hbf-plus batch_io: bytes already priced in the current batch per
        # direction, or None outside a batch.
        self._batch: dict[str, int] | None = None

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

    def _service(self, operation: str, nbytes: int, *, commit: bool = True) -> float:
        if self._batch is None or nbytes <= 0:
            return self._latency(operation, nbytes)
        before = self._batch.get(operation, 0)
        after = before + nbytes
        cost = self._latency(operation, after) - (
            self._latency(operation, before) if before else 0.0
        )
        if commit:
            self._batch[operation] = after
        return max(0.0, cost)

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
        if blocks > self.capacity_blocks:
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
        available = self.capacity_blocks - self.used_blocks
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
        return OffloadOperation(
            tier=self.tier,
            blocks=blocks,
            bytes=bytes_,
            latency=latency,
            evicted_keys=evicted,
            evicted_unread=unread,
            queue_wait=wait,
        )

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
        self._used_blocks -= self._blocks.pop(key, 0)
        if from_policy:
            self.policy.remove(key)
        self._protected_until.pop(key, None)
        self._reads.pop(key, None)

    def _queued(self, operation, service, issue_at, channel):
        """Service time plus any wait for the medium (``media_queue``)."""
        mode = self.config.media_queue
        if mode == "none" or service <= 0:
            return service, 0.0
        lane = (operation, channel if mode == "per_rank" else None)
        start = max(issue_at, self._busy_until.get(lane, 0.0))
        self._busy_until[lane] = start + service
        wait = start - issue_at
        return wait + service, wait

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
        }
        return profile


SSDTier = OffloadTier
