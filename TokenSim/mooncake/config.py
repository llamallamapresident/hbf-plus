from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from numbers import Integral, Real
import math

from TokenSim.config.validation import boolean
from TokenSim.errors import ConfigurationError
from TokenSim.storage import BackendSpec, StorageBackendFactory
from TokenSim.storage.ssd import validate_plugin_selection
from TokenSim.hbfplus.eviction import EVICTION_POLICIES
from TokenSim.hbfplus.admission import ADMISSION_RULES


SUPPORTED_CONNECTORS = {
    "MooncakeConnector",
    "MooncakeStoreConnector",
    "MultiConnector",
}
SUPPORTED_MODES = {"embedded", "standalone-store"}
SUPPORTED_PROTOCOLS = {"tcp", "rdma", "nvlink", "nvmeof"}
SUPPORTED_ADMISSION_POLICIES = {"always", "never"}
SUPPORTED_EVICTION_POLICIES = set(EVICTION_POLICIES) | {"none"}
# hbf-plus options (TokenSim/hbfplus, docs/hbf-plus.md)
SUPPORTED_OFFLOAD_ADMISSION_POLICIES = set(ADMISSION_RULES)
SUPPORTED_WRITE_POLICIES = {"write_through", "write_back"}
SUPPORTED_MEDIA_QUEUES = {"none", "shared", "per_rank"}
SUPPORTED_SAVE_POLICIES = {"mooncake", "every_step", "once"}
SUPPORTED_OFFLOAD_PATHS = {"store", "local", "package"}
SUPPORTED_MEDIA_RW = {"split", "shared", "read_priority", "plane"}
SUPPORTED_GC_MODES = {"none", "drop", "copy"}
SUPPORTED_GC_UNITS = {"stripe", "block"}

_GB = 1 << 30


@dataclass
class MooncakeConfig:
    master_server_address: str = "default"
    tenant_id: str = "default"
    cache_prefix: str = ""
    cache_layout: str = "uniform"
    mode: str = "embedded"
    protocol: str = "rdma"
    global_segment_size: int = 8 * _GB
    local_buffer_size: int = 1 * _GB
    offload: BackendSpec | dict[str, Any] | None = None
    enable_offload: bool = False
    offload_tier: str = "ssd"
    ssd_capacity_bytes: int = 0
    ssd_read_bandwidth_bytes_per_s: float = 7 * _GB
    ssd_write_bandwidth_bytes_per_s: float = 3 * _GB
    ssd_read_latency_us: float = 100.0
    ssd_write_latency_us: float = 200.0
    replica_num: int = 1
    admission_policy: str = "always"
    eviction_policy: str = "lru"
    # "every_step" re-saves a request's prompt blocks on every scheduled step
    # (historical behavior); "once" saves each request a single time.
    save_policy: str = "mooncake"
    load_async: bool = False
    transfer_overlap: bool = False
    num_nics: int = 1
    parallel_paths: int = 1
    fixed_latency_us: float | None = None
    bandwidth_bytes_per_s: float | None = None
    memory_capacity_blocks: int | None = None
    ssd_capacity_blocks: int | None = None
    preferred_segment: str | None = None
    group_id: int = 0
    pcp_rank: int = 0
    dcp_rank: int = 0
    # Aggregate host memory available to the store and staging pools.
    host_available_bytes: int | None = None
    transfer_utilization: float = 1.0
    protocol_bandwidth_bytes_per_s: dict[str, float] = field(default_factory=dict)
    protocol_latency_us: dict[str, float] = field(default_factory=dict)
    # hbf-plus: swappable policies for the offload (flash) tier and the
    # GPU-to-store write path. Defaults reproduce TokenSim's behavior.
    offload_eviction_policy: str = "lru"
    offload_admission_policy: str = "always"
    offload_admission_threshold: int = 2
    offload_admission_history_factor: float = 4.0
    write_budget_dwpd: float | None = None
    write_budget_burst_s: float = 60.0
    media_queue: str = "none"
    # With media_queue="per_rank" the backend describes ONE channel's devices
    # (for example one GPU's HBF stacks); the tier holds media_channels of them.
    media_channels: int = 1
    # Price each store call's blocks as one batched I/O (see OffloadTier.batch).
    batch_io: bool = False
    write_policy: str = "write_through"
    write_back_min_hits: int = 0
    save_async: bool = False
    # Bytes of asynchronous writes a rank keeps in flight before a step waits
    # (TokenSim/hbfplus/write_buffer.py). None never waits.
    async_write_buffer_bytes: int | None = None
    # hbf-plus device fidelity (docs/hbf-plus.md, "Device model"). Defaults
    # keep TokenSim's timing.
    # Where the offload tier sits: "store" prices every transfer as a
    # cross-node store transfer plus the host link (TokenSim); "local" is a
    # node-local tier behind the host PCIe link; "package" is on-package HBF
    # reached over its own package link.
    offload_path: str = "store"
    package_link_latency_us: float = 0.1
    # Issue a step's loads (and blocking saves) together instead of in turn.
    overlap_loads: bool = False
    # Outstanding I/Os per medium: fixed latency overlaps across this many.
    media_queue_depth: int = 1
    # Reads and programs on one medium: "split" lanes (TokenSim, or an SSD
    # with program suspend), one "shared" FIFO, or "read_priority" where a
    # read still waits for the page program in service (no suspend).
    media_rw: str = "split"
    # Erase-unit reclaim of the flash log: "none" (write amplification 1),
    # "drop" the reclaimed segment's live blocks, or "copy" them (measured WAF).
    gc_mode: str = "none"
    gc_reserve: float = 0.05
    # Flash timing after HBFSim (docs/hbf-plus.md, "Device model"): the
    # erase unit ("stripe": one block on every plane, or "block": one block
    # on each plane of a key-wide group), a reserve in erase blocks per plane
    # that replaces gc_reserve, and a block erase before each block's first
    # program. media_rw="plane" makes reads wait for their planes.
    gc_unit: str = "stripe"
    gc_reserve_blocks: int | None = None
    media_erase: bool = False
    # Read-disturb reclaim: page reads per block before a rewrite (None: off).
    read_reclaim_threshold: float | None = None

    def __post_init__(self) -> None:
        for name in ("master_server_address", "tenant_id", "cache_prefix"):
            value = getattr(self, name)
            if not isinstance(value, str) or (name != "cache_prefix" and not value):
                raise ConfigurationError(
                    f"{name} must be a valid store/namespace string"
                )
        if self.cache_layout not in {"uniform", "grouped"}:
            raise ConfigurationError("cache_layout must be uniform or grouped")
        if self.mode not in SUPPORTED_MODES:
            raise ConfigurationError(
                f"unsupported Mooncake mode {self.mode!r}; expected one of "
                + f"{sorted(SUPPORTED_MODES)}"
            )
        if self.protocol not in SUPPORTED_PROTOCOLS:
            raise ConfigurationError(
                f"unsupported Mooncake protocol {self.protocol!r}; expected one of "
                + f"{sorted(SUPPORTED_PROTOCOLS)}"
            )
        if self.offload_tier != "ssd":
            raise ConfigurationError(
                "legacy offload_tier must be ssd; select plugins with offload.backend"
            )
        if self.offload is not None:
            if not isinstance(self.enable_offload, bool):
                raise ConfigurationError("enable_offload must be a boolean")
            validate_plugin_selection(self)
            self.offload = BackendSpec.from_mapping(self.offload)
            backend = StorageBackendFactory.create(self.offload)
            if backend.capacity_bytes <= 0:
                raise ConfigurationError(
                    "enabled storage backend needs positive capacity_bytes"
                )
            self.enable_offload = True
        if self.admission_policy not in SUPPORTED_ADMISSION_POLICIES:
            raise ConfigurationError(
                "unsupported Mooncake admission_policy "
                + f"{self.admission_policy!r}; expected one of "
                + f"{sorted(SUPPORTED_ADMISSION_POLICIES)}"
            )
        if self.eviction_policy not in SUPPORTED_EVICTION_POLICIES:
            raise ConfigurationError(
                "unsupported Mooncake eviction_policy "
                + f"{self.eviction_policy!r}; expected one of "
                + f"{sorted(SUPPORTED_EVICTION_POLICIES)}"
            )
        _validate_hbfplus_options(self)
        if self.save_policy not in SUPPORTED_SAVE_POLICIES:
            raise ConfigurationError(
                "unsupported Mooncake save_policy "
                + f"{self.save_policy!r}; expected one of "
                + f"{sorted(SUPPORTED_SAVE_POLICIES)}"
            )
        for name in (
            "global_segment_size",
            "local_buffer_size",
            "replica_num",
            "num_nics",
            "parallel_paths",
            "group_id",
            "pcp_rank",
            "dcp_rank",
            "ssd_capacity_bytes",
        ):
            value = getattr(self, name)
            minimum = 1 if name in {"replica_num", "num_nics", "parallel_paths"} else 0
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ConfigurationError(f"{name} must be an integer >= {minimum}")
            setattr(self, name, int(value))
        for name in ("enable_offload", "load_async", "transfer_overlap"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigurationError(f"{name} must be a boolean")
        if self.transfer_overlap and not self.load_async:
            raise ConfigurationError("transfer_overlap requires load_async")
        for name in (
            "ssd_read_bandwidth_bytes_per_s",
            "ssd_write_bandwidth_bytes_per_s",
            "ssd_read_latency_us",
            "ssd_write_latency_us",
        ):
            _finite_number(getattr(self, name), name, positive="bandwidth" in name)
        for name in (
            "memory_capacity_blocks",
            "ssd_capacity_blocks",
            "host_available_bytes",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < (1 if name == "host_available_bytes" else 0)
            ):
                raise ConfigurationError(
                    f"{name} must be an integer with a valid byte/block budget"
                )
        for name in ("fixed_latency_us", "bandwidth_bytes_per_s"):
            value = getattr(self, name)
            if value is not None:
                _finite_number(value, name, positive="bandwidth" in name)
        for name in ("protocol_bandwidth_bytes_per_s", "protocol_latency_us"):
            for protocol, value in getattr(self, name).items():
                if protocol not in SUPPORTED_PROTOCOLS:
                    raise ConfigurationError(f"unknown protocol {protocol!r} in {name}")
                _finite_number(value, name, positive="bandwidth" in name)
        _finite_number(self.transfer_utilization, "transfer_utilization", positive=True)
        if self.transfer_utilization > 1:
            raise ConfigurationError("transfer_utilization must be in (0, 1]")
        if (
            self.enable_offload
            and self.offload is None
            and (
                self.ssd_capacity_blocks == 0
                or self.ssd_capacity_blocks is None
                and self.ssd_capacity_bytes == 0
            )
        ):
            raise ConfigurationError(
                "enabled SSD offload needs a positive SSD capacity"
            )


def parse_mooncake_config(value: dict[str, Any] | None = None) -> MooncakeConfig:
    raw = dict(value or {})
    if raw.get("offload") is not None:
        if (
            any(name.startswith("ssd_") for name in raw)
            or raw.get("offload_tier", "ssd") != "ssd"
        ):
            raise ConfigurationError(
                "offload plugins and legacy SSD options cannot be combined"
            )
        if raw.get("enable_offload") is False:
            raise ConfigurationError(
                "offload selects an enabled backend; remove enable_offload=false"
            )
    _normalize_size(raw, "global_segment_size", "global_segment_size_gb")
    _normalize_size(raw, "local_buffer_size", "local_buffer_size_gb")
    try:
        return MooncakeConfig(**raw)
    except (TypeError, ValueError, OverflowError, AttributeError) as error:
        raise ConfigurationError(f"invalid Mooncake configuration: {error}") from error


def validate_mooncake_connector_config(
    connector_name: str | None,
    extra_config: dict[str, Any] | None,
) -> None:
    if connector_name not in SUPPORTED_CONNECTORS:
        return
    extra_config = dict(extra_config or {})
    if connector_name == "MultiConnector":
        if set(extra_config) - {"connectors"}:
            raise ConfigurationError(
                "MultiConnector options belong to its child connectors"
            )
        children = extra_config.get("connectors", [])
        if not isinstance(children, list):
            raise ConfigurationError("MultiConnector connectors must be a list")
        for child in children:
            if not isinstance(child, dict):
                raise ConfigurationError(
                    "MultiConnector child config must be an object"
                )
            validate_mooncake_connector_config(
                child.get("kv_connector"),
                child.get("kv_connector_extra_config", {}),
            )
        return
    parse_mooncake_config(extra_config)


def _normalize_size(raw: dict[str, Any], bytes_key: str, gb_key: str) -> None:
    if bytes_key in raw:
        if gb_key in raw:
            raise ConfigurationError(f"choose either {bytes_key} or {gb_key}, not both")
        return
    if gb_key in raw:
        value = raw.pop(gb_key)
        _finite_number(value, gb_key)
        raw[bytes_key] = int(value * _GB)


def _validate_hbfplus_options(config) -> None:
    """hbf-plus policy, write-path and device-model options (docs/hbf-plus.md)."""
    _choice(
        config.offload_eviction_policy,
        set(EVICTION_POLICIES),
        "offload_eviction_policy",
    )
    _choice(
        config.offload_admission_policy,
        SUPPORTED_OFFLOAD_ADMISSION_POLICIES,
        "offload_admission_policy",
    )
    _choice(config.write_policy, SUPPORTED_WRITE_POLICIES, "write_policy")
    _choice(config.media_queue, SUPPORTED_MEDIA_QUEUES, "media_queue")
    _count(config.media_channels, "media_channels", minimum=1)
    if config.media_channels > 1 and config.media_queue != "per_rank":
        raise ConfigurationError("media_channels > 1 requires media_queue=per_rank")
    for name in ("offload_admission_threshold", "write_back_min_hits"):
        _count(getattr(config, name), name, minimum=0)
    _finite_number(
        config.offload_admission_history_factor,
        "offload_admission_history_factor",
        positive=True,
    )
    _finite_number(config.write_budget_burst_s, "write_budget_burst_s", positive=True)
    if config.write_budget_dwpd is not None:
        _finite_number(config.write_budget_dwpd, "write_budget_dwpd", positive=True)
    boolean(config.save_async, "save_async")
    if config.async_write_buffer_bytes is not None:
        _count(config.async_write_buffer_bytes, "async_write_buffer_bytes", minimum=0)
        if not config.save_async:
            raise ConfigurationError("async_write_buffer_bytes requires save_async")
    _choice(config.offload_path, SUPPORTED_OFFLOAD_PATHS, "offload_path")
    _choice(config.media_rw, SUPPORTED_MEDIA_RW, "media_rw")
    _choice(config.gc_mode, SUPPORTED_GC_MODES, "gc_mode")
    _finite_number(config.package_link_latency_us, "package_link_latency_us")
    boolean(config.overlap_loads, "overlap_loads")
    _count(config.media_queue_depth, "media_queue_depth", minimum=1)
    if not 0.0 <= float(config.gc_reserve) < 0.5:
        raise ConfigurationError("gc_reserve must lie in [0, 0.5)")
    _validate_flash_timing(config)
    if config.read_reclaim_threshold is not None:
        _finite_number(
            config.read_reclaim_threshold, "read_reclaim_threshold", positive=True
        )
    boolean(config.batch_io, "batch_io")


def _count(value, name, *, minimum):
    """Refuse anything but an integer >= ``minimum`` (0 or 1), bools included."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        kind = "positive" if minimum > 0 else "nonnegative"
        raise ConfigurationError(f"{name} must be a {kind} integer")


def _choice(value, allowed, name):
    """Refuse a value outside ``allowed``."""
    if value not in allowed:
        raise ConfigurationError(
            f"unsupported Mooncake {name} {value!r}; expected one of {sorted(allowed)}"
        )


def _finite_number(value, name, *, positive=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value < 0
        or positive
        and value == 0
    ):
        raise ConfigurationError(
            f"{name} must be finite and {'positive' if positive else 'nonnegative'}"
        )


def _validate_flash_timing(config) -> None:
    """hbf-plus flash timing options (gc_unit, gc_reserve_blocks, media_erase)."""
    _choice(config.gc_unit, SUPPORTED_GC_UNITS, "gc_unit")
    if config.gc_reserve_blocks is not None:
        _count(config.gc_reserve_blocks, "gc_reserve_blocks", minimum=1)
    boolean(config.media_erase, "media_erase")
    planes = config.media_rw == "plane" or config.media_erase
    if planes and config.media_channels > 1:
        raise ConfigurationError("media_rw=plane and media_erase need media_channels=1")
