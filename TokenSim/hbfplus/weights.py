"""Model weights held in HBF instead of HBM (hbf-plus).

HBF papers that find HBF useful put read-mostly weights in flash: H3
(IEEE CAL 2026, doi 10.1109/LCA.2026.3660969) keeps weights in HBF, FLINT
(arXiv 2608.25062) and FlashAccel (arXiv 2607.10186) stream them, and the
cost study "When Is HBF Cost-Effective" (arXiv 2611.11036,
github.com/ryeii/When-Is-HBF-Cost-Effective) keeps cold experts beside HBM.
HBF Sucks? (arXiv 2608.11668, Fig. 12) places weights in the corner where
all three of its conditions hold. This module adds that placement to
TokenSim with two effects, both per worker:

1. Capacity. ``fraction`` of the FFN weights (dense models) or of this rank's
   routed experts (MoE models) leave HBM, so the KV cache gains their bytes.
   Attention, embedding, router and shared-expert weights stay in HBM, and so
   does the KV cache: the worker must still fit them (``check_hbm_fit``).
   For MoE the coldest experts under the routing distribution go first, as
   in the cost study.
2. Time. Each step reads the HBF-resident weights it touches at the HBF read
   bandwidth instead of HBM's. TokenSim's analytical operators are rooflines,
   ``max(bytes / bandwidth, flops / peak)``; this module adds, per affected
   layer, ``max(b / BW_hbf, c) - max(b / (BW_hbm * eta), c)`` where ``b`` is
   the HBF-resident bytes the step touches and ``c`` the compute time on
   them, so compute-bound prefill hides slow reads and memory-bound decode
   pays them. An expert counts once per step however many tokens pick it: it
   is touched with probability ``1 - (1 - k * p_e / copies)^T`` for ``T``
   tokens routed in the EP group, where ``p_e`` is its routing share. With
   ``prefetch`` off, each affected layer also pays one HBF read latency.
   With ``derate``, ``BW_hbf`` is also multiplied by the device's memory
   efficiency ``eta``, as HBM's is, since the same kernels read both.

With ``share_stacks``, the weights also share the KV tier's stacks: they take
its capacity and its read lane (TokenSim/hbfplus/shared_stacks.py).

Configure it per worker group in the cluster JSON. ``read_bandwidth_bytes_per_s``
is per GPU (stacks per GPU times the per-stack rate)::

    "hbf_weights": {"fraction": 0.5, "read_bandwidth_bytes_per_s": 1.048e12,
                    "read_latency_us": 4.0, "prefetch": true,
                    "derate": true, "share_stacks": true}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from TokenSim.errors import ConfigurationError
from TokenSim.hardware.device.dtypes import dtype_bytes
from TokenSim.latency.base import LatencyBackend, query_tokens

# The KV cache left in HBM must hold at least this many tokens per worker.
MIN_KV_TOKENS = 8192


@dataclass(frozen=True)
class HBFWeightPlacement:
    fraction: float
    read_bandwidth_bytes_per_s: float
    read_latency_us: float = 4.0
    prefetch: bool = True
    # Derate the HBF read rate by the device's memory efficiency, as HBM's.
    derate: bool = False
    # The weights live in the KV tier's stacks (TokenSim/hbfplus/shared_stacks.py).
    share_stacks: bool = False

    @classmethod
    def from_value(cls, value: dict[str, Any] | None) -> "HBFWeightPlacement | None":
        if not value:
            return None
        unknown = set(value) - {
            "fraction",
            "read_bandwidth_bytes_per_s",
            "read_latency_us",
            "prefetch",
            "derate",
            "share_stacks",
        }
        if unknown:
            raise ConfigurationError(f"unknown hbf_weights options {sorted(unknown)}")
        placement = cls(**value)
        if not 0.0 <= placement.fraction <= 1.0:
            raise ConfigurationError("hbf_weights fraction must be in [0, 1]")
        if placement.read_bandwidth_bytes_per_s <= 0:
            raise ConfigurationError("hbf_weights read bandwidth must be positive")
        for name in ("derate", "share_stacks"):
            if not isinstance(getattr(placement, name), bool):
                raise ConfigurationError(f"hbf_weights {name} must be a boolean")
        return placement


@dataclass
class OffloadedWeights:
    """What one worker keeps in HBF."""

    kind: str  # "dense_ffn" or "routed_experts"
    layers: int  # layers on this worker with HBF-resident weights
    bytes_per_unit: float  # bytes per HBF-resident expert (MoE) or FFN (dense)
    params_per_unit: float
    units_per_layer: float  # HBF-resident experts per layer (fraction for dense)
    # MoE only: per HBF-resident expert, its per-token selection probability
    # on this rank, k * p_e / copies.
    unit_probabilities: list[float] = field(default_factory=list)
    # The bytes live in the KV tier's stacks (placement option share_stacks).
    share_stacks: bool = False

    @property
    def bytes_per_layer(self) -> float:
        return self.units_per_layer * self.bytes_per_unit

    @property
    def total_bytes(self) -> float:
        return self.bytes_per_layer * self.layers


def offloaded_weights(cache_config, placement: HBFWeightPlacement) -> OffloadedWeights:
    model = cache_config.model_spec
    weight_bytes = dtype_bytes(model.dtype)
    parallel = cache_config.parallel_config
    expert_placement = cache_config.expert_placement
    if model.is_moe and expert_placement is not None:
        from TokenSim.hbfplus.moe import routing_weights

        layers = len(
            expert_placement.moe_layers_for_pp_rank(cache_config.rank_info.pp_rank)
        )
        local = expert_placement.experts_for_rank(cache_config.rank_info)
        ep = expert_placement.ep_rank_count
        # Without expert parallelism every rank holds a TP shard of each expert.
        shard = 1 if ep > 1 else parallel.tensor_parallel_size
        top_k = model.moe.num_experts_per_tok
        shares = routing_weights(model.moe.routing, model.moe.num_experts, top_k)
        copies: dict[int, int] = {}
        for experts in expert_placement.rank_to_experts.values():
            for expert in experts:
                copies[expert] = copies.get(expert, 0) + 1
        probabilities = sorted(
            min(1.0, top_k * shares[e] / copies.get(e, 1)) for e in local
        )
        count = int(round(placement.fraction * len(local)))
        per_unit = model.expert_params() / shard
        return OffloadedWeights(
            kind="routed_experts",
            layers=layers,
            bytes_per_unit=per_unit * weight_bytes,
            params_per_unit=per_unit,
            units_per_layer=count,
            unit_probabilities=probabilities[:count],  # coldest first
            share_stacks=placement.share_stacks,
        )
    per_unit = model.dense_ffn_params_per_layer() / parallel.tensor_parallel_size
    return OffloadedWeights(
        kind="dense_ffn",
        layers=cache_config.num_layers_per_rank,
        bytes_per_unit=per_unit * weight_bytes,
        params_per_unit=per_unit,
        units_per_layer=placement.fraction,
        share_stacks=placement.share_stacks,
    )


def check_hbm_fit(cache_config) -> None:
    """HBM must still hold the HBM-resident weights and a usable KV cache."""
    kv_tokens = cache_config.num_gpu_blocks * cache_config.block_size
    if kv_tokens < MIN_KV_TOKENS:
        raise ConfigurationError(
            f"after moving weights to HBF, HBM holds {kv_tokens} KV tokens per "
            f"worker; at least {MIN_KV_TOKENS} are required"
        )


class HBFWeightStreamingBackend(LatencyBackend):
    """Wraps a latency backend and adds the cost of reading weights from HBF."""

    _OWN = {
        "base",
        "placement",
        "offloaded",
        "model",
        "hbm_bandwidth",
        "peak",
        "moe_token_multiplier",
        "added_seconds",
        "steps",
        "read_bytes",
        "hbf_bandwidth",
        "lane",
        "lane_wait_seconds",
    }

    def __init__(
        self, base, *, device, model, placement, offloaded, moe_token_multiplier=1
    ):
        self.base = base
        self.placement = placement
        self.offloaded = offloaded
        self.model = model
        efficiency = device.analytical["memory_efficiency"]
        self.hbm_bandwidth = device.memory_bandwidth_bytes_per_s.value * efficiency
        self.hbf_bandwidth = placement.read_bandwidth_bytes_per_s * (
            efficiency if placement.derate else 1.0
        )
        self.peak = device.peak_compute_for(model.dtype).value
        self.moe_token_multiplier = moe_token_multiplier
        self.added_seconds = 0.0
        self.steps = 0
        # Bytes read from HBF-resident weights, for read-disturb wear.
        self.read_bytes = 0.0
        # With share_stacks: the KV tier's read lane (shared_stacks.py), set
        # by the worker once its connector exists, and the time weight reads
        # waited for it.
        self.lane = None
        self.lane_wait_seconds = 0.0

    def __getattr__(self, name):
        # Delegate stats, describe() helpers and MoE counters to the base.
        return getattr(self.base, name)

    def __setattr__(self, name, value):
        # The engine resets counters (e.g. moe_stats) on the backend after
        # warmup; those writes must reach the wrapped backend.
        if name in self._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self.base, name, value)

    def estimate_step_latency(self, requests):
        base = self.base.estimate_step_latency(requests)
        tokens = sum(query_tokens(req) for req in requests)
        extra, read_seconds = self.step_cost(tokens)
        if self.lane is not None and read_seconds > 0.0:
            # The step's weight reads start with its compute and wait for KV
            # I/O already in the tier's read lane.
            wait = self.lane.charge(read_seconds, self.placement.read_latency_us * 1e-6)
            self.lane_wait_seconds += wait
            extra += wait
        self.added_seconds += extra
        self.steps += 1
        return base + extra

    def extra_seconds(self, tokens: int) -> float:
        return self.step_cost(tokens)[0]

    def step_cost(self, tokens: int) -> tuple[float, float]:
        """(seconds added to a step of ``tokens``, seconds of HBF weight reads)."""
        info = self.offloaded
        if tokens <= 0 or info.layers == 0 or info.bytes_per_layer <= 0:
            return 0.0, 0.0
        if info.kind == "routed_experts":
            group_tokens = tokens * self.moe_token_multiplier
            touched = sum(
                1.0 - (1.0 - p) ** group_tokens for p in info.unit_probabilities
            )
            touched_bytes = touched * info.bytes_per_unit
            # Token-expert pairs that land on this rank's HBF-resident experts.
            pairs = group_tokens * sum(info.unit_probabilities)
            flops = 2.0 * pairs * info.params_per_unit
        else:
            touched_bytes = info.bytes_per_layer
            flops = 2.0 * tokens * info.params_per_unit * info.units_per_layer
        compute = flops / self.peak
        self.read_bytes += touched_bytes * info.layers
        read = touched_bytes / self.hbf_bandwidth
        slow = max(read, compute)
        fast = max(touched_bytes / self.hbm_bandwidth, compute)
        extra = max(0.0, slow - fast) * info.layers
        if not self.placement.prefetch:
            extra += info.layers * self.placement.read_latency_us * 1e-6
        return extra, read * info.layers

    def describe(self):
        description = dict(self.base.describe())
        description["hbf_weights"] = {
            "kind": self.offloaded.kind,
            "fraction": self.placement.fraction,
            "hbf_resident_bytes_per_worker": self.offloaded.total_bytes,
            "read_bandwidth_bytes_per_s": self.placement.read_bandwidth_bytes_per_s,
            "effective_read_bandwidth_bytes_per_s": self.hbf_bandwidth,
            "read_latency_us": self.placement.read_latency_us,
            "prefetch": self.placement.prefetch,
            "derate": self.placement.derate,
            "share_stacks": self.placement.share_stacks,
            "kv_tier_reserved_bytes": (
                self.offloaded.total_bytes if self.offloaded.share_stacks else 0.0
            ),
            "added_seconds": self.added_seconds,
            "lane_wait_seconds": self.lane_wait_seconds,
            "steps": self.steps,
            "read_bytes": self.read_bytes,
        }
        return description
