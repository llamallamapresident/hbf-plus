"""Fixed per-step cost profiles: what a step pays outside HBM traffic (hbf-plus).

A decode step's time has a part that scales with HBM bandwidth (the bytes of
weights, KV and activations) and a fixed part that does not: the launch, ramp
and drain of each kernel, synchronization between dependent operators, and
tensor-parallel all-reduces. The fixed part depends on how the serving engine
runs its kernels, and it sets how much halving HBM bandwidth slows a step. A
profile describes one way of running the kernels as parameters of the
analytical latency model. ``data/step_costs/*.yaml`` holds the profiles with
their sources, and docs/step-cost.md explains each value.

A profile has two parts:

* ``analytical``: overrides of the device's ``analytical`` parameters. Besides
  the existing keys, the GPU roofline model
  (``operator_data/analytical/gpu.py``) reads ``gemm_launch_us`` and
  ``attention_launch_us`` (the fixed time of one GEMM or attention kernel),
  ``elementwise_launch_us`` (one elementwise kernel), ``<operator>_launch_us``
  (one elementwise operator, 0 when fusion removes its kernel; its bytes still
  count) and ``attention_memory_efficiency``. Three keys change the
  tensor-parallel all-reduces of the step composition
  (``latency/operator_table/composition.py``): ``allreduce_saving_us`` (time
  each call saves, as kernels without barriers do), ``allreduce_floor_us``
  (the shortest a call can take after the saving) and
  ``allreduce_exposed_fraction`` (the share of each call no compute hides).
  ``ragged_attention`` (0 or 1) runs each phase's attention as one kernel,
  so the operator backend (``latency/operator_table/backend.py``) charges one
  launch per phase where TokenSim charges one per prefill shape and per
  decode context bucket. It also keeps a prefix-hit chunk's launch out of the
  work ratio that ``latency/operator_table/queries.py`` scales its attention
  by, so a chunk pays one launch whatever the length of its cached prefix.
* ``allreduce``: all-reduce pricing that replaces the topology's, with the
  fields of a topology's ``allreduce`` block (``table``, ``link``,
  ``algorithm``, ``launch_us``).

Profiles apply only to the analytical latency backend, because measured
tables already contain an engine's own kernels. A run without a profile keeps
the device's and topology's values.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping

from TokenSim.errors import ConfigurationError
from TokenSim.hardware._yaml import load_yaml_mapping, require
from TokenSim.hardware.device.spec import DEFAULT_ANALYTICAL_PARAMETERS
from TokenSim.hardware.topology import AllReduceOverride

ALLREDUCE_KEYS = (
    "allreduce_saving_us",
    "allreduce_floor_us",
    "allreduce_exposed_fraction",
)
FLAG_KEYS = frozenset({"ragged_attention"})
FRACTION_KEYS = frozenset(
    {
        "memory_efficiency",
        "attention_memory_efficiency",
        "elementwise_memory_efficiency",
        "gemm_mfu",
        "attention_mfu",
        "moe_mfu",
        "allreduce_exposed_fraction",
    }
)
# The elementwise operators the step composition prices, and the per-table
# and per-operator launch keys the GPU roofline model reads.
ELEMENTWISE_OPS = ("rmsnorm", "residual_add", "rope", "swiglu")
LAUNCH_KEYS = frozenset(
    {"gemm_launch_us", "attention_launch_us", "elementwise_launch_us"}
    | {f"{op}_launch_us" for op in ELEMENTWISE_OPS}
)
PROFILE_KEYS = (
    frozenset(DEFAULT_ANALYTICAL_PARAMETERS["nvidia_gpu"])
    | FRACTION_KEYS
    | frozenset(ALLREDUCE_KEYS)
    | FLAG_KEYS
    | LAUNCH_KEYS
)
# Keys of the ``analytical`` block that give provenance, as in device files.
META_KEYS = ("source_id", "grade", "notes")
TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "profile_id",
        "description",
        "sources",
        "analytical",
        "allreduce",
    }
)
# Families whose analytical model is the GPU roofline that reads these keys.
FAMILIES = ("nvidia_gpu", "generic")


def step_cost_allreduce(
    analytical: Mapping[str, float],
) -> Callable[[float], float] | None:
    """The adjustment a profile makes to one all-reduce, or ``None`` without one.

    The callable maps the seconds one tensor-parallel all-reduce takes to the
    seconds the step pays for it: the call less ``allreduce_saving_us``, but
    no less than ``allreduce_floor_us`` (or the call itself if shorter), times
    ``allreduce_exposed_fraction``.
    """
    if not any(key in analytical for key in ALLREDUCE_KEYS):
        return None
    saving = float(analytical.get("allreduce_saving_us", 0.0)) * 1e-6
    floor = float(analytical.get("allreduce_floor_us", 0.0)) * 1e-6
    exposed = float(analytical.get("allreduce_exposed_fraction", 1.0))

    def adjust(seconds: float) -> float:
        return exposed * max(seconds - saving, min(seconds, floor))

    return adjust


def ragged_attention_saving_us(
    analytical: Mapping[str, float], prefill_shapes: int, decode_shapes: int
) -> float:
    """Launch time per layer that one ragged attention kernel per phase saves.

    TokenSim prices attention once per prefill shape and once per decode
    context bucket, each with its own launch. With ``ragged_attention`` set,
    each phase runs one kernel, as FlashInfer's and FlashAttention's
    variable-length kernels do, so every shape after the first in a phase
    drops its launch. Without the key the saving is 0.
    """
    launch = prefix_attention_launch_us(analytical)
    return launch * (max(0, prefill_shapes - 1) + max(0, decode_shapes - 1))


def prefix_attention_launch_us(analytical: Mapping[str, float]) -> float:
    """The launch a prefix-hit prefill chunk's attention pays once.

    TokenSim prices a chunk that attends to a cached prefix as the analytical
    latency at ``kv_len == q_len`` times the ratio of their work, so the
    launch grows with the prefix: a 512-token chunk on a 30,000-token prefix
    pays it about 116 times per layer. One ragged kernel launches once, so
    with ``ragged_attention`` set only the rest of the latency scales. Without
    the key it is 0, which keeps TokenSim's scaling.
    """
    if not analytical.get("ragged_attention"):
        return 0.0
    return float(
        analytical.get("attention_launch_us", analytical.get("kernel_launch_us", 4.0))
    )


@dataclass(frozen=True)
class StepCostProfile:
    """One way an engine runs a step's kernels, as analytical-model parameters."""

    profile_id: str
    description: str
    analytical: Mapping[str, float]
    allreduce: AllReduceOverride | None = None
    sources: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "StepCostProfile":
        profile_id = str(require(raw, "profile_id", "step-cost profile"))
        context = f"step-cost profile {profile_id!r}"
        if raw.get("schema_version", 1) != 1:
            raise ConfigurationError(f"{context}: unsupported schema_version")
        unknown = sorted(set(raw) - TOP_LEVEL_KEYS)
        if unknown:
            raise ConfigurationError(f"{context}: unknown fields {unknown}")
        raw_sources = raw.get("sources") or {}
        if not isinstance(raw_sources, Mapping) or not all(
            isinstance(v, Mapping) for v in raw_sources.values()
        ):
            raise ConfigurationError(f"{context}: sources must map ids to mappings")
        values = raw.get("analytical") or {}
        if not isinstance(values, Mapping):
            raise ConfigurationError(f"{context}: analytical must be a mapping")
        analytical = {
            str(key): _parameter(str(key), value, context)
            for key, value in values.items()
            if key not in META_KEYS
        }
        sources = {str(k): dict(v) for k, v in raw_sources.items()}
        source_id = values.get("source_id")
        if source_id is not None and str(source_id) not in sources:
            raise ConfigurationError(
                f"{context}: analytical.source_id {source_id!r} is not declared in sources"
            )
        allreduce = raw.get("allreduce")
        return cls(
            profile_id=profile_id,
            description=str(raw.get("description", "")),
            analytical=analytical,
            allreduce=(
                AllReduceOverride.from_mapping(allreduce, context)
                if allreduce is not None
                else None
            ),
            sources=sources,
        )

    def apply_device(self, device):
        """``device`` with this profile's analytical parameters.

        Only the GPU roofline model reads the profile's keys, and the ragged
        attention saving assumes its launch charges, so other families refuse.
        """
        if device.family not in FAMILIES:
            raise ConfigurationError(
                f"step-cost profile {self.profile_id!r} prices the GPU roofline "
                f"model, not device family {device.family!r}"
            )
        return replace(
            device,
            analytical={**device.analytical, **self.analytical},
            analytical_source_id=(
                f"{device.analytical_source_id}+step_cost:{self.profile_id}"
            ),
        )

    def apply_placement(self, placement):
        """``placement`` whose topology prices all-reduces as this profile does."""
        if self.allreduce is None:
            return placement
        topology = replace(placement.topology, allreduce=self.allreduce)
        return replace(placement, topology=topology)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "analytical": dict(self.analytical),
            "allreduce": self.allreduce.to_dict() if self.allreduce else None,
        }


def _parameter(key: str, value: Any, context: str) -> float:
    if key not in PROFILE_KEYS:
        raise ConfigurationError(f"{context}: unknown analytical parameter {key!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{context}: {key} must be numeric") from exc
    if number < 0:
        raise ConfigurationError(f"{context}: {key} must be non-negative")
    if key in FRACTION_KEYS and not 0 < number <= 1:
        raise ConfigurationError(f"{context}: {key} must be in (0, 1]")
    if key in FLAG_KEYS and number not in (0.0, 1.0):
        raise ConfigurationError(f"{context}: {key} must be 0 or 1")
    return number


def load_step_costs(directory: str | Path) -> dict[str, StepCostProfile]:
    """Every profile in ``directory``, by id; empty if the directory is absent."""
    directory = Path(directory)
    if not directory.is_dir():
        return {}
    profiles: dict[str, StepCostProfile] = {}
    for path in sorted(directory.glob("*.yaml")):
        profile = StepCostProfile.from_mapping(load_yaml_mapping(path))
        if profile.profile_id in profiles:
            raise ConfigurationError(
                f"step-cost profile {profile.profile_id!r} is defined twice"
            )
        profiles[profile.profile_id] = profile
    return profiles
