"""Fixed per-step cost profiles: launch, sync and all-reduce time outside HBM traffic.

Flow stage: step latency; a profile overrides the analytical model's parameters and the
topology's all-reduce (data/step_costs/*.yaml, docs/step-cost.md).
"""

from __future__ import annotations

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
    """Map one all-reduce's seconds to what the step pays, or ``None`` without the keys.

    Pays ``exposed * max(call - saving, min(call, floor))``.
    """
    if not any(key in analytical for key in ALLREDUCE_KEYS):
        return None
    saving = float(analytical.get("allreduce_saving_us", 0.0)) * 1e-6
    floor = float(analytical.get("allreduce_floor_us", 0.0)) * 1e-6
    exposed = float(analytical.get("allreduce_exposed_fraction", 1.0))

    def adjust(seconds: float) -> float:
        return exposed * max(seconds - saving, min(seconds, floor))

    return adjust


# attention launches: time saved by one launch per phase per layer
def ragged_attention_saving_us(
    analytical: Mapping[str, float], prefill_shapes: int, decode_shapes: int
) -> float:
    """Launch time per layer saved by one ragged attention kernel per phase.

    Every prefill shape and decode bucket after the first in a phase drops its launch.
    """
    launch = prefix_attention_launch_us(analytical)  # zero with ragged attention off
    # keep one launch per nonempty phase and count the rest as savings per layer
    return launch * (max(0, prefill_shapes - 1) + max(0, decode_shapes - 1))


def prefix_attention_launch_us(analytical: Mapping[str, float]) -> float:
    """The launch a prefix-hit chunk pays once under ``ragged_attention``, else 0.

    TokenSim scales a prefix-hit chunk's latency, launch included, by its work.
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
        """A validated profile from one YAML mapping."""
        profile_id = str(require(raw, "profile_id", "step-cost profile"))
        context = f"step-cost profile {profile_id!r}"
        if raw.get("schema_version", 1) != 1:
            raise ConfigurationError(f"{context}: unsupported schema_version")
        unknown = sorted(set(raw) - TOP_LEVEL_KEYS)
        if unknown:
            raise ConfigurationError(f"{context}: unknown fields {unknown}")
        raw_sources = _raw_sources(raw, context)
        values = raw.get("analytical") or {}
        if not isinstance(values, Mapping):
            raise ConfigurationError(f"{context}: analytical must be a mapping")
        analytical = {
            str(key): _parameter(str(key), value, context)
            for key, value in values.items()
            if key not in META_KEYS
        }
        sources = {str(k): dict(v) for k, v in raw_sources.items()}
        _check_source_id(values.get("source_id"), sources, context)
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

    # device with this profile's analytical roofline parameters
    def apply_device(self, device):
        """``device`` with this profile's analytical parameters.

        Only the GPU roofline model reads the profile's keys, and the ragged
        attention saving assumes its launch charges, so other families refuse.
        """
        # the profile assumes the GPU roofline's launch accounting
        if device.family not in FAMILIES:
            raise ConfigurationError(
                f"step-cost profile {self.profile_id!r} prices the GPU roofline "
                f"model, not device family {device.family!r}"
            )
        # same hardware specs, profile's analytical parameters override
        return replace(
            device,
            analytical={**device.analytical, **self.analytical},
            # record the profile alongside the device's original calibration source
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


def _raw_sources(raw: Mapping[str, Any], context: str) -> Mapping[str, Any]:
    """The ``sources`` block, which must map source ids to mappings."""
    raw_sources = raw.get("sources") or {}
    if not isinstance(raw_sources, Mapping) or not all(
        isinstance(v, Mapping) for v in raw_sources.values()
    ):
        raise ConfigurationError(f"{context}: sources must map ids to mappings")
    return raw_sources


def _check_source_id(source_id: Any, sources: Mapping[str, Any], context: str) -> None:
    """The ``analytical.source_id``, when given, must be declared in ``sources``."""
    if source_id is not None and str(source_id) not in sources:
        raise ConfigurationError(
            f"{context}: analytical.source_id {source_id!r} is not declared in sources"
        )


def _parameter(key: str, value: Any, context: str) -> float:
    """One analytical value: a known key, numeric, non-negative and in range."""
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
