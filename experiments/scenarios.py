"""Device parameter scenarios for one HBF stack, read from scenarios.csv.

    python experiments/scenarios.py    # the table, and what each set delivers

scenarios.csv holds one row per per-stack parameter and one column per
parameter set, in the row's ``unit``: ``base`` (the experiments' default
stack, preset ``hbfsim_mbzuai``), ``min`` and ``max`` (each parameter's range
in the sources) and whole sets such as ``optimistic`` and ``pessimistic``.
``column`` turns a set into the per-stack override dictionary, in the
plugin's keys and units, that ``systems.hbf(hbm, stacks, preset,
**overrides)`` takes. Capacity (512 GiB), page size (4 KiB), dies and erase
time (2 ms) stay at the preset in every set, so the table leaves them out.

A stack delivers, in each direction, the smallest of its array rate, its
package link and the rate its power budget sustains, (power_budget_w -
idle_power_w) / (energy per bit x 8 bits), and the experiments' command
credits add a fourth bound that no set reaches (tokensim_hbf.backend).

* A whole set describes one device, so it must deliver the rates it states.
  ``whole_set`` raises ScenarioError when a bound would cap a stated rate,
  in either direction, instead of letting the simulator lower it silently.
* A stress set (STRESS_SETS, the ``max`` column) puts every parameter at
  its largest value in the sources, which no single device states together.
  ``whole_set`` passes it as written, the bounds set what it delivers, and
  ``delivered`` and each cell's offload profile record that rate, as for a
  tornado setting.
* A tornado setting changes one parameter and keeps the rest at base.
  Power budget and energy per bit act on the simulation only through the
  power bound, so their settings may lower a delivered rate on purpose.
  Every Setting records what the stack delivers and which bound binds.

Planes follow the program rate and program time (``systems._planes_for``).
Reads do not book planes, so the read rate needs no plane count.
"""

from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = Path(__file__).with_name("scenarios.csv")
PRESET = "hbfsim_mbzuai"
GB = 1e9
REQUIRED = ("base", "min", "max")
# Sets of range ends rather than devices: they run with the rates the bounds
# leave them instead of raising (whole_set).
STRESS_SETS = ("max",)
ENDS = ("min", "max")  # the tornado's two settings per parameter
DIRECTIONS = ("read", "write")


@dataclass(frozen=True)
class Parameter:
    unit: str  # the unit of the table's values
    keys: tuple[str, ...]  # the plugin keys the value sets
    scale: float  # table unit to the plugin's unit
    better: int  # +1 when a larger value favours HBF, -1 when a smaller one does


PARAMETERS = {
    "read_latency_us": Parameter("us", ("read_latency_us",), 1.0, -1),
    "write_latency_us": Parameter("us", ("write_latency_us",), 1.0, -1),
    "read_bandwidth": Parameter(
        "GB/s",
        ("seq_read_bandwidth_bytes_per_s", "random_4k_read_bandwidth_bytes_per_s"),
        GB,
        +1,
    ),
    "write_bandwidth": Parameter(
        "GB/s",
        ("seq_write_bandwidth_bytes_per_s", "random_4k_write_bandwidth_bytes_per_s"),
        GB,
        +1,
    ),
    "pe_cycles": Parameter("P/E cycles", ("pe_cycles",), 1.0, +1),
    "read_energy_pj_per_bit": Parameter("pJ/bit", ("read_energy_pj_per_bit",), 1.0, -1),
    "write_energy_pj_per_bit": Parameter(
        "pJ/bit", ("write_energy_pj_per_bit",), 1.0, -1
    ),
    "power_budget_w": Parameter("W", ("power_budget_w",), 1.0, +1),
    "link_bandwidth": Parameter("GB/s", ("link_bandwidth_bytes_per_s",), GB, +1),
}


class ScenarioError(ValueError):
    """A scenario table or set that the experiments cannot use as written."""


@dataclass(frozen=True)
class Row:
    unit: str
    values: dict  # set name -> value in ``unit``
    source: str


@dataclass(frozen=True)
class Setting:
    """One tornado setting: base with one parameter at its min or its max."""

    name: str  # "<parameter>-<min|max>"
    parameter: str
    end: str
    value: float  # in the table's unit
    overrides: dict  # per-stack plugin keys, every parameter
    bounds: dict  # delivered(overrides)


def load(path: Path = TABLE) -> dict[str, Row]:
    """The table as {parameter: Row}, with units, values and ranges checked."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [field.strip() for field in next(reader)]
        lines = list(reader)
    if header[:2] != ["parameter", "unit"] or header[-1] != "source":
        raise ScenarioError(
            f"{path.name}: the header must be parameter, unit, the sets, source"
        )
    sets = header[2:-1]
    missing = [name for name in REQUIRED if name not in sets]
    if missing or len(set(sets)) != len(sets):
        raise ScenarioError(
            f"{path.name}: sets {sets} must be distinct and include {REQUIRED}"
        )
    table = {}
    for number, line in enumerate(lines, start=2):
        if not any(field.strip() for field in line):
            continue
        if len(line) != len(header):
            raise ScenarioError(
                f"{path.name} line {number}: {len(line)} fields, expected {len(header)}"
            )
        name, unit, *texts, source = (field.strip() for field in line)
        table[name] = _row(name, unit, dict(zip(sets, texts)), source, table)
    absent = [name for name in PARAMETERS if name not in table]
    if absent:
        raise ScenarioError(f"{path.name}: no row for {absent}")
    return table


def _row(name: str, unit: str, texts: dict, source: str, table: dict) -> Row:
    if name not in PARAMETERS:
        raise ScenarioError(
            f"unknown parameter {name!r}; expected one of {list(PARAMETERS)}"
        )
    if name in table:
        raise ScenarioError(f"parameter {name!r} appears twice")
    if unit != PARAMETERS[name].unit:
        raise ScenarioError(
            f"{name}: unit {unit!r}, expected {PARAMETERS[name].unit!r}"
        )
    if not source:
        raise ScenarioError(f"{name}: the source is empty")
    values = {}
    for column, text in texts.items():
        try:
            value = float(text)
        except ValueError:
            raise ScenarioError(f"{name} {column}: {text!r} is not a number") from None
        if not math.isfinite(value) or value <= 0:
            raise ScenarioError(f"{name} {column}: {text!r} must be positive")
        values[column] = value
    low, high = values["min"], values["max"]
    for column, value in values.items():
        if not low <= value <= high:
            raise ScenarioError(
                f"{name} {column}: {value:g} {unit} lies outside min {low:g} to max {high:g}"
            )
    return Row(unit, values, source)


def set_names(table: dict[str, Row]) -> list[str]:
    """The table's sets in column order."""
    return list(next(iter(table.values())).values)


def per_stack(values: dict[str, float]) -> dict:
    """Plugin keys and units for {parameter: value in the table's unit}."""
    overrides = {}
    for name, value in values.items():
        parameter = PARAMETERS[name]
        for key in parameter.keys:
            overrides[key] = value * parameter.scale
    return overrides


def column(name: str, table: dict[str, Row] | None = None) -> dict:
    """One set as per-stack overrides, without the coupling check."""
    table = table or load()
    if name not in set_names(table):
        raise ScenarioError(f"unknown set {name!r}; expected one of {set_names(table)}")
    return per_stack({p: row.values[name] for p, row in table.items()})


def delivered(overrides: dict) -> dict:
    """Per direction: every bound of one stack, the binding one and the rate it delivers.

    The rates come from the plugin itself (HBFConfig's bandwidth bounds) with
    the experiments' device options, so they are what a run's offload
    profile reports for the same stack.
    """
    from systems import device_tier_options, hbf
    from tokensim_hbf.backend import HBFBackend

    system = hbf(1, 1, PRESET, **overrides)
    options = {"preset": PRESET, "stacks": 1, **system.tier_overrides}
    config = HBFBackend({**options, **device_tier_options(system)}).config
    result = {}
    for direction in DIRECTIONS:
        bounds = dict(config.binding_bounds[direction])
        bounds["delivered"] = getattr(config, f"seq_{direction}_bandwidth_bytes_per_s")
        result[direction] = bounds
    return result


def capped(bounds: dict) -> list[str]:
    """Descriptions of the directions whose delivered rate is below the array rate."""
    problems = []
    for direction in DIRECTIONS:
        bound = bounds[direction]
        if bound["delivered"] < bound["array"]:
            problems.append(
                f"{direction} {bound['array'] / GB:g} GB/s delivers "
                f"{bound['delivered'] / GB:.4g} GB/s ({bound['binding']} bound)"
            )
    return problems


def whole_set(name: str, table: dict[str, Row] | None = None) -> dict:
    """One whole set as per-stack overrides; ScenarioError if a bound caps a stated rate.

    A stress set (STRESS_SETS) is returned as written, whatever it delivers.
    """
    overrides = column(name, table)
    if name in STRESS_SETS:
        return overrides
    problems = capped(delivered(overrides))
    if problems:
        raise ScenarioError(
            f"set {name!r} does not deliver its stated rates: {'; '.join(problems)}. "
            "Raise power_budget_w or link_bandwidth, lower the energy per bit, "
            "or state the rate the set delivers."
        )
    return overrides


def tornado(table: dict[str, Row] | None = None) -> list[Setting]:
    """Each parameter at its min and its max with the rest at base, skipping ends equal to base."""
    table = table or load()
    base = {p: row.values["base"] for p, row in table.items()}
    settings = []
    for parameter, row in table.items():
        for end in ENDS:
            value = row.values[end]
            if value == row.values["base"]:
                continue
            overrides = per_stack({**base, parameter: value})
            settings.append(
                Setting(
                    f"{parameter}-{end}",
                    parameter,
                    end,
                    value,
                    overrides,
                    delivered(overrides),
                )
            )
    return settings


def _heading(name: str) -> str:
    return name.capitalize() + (" (stress)" if name in STRESS_SETS else "")


def _number(value: float) -> str:
    return f"{int(value):,}" if float(value).is_integer() else f"{value:,}"


def markdown(table: dict[str, Row]) -> str:
    """The table as Markdown, for docs/hbf-plus.md."""
    sets = set_names(table)
    lines = [
        "| Parameter | Unit | " + " | ".join(map(_heading, sets)) + " |",
        "|---|---|" + "---:|" * len(sets),
    ]
    for name, row in table.items():
        values = " | ".join(_number(row.values[s]) for s in sets)
        lines.append(f"| `{name}` | {row.unit} | {values} |")
    return "\n".join(lines)


def _rates(label: str, overrides: dict, bounds: dict) -> str:
    planes = overrides.get("planes", "preset")
    parts = [f"{label:32s}"]
    for direction in DIRECTIONS:
        bound = bounds[direction]
        parts.append(
            f"{direction} {bound['array'] / GB:7.1f} -> {bound['delivered'] / GB:7.1f} GB/s"
            f" ({bound['binding']:5s})"
        )
    return "  ".join(parts) + f"  planes {planes}"


def main() -> None:
    from systems import hbf

    def planes(overrides):
        return hbf(1, 1, PRESET, **overrides).tier_overrides

    table = load()
    print(markdown(table))
    print("\nWhole sets: stated -> delivered per stack (binding bound)")
    for name in set_names(table):
        overrides = column(name, table)
        bounds = delivered(overrides)
        line = _rates(name, planes(overrides), bounds)
        if name in STRESS_SETS:
            line += "  stress set, runs as delivered" if capped(bounds) else ""
        elif capped(bounds):
            line += "  capped, so whole_set raises"
        print(line)
    print("\nTornado settings: stated -> delivered per stack (binding bound)")
    for setting in tornado(table):
        line = _rates(setting.name, planes(setting.overrides), setting.bounds)
        print(line + ("  capped" if capped(setting.bounds) else ""))


if __name__ == "__main__":
    for path in (ROOT / "experiments", ROOT / "examples/storage/hbf"):
        sys.path.insert(0, str(path))
    main()
