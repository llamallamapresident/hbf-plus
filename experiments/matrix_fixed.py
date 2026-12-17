"""FIXED: the package comparison and the paper's systems under fixed per-step cost profiles (data/step_costs).
Profiles ``practice`` and ``sota`` and the ``ragged`` control (attention launches only); a cell's label names it.
Cells without a profile are E2's, E3C's, DRAM's and E1's.
"""

from __future__ import annotations

from cells import cell
from systems import DEFAULT, PAPER, dram

PROFILES = ("ragged", "practice", "sota")
TRACES = ("traceA", "traceB")


def grid(low: float, high: float) -> tuple[float, ...]:
    """Loads 0.25 apart from ``low`` to ``high``."""
    return tuple(low + 0.25 * i for i in range(round((high - low) / 0.25) + 1))


# The main runs sustain 1.3x to 1.85x of these traces' native rates. Each grid
# is 0.25 apart, so every 95% SLO crossing is bracketed that finely in one
# pass, and reaches past the capacity its shorter steps should give.
LOADS = {
    "ragged": grid(1.0, 4.0),
    "practice": grid(1.25, 4.25),
    "sota": grid(1.5, 4.0),
}
# E1's traceA loads at which both paper systems sustain the main runs' SLO.
PAPER_LOADS = (0.5, 1.0, 1.25)


def fixed_systems():
    """The package controls and host DRAM in place of the SSDs."""
    names = ("8H+SSD4", "4H+SSD4", "4H+4F", "8H+4F")
    return [DEFAULT[name] for name in names] + [dram(8, 1)]


def profile_args(profile: str) -> list[str]:
    """TokenSim arguments that select a step-cost profile."""
    return ["--step_cost_profile", profile]


def FIXED():
    """The package, DRAM and paper comparisons under each step-cost profile."""
    cells = [
        cell(
            "FIXED",
            system,
            policy,
            trace=trace,
            load=load,
            extra=profile_args(profile),
            label=profile,
        )
        for profile in PROFILES
        for system in fixed_systems()
        for policy in ("dropin", "async")
        for trace in TRACES
        for load in LOADS[profile]
    ]
    cells += [
        cell(
            "FIXED",
            PAPER[name],
            trace="traceA",
            load=load,
            extra=profile_args(profile),
            label=profile,
        )
        for profile in PROFILES
        for name in ("paper-SSD12", "paper-HBF2")
        for load in PAPER_LOADS
    ]
    return cells
