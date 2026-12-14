"""Request-level runs under the fixed per-step cost profiles (data/step_costs).

The fixed part of a decode step (kernel launches, synchronization and
all-reduces) sets how much halving HBM bandwidth slows a step, so FIXED reruns
the comparisons that depend on it under the ``practice`` and ``sota``
profiles of TokenSim/hbfplus/step_cost.py (docs/step-cost.md), and under the
``ragged`` control, which keeps the main runs' model and changes only how
attention launches are counted, as the other two profiles also do:

* PKG: the package controls 8H+SSD4, 4H+SSD4, 4H+4F and 8H+4F, and host DRAM
  in place of the SSDs (8H+DRAM1T), with drop-in and asynchronous saves on
  traceA and traceB.
* PAPER: HBF Sucks?'s HBF-2 and SSD12 on traceA over E1's grid.

The cells without a profile, the main runs' latency model, are E2's, E3C's,
DRAM's and E1's. A cell's label names its profile.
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
    "ragged": grid(1.0, 2.75),
    "practice": grid(1.25, 3.25),
    "sota": grid(1.5, 4.0),
}
# E1's traceA loads at which both paper systems sustain the main runs' SLO.
PAPER_LOADS = (0.5, 1.0, 1.25)


def fixed_systems():
    """The package controls and host DRAM in place of the SSDs."""
    names = ("8H+SSD4", "4H+SSD4", "4H+4F", "8H+4F")
    return [DEFAULT[name] for name in names] + [dram(8, 1)]


def profile_args(profile: str) -> list[str]:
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
