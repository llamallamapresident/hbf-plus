"""Request-level runs under the fixed per-step cost profiles (data/step_costs).

The fixed part of a decode step (kernel launches, synchronization and
all-reduces) sets how much halving HBM bandwidth slows a step, so FIXED reruns
the comparisons that depend on it under the ``practice`` and ``sota``
profiles of TokenSim/hbfplus/step_cost.py (docs/step-cost.md):

* PKG: the package controls 8H+SSD4, 4H+SSD4, 4H+4F and 8H+4F, and host DRAM
  in place of the SSDs (8H+DRAM1T), with drop-in and asynchronous saves on
  traceA and traceB. Faster steps raise capacity, so the load grids reach
  higher than E2's.
* PAPER: HBF Sucks?'s HBF-2 and SSD12 on traceA over E1's grid.

The cells without a profile, the main runs' latency model, are E2's, E3C's,
DRAM's and E1's. A cell's label names its profile.
"""

from __future__ import annotations

from cells import cell
from systems import DEFAULT, PAPER, dram

PROFILES = ("practice", "sota")
TRACES = ("traceA", "traceB")
# The main runs sustain 1.3x to 1.85x of these traces' native rates. Practice
# steps are about 15% shorter and sota steps about half as long, so the
# coarse grids (0.5 apart) start below and end above that range shifted up.
LOADS = {
    "practice": (1.25, 1.75, 2.25, 2.75),
    "sota": (1.5, 2.0, 2.5, 3.0, 3.5),
}
# (profile, system, policy, trace) -> extra loads. traceA ran first, so each
# of its series adds the midpoint of the two coarse loads around its 95% SLO
# crossing. traceB ran in one pass, so DENSE_TRACES take every midpoint.
REFINE: dict = {
    ("practice", "4H+4F", "async", "traceA"): (2.0,),
    ("practice", "4H+4F", "dropin", "traceA"): (2.0,),
    ("practice", "4H+SSD4", "async", "traceA"): (2.0,),
    ("practice", "4H+SSD4", "dropin", "traceA"): (1.5,),
    ("practice", "8H+4F", "async", "traceA"): (2.5,),
    ("practice", "8H+4F", "dropin", "traceA"): (2.5,),
    ("practice", "8H+DRAM1T", "async", "traceA"): (2.5,),
    ("practice", "8H+DRAM1T", "dropin", "traceA"): (2.5,),
    ("practice", "8H+SSD4", "async", "traceA"): (2.5,),
    ("practice", "8H+SSD4", "dropin", "traceA"): (2.0,),
    ("sota", "4H+4F", "async", "traceA"): (2.25,),
    ("sota", "4H+4F", "dropin", "traceA"): (2.25,),
    ("sota", "4H+SSD4", "async", "traceA"): (2.25,),
    ("sota", "4H+SSD4", "dropin", "traceA"): (2.25,),
    ("sota", "8H+4F", "async", "traceA"): (3.25,),
    ("sota", "8H+4F", "dropin", "traceA"): (3.25,),
    ("sota", "8H+DRAM1T", "async", "traceA"): (2.75,),
    ("sota", "8H+DRAM1T", "dropin", "traceA"): (2.75,),
    ("sota", "8H+SSD4", "async", "traceA"): (3.25,),
    ("sota", "8H+SSD4", "dropin", "traceA"): (2.75,),
}
DENSE_TRACES = ("traceB",)
# E1's traceA loads at which both paper systems sustain the main runs' SLO.
PAPER_LOADS = (0.5, 1.0, 1.25)


def fixed_systems():
    """The package controls and host DRAM in place of the SSDs."""
    names = ("8H+SSD4", "4H+SSD4", "4H+4F", "8H+4F")
    return [DEFAULT[name] for name in names] + [dram(8, 1)]


def profile_args(profile: str) -> list[str]:
    return ["--step_cost_profile", profile]


def midpoints(loads) -> tuple[float, ...]:
    """The loads halfway between neighbors of a coarse grid."""
    return tuple(round((a + b) / 2, 3) for a, b in zip(loads, loads[1:]))


def series_loads(profile: str, system: str, policy: str, trace: str) -> list[float]:
    """The coarse grid plus REFINE's loads, or every midpoint on DENSE_TRACES."""
    grid = LOADS[profile]
    extra = REFINE.get((profile, system, policy, trace), ())
    if trace in DENSE_TRACES:
        extra = (*extra, *midpoints(grid))
    return sorted({*grid, *extra})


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
        for load in series_loads(profile, system.name, policy, trace)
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
