"""The fixed per-step cost: decode steps and capacity under each profile.

``table_step_cost`` sets the main runs' latency model beside the ``practice``
and ``sota`` step-cost profiles (data/step_costs, docs/step-cost.md) and the
``ragged`` control, the main runs' model with the profiles' attention launch
accounting. For
each it gives Qwen3-32B's batch-1 decode step and its fixed part, and how
much halving HBM bandwidth lengthens a step at batches 1 and 64 and 1,024 and
4,096 cached tokens (experiments/step_breakdown.py). From the FIXED cells it
adds each package's SLO capacity relative to 8H+SSD4 under the same profile
and write timing, as a geometric mean over traceA and traceB, and HBF-2's
mean latency over SSD12's on traceA. The main runs' row reads the same
comparisons from E2, E3C, DRAM and E1.
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

from .common import capacity_table, write_table
from .dram_cost import signed
from .package import geometric_mean
from .paper import in_slo_e2e_ratios

EXPERIMENTS = Path(__file__).resolve().parents[1]
TRACES = ("traceA", "traceB")
BATCHES, CONTEXTS = (1, 64), (1024, 4096)
# (label, step_breakdown setting, profile); the main runs have no profile.
PROFILES = (
    ("TokenSim formula", "upstream", None),
    ("Our runs", "opt-in", None),
    ("Ours, one launch", "opt-in", "ragged"),
    ("Practice", "opt-in", "practice"),
    ("SOTA", "opt-in", "sota"),
)
SYSTEMS = ("4H+SSD4", "4H+4F", "8H+4F", "8H+DRAM1T")
MACRO = {
    "TokenSim formula": "TOKENSIM",
    "Our runs": "OURS",
    "Ours, one launch": "RAGGED",
    "Practice": "PRACTICE",
    "SOTA": "SOTA",
}


def step_numbers():
    """Per profile: batch-1 step and fixed part (ms) and half/full step ratios."""
    if str(EXPERIMENTS) not in sys.path:
        sys.path.insert(0, str(EXPERIMENTS))
    import step_breakdown

    hw = step_breakdown.HardwareContext.load(step_breakdown.ROOT / "data")
    found = {}
    for label, setting, profile in PROFILES:
        ratios, first = [], None
        for context in CONTEXTS:
            for batch in BATCHES:
                full, half = (
                    step_breakdown.step_parts(
                        step_breakdown.decode_backend(hw, setting, p, profile),
                        batch,
                        context,
                    )
                    for p in ("full", "half")
                )
                ratios.append(half["total"] / full["total"])
                first = first or full
        found[label] = (first["total"] / 1e3, first["fixed"] / 1e3, ratios)
    return found


def profile_rows(rows, profile):
    """The rows a profile's comparisons read, relabeled as the main runs'."""
    if profile is None:
        return [r for r in rows if r["experiment"] != "FIXED"]
    return [
        dict(r, experiment="FIXED", label="")
        for r in rows
        if r["experiment"] == "FIXED" and r["label"] == profile
    ]


def series_capacities(rows, profile, policy):
    """(system, trace) -> (SLO capacity, censored) for 8H+SSD4 and SYSTEMS."""
    picked = profile_rows(rows, profile)
    if profile is None:
        control = "E2" if policy == "dropin" else "E3C"
        sources = {s: control for s in ("8H+SSD4", *SYSTEMS)}
        sources["8H+DRAM1T"] = "DRAM"
    else:
        sources = {s: "FIXED" for s in ("8H+SSD4", *SYSTEMS)}
    caps = {}
    for system, experiment in sources.items():
        caps.update(
            capacity_table(picked, experiment, [system], policy=policy, traces=TRACES)
        )
    return caps


def base_capacity(rows, profile, policy="dropin"):
    """8H+SSD4's SLO capacity, a geometric mean over traceA and traceB."""
    caps = series_capacities(rows, profile, policy)
    values = [
        caps[("8H+SSD4", t)][0]
        for t in TRACES
        if ("8H+SSD4", t) in caps and not caps[("8H+SSD4", t)][1]
    ]
    return geometric_mean(values) if len(values) == len(TRACES) else None


def capacities(rows, profile, policy):
    """SLO capacity ratios to 8H+SSD4 on traceA and traceB, by system."""
    caps = series_capacities(rows, profile, policy)
    ratios = {}
    for system in SYSTEMS:
        values = [
            caps[(system, t)][0] / caps[("8H+SSD4", t)][0]
            for t in TRACES
            if (system, t) in caps
            and ("8H+SSD4", t) in caps
            and not caps[(system, t)][1]
            and not caps[("8H+SSD4", t)][1]
        ]
        ratios[system] = geometric_mean(values) if len(values) == len(TRACES) else None
    return ratios


def paper_ratio(rows, profile):
    experiment = "E1" if profile is None else "FIXED"
    ratios = in_slo_e2e_ratios(
        profile_rows(rows, profile), experiment, "paper-SSD12", "paper-HBF2", "traceA"
    )
    return statistics.fmean(ratios) if ratios else None


def cell(value, digits=2):
    return "n/a" if value is None else f"{value:.{digits}f}"


def table_step_cost(rows):
    """Write t_step_cost and return the report's macros."""
    steps = step_numbers()
    out, values = [], {}
    for label, _, profile in PROFILES:
        step, fixed, ratios = steps[label]
        has_runs = label != "TokenSim formula"
        drop = capacities(rows, profile, "dropin") if has_runs else {}
        paper = paper_ratio(rows, profile) if has_runs else None
        out.append(
            [
                label,
                f"{step:.1f}",
                f"{fixed:.1f}",
                f"{ratios[0]:.2f}",
                f"{min(ratios):.2f}-{max(ratios):.2f}",
                *(cell(drop.get(s)) for s in SYSTEMS),
                cell(paper),
            ]
        )
        values[label] = (step, fixed, ratios, drop, paper)
        if has_runs:
            values[(label, "async")] = capacities(rows, profile, "async")
            values[(label, "base")] = base_capacity(rows, profile)
    write_table(
        "t_step_cost",
        [
            "Latency model",
            "Step (ms)",
            "Fixed (ms)",
            "Half HBM, batch 1",
            "Half HBM, range",
            *SYSTEMS,
            "HBF-2 / SSD12",
        ],
        out,
        header_tex=[
            r"& \multicolumn{4}{c}{Decode step} & \multicolumn{4}{c}{Capacity"
            r" vs \textsf{8H+SSD4}} & \\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
            r"Model & ms & Fixed & Half & Range & \textsf{4H+SSD4} & \textsf{4H+4F}"
            r" & \textsf{8H+4F} & \textsf{DRAM1T} & HBF-2 \\",
        ],
    )
    return step_cost_numbers(values)


def change(ratio):
    return None if ratio is None else signed(ratio - 1)


# Macro stems of the capacity changes against 8H+SSD4, by system.
CHANGE = {"4H+SSD4": "PKG", "4H+4F": "HBFTWO", "8H+4F": "MEDIA", "8H+DRAM1T": "DRAM"}


def step_cost_numbers(values) -> dict:
    """STEP*, FIXED*, HALF*, and the traceA/traceB capacity changes per profile.

    ``<SYSTEM>AB<PROFILE>`` is a system's capacity change against 8H+SSD4 on
    traceA and traceB with drop-in writes, ``ASYNC<SYSTEM>AB<PROFILE>`` with
    asynchronous writes. ``CAPVSOURS<PROFILE>`` is 8H+SSD4's own drop-in
    capacity over the main runs', a geometric mean over the two traces.
    """
    macros = {}
    for label, stem in MACRO.items():
        step, fixed, ratios, drop, paper = values[label]
        macros[f"STEP{stem}"] = f"{step:.1f}"
        macros[f"FIXED{stem}"] = f"{fixed:.1f}"
        macros[f"HALFONE{stem}"] = f"{ratios[0]:.2f}"
        macros[f"HALF{stem}"] = f"{min(ratios):.2f} to {max(ratios):.2f}"
        found = {f"PAPERRATIO{stem}": None if paper is None else f"{paper:.2f}"}
        base, ours = values.get((label, "base")), values.get(("Our runs", "base"))
        found[f"CAPVSOURS{stem}"] = (
            None if base is None or not ours else f"{base / ours:.2f}"
        )
        later = values.get((label, "async")) or {}
        for system, name in CHANGE.items():
            found[f"{name}AB{stem}"] = change(drop.get(system))
            found[f"ASYNC{name}AB{stem}"] = change(later.get(system))
        # Halving HBM's loss as an unsigned share, for prose.
        loss = drop.get("4H+SSD4")
        found[f"PKGLOSSAB{stem}"] = (
            None if loss is None else f"{round(100 * (1 - loss))}\\%"
        )
        macros.update({k: v for k, v in found.items() if v is not None})
    return macros
