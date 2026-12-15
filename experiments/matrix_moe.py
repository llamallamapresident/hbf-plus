"""MoE experiments (Qwen3-235B-A22B): expert placement and weights held in HBF.

Routing follows a measured expert-popularity profile of Qwen3-30B-A3B, which
also sends each token to 8 of 128 experts (``data/moe_routing/README.md``),
with the expert order whose 8-way load imbalance matches the traces' median.
The analytical operator counts the distinct experts a step touches
(``--moe_expert_count expected``). A small placement comparison repeats the
EPLB arms under Zipf routing with exponent 1, the assumption of earlier runs.
"""

from __future__ import annotations

from pathlib import Path

from cells import cell, renamed
from systems import DEFAULT, hbf, hbf_read_bandwidth_per_gpu

MOE_LOADS = (0.25, 0.5, 0.625, 0.75, 0.875, 1.0)
PROFILE = (
    Path(__file__).resolve().parents[1]
    / "data/moe_routing/qwen3_30b_a3b_swe_rebench.json"
)
EXPECTED = ["--moe_expert_count", "expected"]
ROUTING = [
    "--moe_routing_distribution",
    "empirical",
    "--moe_routing_profile",
    str(PROFILE),
    "--moe_routing_seed",
    "308",
] + EXPECTED
ZIPF = ["--moe_routing_distribution", "zipf", "--moe_zipf_s", "1.0"] + EXPECTED
EPLB = ["--expert_placement_strategy", "eplb", "--eplb_redundant_experts", "8"]


def weights_in_hbf(system, fraction):
    if fraction is None:
        return None
    return {
        "fraction": fraction,
        "read_bandwidth_bytes_per_s": hbf_read_bandwidth_per_gpu(system),
    }


def E6():
    """MoE (Qwen3-235B-A22B): EPLB placement and expert weights held in HBF."""
    cells = []
    for routing, suffix in ((ROUTING, ""), (ZIPF, "-zipf1")):
        for strategy in ("linear", "round_robin", "eplb"):
            placement = (
                EPLB
                if strategy == "eplb"
                else ["--expert_placement_strategy", strategy]
            )
            for load in (0.5, 0.875):
                cells.append(
                    cell(
                        "E6",
                        DEFAULT["8H+SSD4"],
                        model="qwen3-235b",
                        load=load,
                        extra=routing + placement,
                        label=f"place-{strategy}{suffix}",
                    )
                )
    arms = [
        (DEFAULT["8H+SSD4"], None),
        (DEFAULT["4H+SSD4"], None),
        (DEFAULT["4H+4F"], None),
        (DEFAULT["4H+4F"], 0.5),
        (DEFAULT["4H+4F"], 1.0),
        (DEFAULT["2H+6F"], 1.0),
        (DEFAULT["8H+4F"], 1.0),
    ]
    for system, fraction in arms:
        for load in MOE_LOADS:
            cells.append(
                cell(
                    "E6",
                    system,
                    "writeback-reuse",
                    model="qwen3-235b",
                    load=load,
                    extra=ROUTING + EPLB,
                    hbf_weights=weights_in_hbf(system, fraction),
                    label=f"w{int(100 * (fraction or 0))}",
                )
            )
    return cells


def E6B():
    """MoE weights in HBF with the 1 TB/s consensus stack instead of HBFSim's."""
    cells = []
    for hbm, stacks, fraction in ((4, 4, None), (4, 4, 1.0), (2, 6, 1.0)):
        system = renamed(
            hbf(hbm, stacks, preset="consensus_1tbps"), f"{hbm}H+{stacks}F-consensus"
        )
        for load in MOE_LOADS:
            cells.append(
                cell(
                    "E6B",
                    system,
                    "writeback-reuse",
                    model="qwen3-235b",
                    load=load,
                    extra=ROUTING + EPLB,
                    hbf_weights=weights_in_hbf(system, fraction),
                    label=f"w{int(100 * (fraction or 0))}",
                )
            )
    return cells


# E6F's loads for each 4H+4F arm (share of experts in HBF): the points of a
# 0.025 grid next to the arm's 95% crossing, which E6's grid puts between 0.25
# and 0.625. Half moves 8 of a GPU's 17 experts, all moves 17.
FINE_LOADS = {None: (0.525,), 0.5: (0.525,), 1.0: (0.45, 0.475)}


def E6F():
    """E6's 4H+4F arms at loads 0.025 apart around their 95% crossings.

    The analysis adds these loads to E6's for the same arm, so each crossing
    lies in a bracket 0.025 wide.
    """
    system = DEFAULT["4H+4F"]
    return [
        cell(
            "E6F",
            system,
            "writeback-reuse",
            model="qwen3-235b",
            load=load,
            extra=ROUTING + EPLB,
            hbf_weights=weights_in_hbf(system, fraction),
            label=f"w{int(100 * (fraction or 0))}",
        )
        for fraction, loads in FINE_LOADS.items()
        for load in loads
    ]
