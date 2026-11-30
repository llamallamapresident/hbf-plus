"""Robustness cells: closed-loop agent replay and measured kernel latencies.

AGX replays the WEKA Claude Code trees in closed loop with TokenSim's AgentX
workload (docs/agentx.md). A tree's request waits for the requests it depends
on and then for the recorded gap before it, so the agents' think time stays
fixed while the number of concurrent trees (the concurrency) sets the load.
The open-loop WEKA cells (matrix_public.py) instead divide every timestamp by
the load, which also shortens the think time. The trees are the raw trace
filtered to a 128K context and rehashed at 16-token blocks
(experiments/traces/weka_closed.py). These cells use the long-context SLO.

MEAS and MEASA rerun the full-HBM systems with TokenSim's measured vLLM
operator tables for the B200 instead of the analytical model. The tables come
from the stock B200 (180 GiB at 7.7 TB/s), so both arms of the comparison run
on that device: one with the tables (label "vllm") and one with the
analytical model (label "analytical"). The capacity ratios of the two arms
show whether the latency model changes the package comparison.
"""

from __future__ import annotations

from cells import cell, renamed
from systems import DEFAULT, STRONG_SSD

SYSTEMS = {**DEFAULT, **STRONG_SSD}

# Closed-loop WEKA trees under dataset/external/ (traces/weka_closed.py).
WEKA_CLOSED = "weka_062126/weka_062126_closed_ctx128k_blksz_16.jsonl"
AGX_SYSTEMS = ("8H+SSD4", "4H+4F", "8H+4F", "8H+SSD16", "4H+SSD4")
# Concurrent trees. Short local replays put 8H+SSD4 with drop-in saves at 98%
# of requests within the SLO with 32 trees and 89% with 64, so the grid
# brackets the 90% point of every system.
AGX_CONCURRENCY = (16, 24, 32, 40, 48, 56, 64, 80, 96)
AGX_WINDOW_S = 3600  # measured issue window after the cache warmup
AGX_WORKLOAD_SEED = 42  # warmup snapshots, as in docs/agentx.md


def agentx_args(concurrency: int, window_s: float = AGX_WINDOW_S) -> list[str]:
    """TokenSim arguments for a closed-loop AgentX replay of the WEKA trees.

    The replay keeps TokenSim's defaults for everything else: a warmup of 10
    requests per tree before the window, a 30 s grace period after it, and
    idle gaps capped at 300 s within a tree and at 10 s system-wide.
    """
    return [
        "--workload_type",
        "agentx_weka",
        "--agentx_issue_mode",
        "closed_loop",
        "--agentx_concurrency",
        str(concurrency),
        "--agentx_profile_duration",
        f"{window_s:g}",
        "--agentx_workload_seed",
        str(AGX_WORKLOAD_SEED),
    ]


def AGX():
    """WEKA agent trees in closed loop: drop-in and asynchronous saves over concurrency."""
    return [
        cell(
            "AGX",
            SYSTEMS[name],
            policy,
            trace="weka-closed",
            extra=agentx_args(concurrency),
            label=f"c{concurrency}",
            external=WEKA_CLOSED,
            concurrency=concurrency,
        )
        for name in AGX_SYSTEMS
        for policy in ("dropin", "async")
        for concurrency in AGX_CONCURRENCY
    ]


# Measured kernel latencies: AIConfigurator's vLLM tables for the B200
# (data/operator_data/b200_sxm/vllm), formulas only where a shape is missing.
MEASURED = [
    "--latency_backend",
    "operator_table",
    "--operator_backend",
    "vllm",
    "--latency_fallback",
    "table_first",
]
MEAS_SYSTEMS = ("8H+SSD4", "8H+4F", "8H+SSD16")
STOCK_DEVICE = "b200_sxm"
# The full-HBM systems sustain coder above 0.8x, so their grid continues
# there, as EXTRA does for E2 and E2B.
CODER_EXTRA = (0.9, 1.0, 1.2)
# On the first 30 minutes of traceA at 1.0x, the tables make attention 2.3
# times slower and the mean time between tokens 3.4 times longer than the
# analytical model, so the measured arm saturates at lower loads. In
# 30-minute local replays of 8H+SSD4 with the tables, the share of requests
# within the SLO was 99% at traceA 1.0x and 56% at 1.25x, 90% at traceB
# 1.0x, 98% at coder 0.4x, and 100%, 93% and 63% at thinking 0.15x, 0.2x and
# 0.3x. These grids bracket those points; the analytical arm keeps E2's grid.
MEASURED_LOADS = {
    "traceA": (0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5),
    "traceB": (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25),
    "coder": (0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7),
    "thinking": (0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.3),
}


def measured_cells(experiment: str, policy: str) -> list[dict]:
    """Both latency models on the stock B200, each over a grid around its capacity."""
    from matrix import LOADS, TRACES  # matrix imports this module

    cells = []
    for name in MEAS_SYSTEMS:
        system = renamed(SYSTEMS[name], name, device_id=STOCK_DEVICE)
        for trace in TRACES:
            arms = (
                ("vllm", MEASURED, MEASURED_LOADS[trace]),
                (
                    "analytical",
                    [],
                    LOADS[trace] + (CODER_EXTRA if trace == "coder" else ()),
                ),
            )
            for label, extra, loads in arms:
                for load in loads:
                    cells.append(
                        cell(
                            experiment,
                            system,
                            policy,
                            trace=trace,
                            load=load,
                            extra=extra,
                            label=label,
                        )
                    )
    return cells


def MEAS():
    """Measured vLLM kernel tables against the analytical model on the stock B200, drop-in."""
    return measured_cells("MEAS", "dropin")


def MEASA():
    """Measured vLLM kernel tables against the analytical model on the stock B200, async saves."""
    return measured_cells("MEASA", "async")
