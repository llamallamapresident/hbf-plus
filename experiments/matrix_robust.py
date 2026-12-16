"""Robustness cells: closed-loop agent replay (AGX) and measured vLLM kernel tables (MEAS, MEASA).
AGX fixes the agents' think time and sets load by the number of concurrent WEKA trees (docs/agentx.md).
MEAS and MEASA run the full-HBM systems with the tables and with the analytical model, both on the stock B200.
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
    """TokenSim arguments for a closed-loop AgentX replay of the WEKA trees at ``concurrency`` trees.
    TokenSim defaults: 10 warmup requests per tree, 30 s grace, idle gaps capped at 300 s per tree and 10 s overall.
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
# The tables make attention 2.3x slower and TBT 3.4x longer (traceA, 30 min, 1.0x), so the measured arm
# saturates lower; these grids bracket 30-minute 8H+SSD4 replays (traceA 99% in SLO at 1.0x, 56% at 1.25x,
# traceB 90% at 1.0x, coder 98% at 0.4x, thinking 100/93/63% at 0.15/0.2/0.3x). The analytical arm keeps E2's.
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
