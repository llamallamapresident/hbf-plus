"""Experiment cells on the public traces: CALX, X1 and X2.

The traces are converted by experiments/traces/ into dataset/external/ and
capped to a 128K context. Each is a different kind of serving: chat with
documents (Mooncake conversation), a tool-using agent (Mooncake toolagent),
human-driven coding agents (FreeInference) and Claude Code with subagents
(WEKA). These cells use the long-context SLO (experiments/summarize.py).
"""

from __future__ import annotations

from cells import cell
from systems import DEFAULT, STRONG_SSD

# Trace name to its file under dataset/external/.
EXTERNAL = {
    "conversation": "mooncake/mooncake_conversation_blksz_16.jsonl",
    "toolagent": "mooncake/mooncake_toolagent_blksz_16.jsonl",
    "freeinference": "freeinference_agentic/freeinference_agentic_20260706T10_2h_ctx128k_blksz_16.jsonl",
    "weka": "weka_062126/weka_062126_lanes64_ctx128k_h11-13_blksz_16.jsonl",
}
CALX_LOADS = {
    "conversation": (0.5, 1, 1.5, 2, 3),
    "toolagent": (0.5, 1, 1.5, 2, 3),
    "freeinference": (1, 2, 4, 8, 16),
    "weka": (1, 2, 4, 8, 16),
}


def CALX():
    """Calibration for the public traces: where each saturates."""
    return [
        cell("CALX", DEFAULT[name], trace=trace, load=load, external=path)
        for trace, path in EXTERNAL.items()
        for name in ("8H+SSD4", "4H+4F")
        for load in CALX_LOADS[trace]
    ]


# Grids from CALX under the long-context SLO: the Mooncake traces saturate
# below half their native rate, WEKA near it, FreeInference near 8x.
XLOADS = {
    "conversation": (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1),
    "toolagent": (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1),
    "freeinference": (2, 4, 5, 6, 7, 8, 10, 12),
    "weka": (0.2, 0.35, 0.5, 0.65, 0.8, 1, 1.5),
}
XLOW = {"conversation": 0.2, "toolagent": 0.2, "freeinference": 4, "weka": 0.5}
XMID = {"conversation": 0.4, "toolagent": 0.4, "freeinference": 8, "weka": 1}


def X1():
    """Public traces: package organization, drop-in policy."""
    done = {(c["system"].name, c["trace"], c["load"]) for c in CALX()}
    return [
        cell("X1", system, trace=trace, load=load, external=path)
        for system in list(DEFAULT.values()) + list(STRONG_SSD.values())
        for trace, path in EXTERNAL.items()
        for load in XLOADS[trace]
        if (system.name, trace, load) not in done
    ]


def X2():
    """Public traces: write policies on SSD and HBF systems."""
    return [
        cell("X2", system, policy, trace=trace, load=load, external=path)
        for system in (DEFAULT["8H+SSD4"], DEFAULT["4H+4F"], DEFAULT["8H+4F"])
        for policy in ("async", "selective", "writeback", "writeback-reuse")
        for trace, path in EXTERNAL.items()
        for load in (XLOW[trace], XMID[trace])
    ]
