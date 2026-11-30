"""AGX, MEAS and MEASA: closed-loop agent replay and measured kernel latencies.

AGX replays the WEKA trees in closed loop (matrix_robust.py). Its capacity is
the largest number of concurrent trees with at least 90% of requests within
the long-context SLO, the share the open-loop public-trace cells use.
MEAS and MEASA compare the package capacity ratios under TokenSim's measured
vLLM tables and under its analytical model, both on the stock B200. Their
coverage table reads each measured cell's result.json, where TokenSim records
whether each latency came from a measurement, an interpolation, an
extrapolation or a formula.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

from .common import (
    ROOT,
    TRACES,
    capacity_table,
    num,
    select,
    slo_capacity,
    write_table,
)
from .package import capacity_ratios, geometric_mean
from .traces import TRACE_SHARE

RESULTS = ROOT / "experiments/results"
AGX_SYSTEMS = ("8H+SSD4", "8H+4F", "8H+SSD16", "4H+SSD4", "4H+4F")
MEAS_RATIOS = ("8H+4F", "8H+SSD16")
MEAS_POLICIES = {"MEAS": "dropin", "MEASA": "async"}
LABELS = ("vllm", "analytical")  # the two latency-model arms of MEAS and MEASA
POLICY_NAMES = {"dropin": "drop-in", "async": "async"}
# TokenSim's match types (docs/operator-latency-model.md); "analytical" is a formula.
MATCH_TYPES = ("exact", "interpolated", "extrapolated", "analytical")
# Step-time components: their operator tables and operator_component_seconds
# keys. Collectives report their own match types (measured for exact).
COMPONENTS = {
    "gemm": (("gemm",), ("gemm", "lm_head")),
    "attention": (("context_attention", "generation_attention"), ("attention",)),
    "elementwise": (("elementwise",), ("elementwise",)),
    "comm": (("collective",), ("comm",)),
}


def concurrency(row) -> int:
    """Concurrent trees of an AGX cell, from its label ("c16")."""
    return int(row["label"].lstrip("c"))


def closed_loop_capacity(rows):
    """{(system, policy): (trees, censored, cells)} from the AGX cells."""
    caps = {}
    for system in AGX_SYSTEMS:
        for policy in POLICY_NAMES:
            cells = select(rows, experiment="AGX", system=system, policy=policy)
            if cells:
                pts = [(concurrency(r), num(r["slo_long_pct"])) for r in cells]
                trees, censored = slo_capacity(pts, TRACE_SHARE)
                caps[(system, policy)] = (trees, censored, cells)
    return caps


def capacity_text(cap) -> str:
    if not cap:
        return "n/a"
    return f"{cap[0]:.1f}" + {"high": " (>)", "low": " (<)"}.get(cap[1], "")


def ratio_text(cap, base) -> str:
    if not cap or not base or cap[1] or base[1] or base[0] <= 0:
        return "n/a"
    return f"{cap[0] / base[0]:.2f}"


def table_closed_loop(rows):
    """Closed-loop capacity in concurrent trees, and what the agents see."""
    caps = closed_loop_capacity(rows)
    if not caps:
        return {}
    long = []
    for (system, policy), (_, _, cells) in caps.items():
        for r in sorted(cells, key=concurrency):
            long.append(
                [system, policy, concurrency(r)]
                + [
                    f"{num(r[k]):.3g}"
                    for k in (
                        "slo_long_pct",
                        "ttft_p50_s",
                        "ttft_p99_s",
                        "e2e_p50_s",
                        "e2e_p99_s",
                        "throughput_rps",
                        "output_tok_ps",
                    )
                ]
            )
    write_table(
        "t_closed_loop_long",
        [
            "system",
            "policy",
            "trees",
            "in SLO (%)",
            "TTFT p50 (s)",
            "TTFT p99 (s)",
            "E2E p50 (s)",
            "E2E p99 (s)",
            "req/s",
            "output tok/s",
        ],
        long,
        tex=False,
    )
    # Agent-visible latency and throughput at one concurrency for every system:
    # the largest grid point at which the baseline still meets the SLO.
    base = caps.get(("8H+SSD4", "dropin"))
    sustained = [
        concurrency(r)
        for r in (base[2] if base else [])
        if num(r["slo_long_pct"]) >= TRACE_SHARE
    ]
    ref = max(sustained, default=None)
    out = []
    for system in AGX_SYSTEMS:
        drop, sync = caps.get((system, "dropin")), caps.get((system, "async"))
        if not drop and not sync:
            continue
        at = [
            r
            for r in (drop[2] if drop else [])
            if ref is not None and concurrency(r) == ref
        ]
        out.append(
            [
                system,
                capacity_text(drop),
                ratio_text(drop, caps.get(("8H+SSD4", "dropin"))),
                capacity_text(sync),
                ratio_text(sync, caps.get(("8H+SSD4", "async"))),
                f"{num(at[0]['e2e_p50_s']):.1f}" if at else "n/a",
                f"{num(at[0]['output_tok_ps']):.0f}" if at else "n/a",
            ]
        )
    write_table(
        "t_closed_loop",
        [
            "System",
            "Drop-in (trees)",
            "vs 8H+SSD4",
            "Async (trees)",
            "vs 8H+SSD4",
            f"E2E p50 at {ref or 'n/a'} (s)",
            f"Output tok/s at {ref or 'n/a'}",
        ],
        out,
    )
    # The report's table: sessions sustained, and the ratio to 8H+SSD4.
    write_table(
        "t_closed_loop_compact",
        ["System", "Drop-in", "Asynchronous writes"],
        [[r[0], f"{r[1]} ({r[2]})", f"{r[3]} ({r[4]})"] for r in out],
    )
    return caps


def measured_capacity(rows, experiment, label):
    """SLO capacity per (system, trace) for one arm of MEAS or MEASA."""
    arm = select(rows, experiment=experiment, label=label)
    policy = MEAS_POLICIES[experiment]
    return capacity_table(arm, experiment, ("8H+SSD4",) + MEAS_RATIOS, policy=policy)


def ratio_cell(caps, system, trace) -> str:
    a, b = caps.get((system, trace)), caps.get(("8H+SSD4", trace))
    if not a or not b or b[0] <= 0:
        return "n/a"
    return f"{a[0] / b[0]:.2f}" + ("*" if a[1] or b[1] else "")


def table_measured(rows):
    """Capacity ratios over 8H+SSD4 under the measured and the analytical model."""
    out, ratios = [], {}
    for experiment, policy in MEAS_POLICIES.items():
        arms = {lab: measured_capacity(rows, experiment, lab) for lab in LABELS}
        if not all(arms.values()):
            continue
        for trace in TRACES:
            base = [arms[lab].get(("8H+SSD4", trace)) for lab in LABELS]
            shift = (
                f"{base[0][0] / base[1][0]:.2f}"
                + ("*" if base[0][1] or base[1][1] else "")
                if all(base) and base[1][0] > 0
                else "n/a"
            )
            out.append(
                [POLICY_NAMES[policy], trace]
                + [
                    ratio_cell(arms[lab], system, trace)
                    for system in MEAS_RATIOS
                    for lab in LABELS
                ]
                + [shift]
            )
        row = [POLICY_NAMES[policy], "geometric mean"]
        for system in MEAS_RATIOS:
            for lab in LABELS:
                values = capacity_ratios(arms[lab], system)
                ratios[(policy, system, lab)] = (
                    geometric_mean(values) if values else math.nan
                )
                row.append(f"{ratios[(policy, system, lab)]:.2f}" if values else "n/a")
        out.append(row + [""])
    if not out:
        return {}
    write_table(
        "t_measured",
        [
            "Policy",
            "Trace",
            "8H+4F measured",
            "8H+4F analytical",
            "8H+SSD16 measured",
            "8H+SSD16 analytical",
            "8H+SSD4 measured over analytical",
        ],
        out,
    )
    table_measured_coverage(rows)
    return ratios


def table_measured_coverage(rows):
    """Where the measured cells' latencies came from, per operator table.

    Query shares count lookups, which TokenSim caches by shape, so they are
    not time-weighted. The time column is each component's share of the
    simulated step time, from operator_component_seconds.
    """
    counts, seconds, missing = defaultdict(Counter), Counter(), Counter()
    cells = 0
    for r in select(rows, experiment=lambda e: e in MEAS_POLICIES, label=LABELS[0]):
        path = RESULTS / r["experiment"] / r["cell"] / "result.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        cells += 1
        for table, by_type in (result.get("operator_table_match_counts") or {}).items():
            counts[table].update(by_type)
        comm = result.get("parallel_comm_match_type_counts") or {}
        counts["collective"].update(
            {("exact" if k == "measured" else k): v for k, v in comm.items()}
        )
        seconds.update(result.get("operator_component_seconds") or {})
        for table, v in (result.get("operator_missing_per_table") or {}).items():
            missing[table] = max(missing[table], v.get("shapes", 0))
    if not cells:
        print("t_measured_coverage skipped, no measured result.json found")
        return []
    total_s = sum(seconds.values()) or 1.0
    out = []
    for component, (tables, keys) in COMPONENTS.items():
        merged = Counter()
        for table in tables:
            merged.update(counts.get(table, {}))
        queries = sum(merged.values())
        share = sum(seconds.get(k, 0.0) for k in keys) / total_s
        if not queries and not share:
            continue
        out.append(
            [component]
            + [
                f"{100 * merged.get(m, 0) / queries:.1f}%" if queries else "n/a"
                for m in MATCH_TYPES
            ]
            + [f"{100 * share:.1f}%", sum(missing.get(t, 0) for t in tables)]
        )
    write_table(
        "t_measured_coverage",
        [
            "component",
            "measured",
            "interpolated",
            "extrapolated",
            "formula",
            "share of step time",
            "missing shapes (most in one cell)",
        ],
        out,
        tex=False,
    )
    return out


def robust_numbers(closed, measured):
    """Report macros for the closed-loop and measured-latency results."""
    values = {}
    for name, policy in (("AGXGAIN", "dropin"), ("AGXGAINASYNC", "async")):
        values[name] = ratio_text(
            closed.get(("8H+4F", policy)), closed.get(("8H+SSD4", policy))
        )
    for name, label in (("MEASGAIN", "vllm"), ("MEASGAINANALYTICAL", "analytical")):
        value = measured.get(("dropin", "8H+4F", label), math.nan)
        values[name] = f"{value:.2f}" if not math.isnan(value) else "n/a"
    return values
