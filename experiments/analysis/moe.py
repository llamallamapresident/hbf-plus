"""Category 8: Qwen3-235B-A22B with experts moved to HBF (E6, E6B, and E6F's finer loads).

Writes t_moe and t_moe_long; returns MOEPKG, MOEPKGSSD, MOECONSHBM, MOECONSBASE, MOEFINEHALF, MOEFINEALL.
"""

from __future__ import annotations

import math

from .common import (
    NATIVE_QPS,
    SLO_PERCENT,
    num,
    select,
    slo_capacity,
    whole_percent,
    write_table,
)

# (system, label, weights): each arm; label wN moves N% of a GPU's experts to HBF.
ARMS = (
    ("8H+SSD4", "w0", "weights in HBM"),
    ("4H+SSD4", "w0", "weights in HBM"),
    ("4H+4F", "w0", "weights in HBM"),
    ("4H+4F", "w50", "half the experts in HBF"),
    ("4H+4F", "w100", "all experts in HBF"),
    ("2H+6F", "w100", "all experts in HBF"),
    ("8H+4F", "w100", "all experts in HBF"),
    ("4H+4F-consensus", "w0", "weights in HBM"),
    ("4H+4F-consensus", "w100", "all experts in HBF"),
    ("2H+6F-consensus", "w100", "all experts in HBF"),
)
EXPERTS = {"weights in HBM": "none", "half the experts in HBF": "half", "all experts in HBF": "all"}


def weights_reclaim_life(row, pages_per_block=256, threshold=1e6):
    """Years until read-disturb reclaim alone wears out a GPU's HBF holding weights.
    A block of ``pages_per_block`` pages is rewritten after ``threshold`` page reads (Choi et al.): writes = reads x N / T.
    """
    read = num(row.get("hbf_weight_read_bytes_per_gpu", "nan"))
    duration = num(row.get("duration_s", "nan"))
    capacity = num(row.get("flash_capacity_bytes", "nan")) / 8  # per GPU
    pe = num(row.get("pe_cycles", "nan"))
    if not (read > 0 and duration > 0 and capacity > 0 and pe > 0):
        return math.nan
    per_day = read * pages_per_block / threshold / duration * 86_400
    return capacity * pe / per_day / 365


def reclaim_life(cells):
    """Shortest weights read-reclaim life over a MoE arm's loads within the SLO."""
    lives = [
        weights_reclaim_life(r)
        for r in cells
        if num(r["slo_pct"]) >= SLO_PERCENT
        and num(r.get("hbf_weight_bytes_per_gpu") or 0) > 0
    ]
    lives = [v for v in lives if not math.isnan(v)]
    return f"{min(lives):.1f}" if lives else "n/a"


def moe_rows(rows, experiments=("E6", "E6B")):
    """The Qwen3-235B cells of ``experiments``."""
    return select(rows, experiment=lambda e: e in experiments, model="qwen3-235b")


def arm_capacity(cells, system, label):
    """SLO capacity of one arm as a load multiplier, with its censored mark; None without cells."""
    pts = [(num(r["load"]), num(r["slo_pct"])) for r in select(cells, system=system, label=label)]
    return slo_capacity(pts) if pts else None


def table_moe(rows):
    """t_moe_long (with KV room, HBF weights and read-reclaim life) and t_moe.
    E6F holds only 4H+4F cells, so its finer loads join E6's for the 4H+4F arms, as in ``moe_macros``.
    """
    cells = moe_rows(rows, ("E6", "E6B", "E6F"))
    table = []
    for system, label, weights in ARMS:
        found = arm_capacity(cells, system, label)
        if not found:
            continue
        arm = select(cells, system=system, label=label)
        load, censored = found
        stack = "consensus" if "consensus" in system else ("HBFSim" if "F" in system else "")
        table.append(
            [
                system.replace("-consensus", ""),
                stack,
                weights,
                f"{load * NATIVE_QPS['traceA']:.2f}" + ("*" if censored else ""),
                f"{num(arm[0]['kv_capacity_tokens_per_gpu']) / 1e6:.2f}",
                f"{num(arm[0].get('hbf_weight_bytes_per_gpu') or 0) / 1e9:.0f}",
                reclaim_life(arm),
            ]
        )
    write_table(
        "t_moe_long",
        [
            "system",
            "HBF stack",
            "weights",
            "SLO capacity (req/s)",
            "KV (M tok/GPU)",
            "HBF weights (GB/GPU)",
            "reclaim life (y)",
        ],
        table,
    )
    write_table(
        "t_moe",
        ["System", "HBF stack", "Experts in HBF", "Capacity (req/s)", "KV (M tokens/GPU)"],
        [[r[0], r[1] or "", EXPERTS.get(r[2], r[2]), r[3], r[4]] for r in table],
    )


def moe_macros(rows):
    """Package and expert-placement capacity ratios; E6F's loads join E6's for 4H+4F."""
    coarse = moe_rows(rows)
    fine = [r for r in moe_rows(rows, ("E6", "E6F")) if r["system"] == "4H+4F"]

    def cap(cells, system, label):
        """The arm's SLO capacity, or NaN when it has none."""
        found = arm_capacity(cells, system, label)
        return found[0] if found else math.nan

    base = cap(coarse, "8H+SSD4", "w0")
    half = cap(coarse, "4H+4F", "w0")
    consensus = cap(coarse, "4H+4F-consensus", "w100")
    none_moved = cap(fine, "4H+4F", "w0")
    return {
        "MOEPKG": whole_percent(1 - half / base),
        "MOEPKGSSD": whole_percent(1 - cap(coarse, "4H+SSD4", "w0") / base),
        "MOECONSHBM": f"{consensus / half:.2f}",
        "MOECONSBASE": f"{consensus / base:.2f}",
        "MOEFINEHALF": whole_percent(cap(fine, "4H+4F", "w50") / none_moved - 1),
        "MOEFINEALL": whole_percent(1 - cap(fine, "4H+4F", "w100") / none_moved),
    }


def results(rows):
    """Write this category's tables; return its macros."""
    table_moe(rows)
    return moe_macros(rows)
