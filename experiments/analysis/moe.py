"""E6 and E6B: MoE weights in HBF, read-reclaim wear and expert placement."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt

from .common import (
    MUTED,
    NATIVE_QPS,
    SLO_SHARE,
    num,
    save,
    select,
    slo_capacity,
    write_table,
)


def weights_reclaim_life(row, pages_per_block=256, threshold=1e6):
    """Years until read-disturb reclaim alone wears out a GPU's HBF.

    Each block of ``pages_per_block`` pages is rewritten after ``threshold``
    page reads (Choi et al.), so reclaim writes are read bytes x N / T.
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
        if num(r["slo_pct"]) >= SLO_SHARE
        and num(r.get("hbf_weight_bytes_per_gpu") or 0) > 0
    ]
    lives = [v for v in lives if not math.isnan(v)]
    return f"{min(lives):.1f}" if lives else "n/a"


def fig_moe(rows):
    """Qwen3-235B-A22B SLO share against load, by package and weight placement."""
    cells = select(rows, experiment=lambda e: e in ("E6", "E6B"), model="qwen3-235b")
    if not cells:
        return
    # (system, label, legend, color, marker, panel); a color names one placement.
    arms = [
        ("8H+SSD4", "w0", "8H+SSD4, weights in HBM", "#257de0", "o", (0, 1)),
        ("4H+SSD4", "w0", "4H+SSD4, weights in HBM", "#f47230", "s", ()),
        ("4H+4F", "w0", "4H+4F, weights in HBM", "#00b894", "^", (0,)),
        ("4H+4F", "w50", "4H+4F, half the experts in HBF", "#f2a600", "D", (0,)),
        ("4H+4F", "w100", "4H+4F, all experts in HBF", "#ee7fac", "v", (0,)),
        ("2H+6F", "w100", "2H+6F, all experts in HBF", "#008a17", "P", (0,)),
        ("8H+4F", "w100", "8H+4F, all experts in HBF", "#6a4ce2", "X", (0,)),
        ("4H+4F-consensus", "w0", "4H+4F, weights in HBM", "#00b894", "^", (1,)),
        (
            "4H+4F-consensus",
            "w100",
            "4H+4F, all experts in HBF",
            "#ee7fac",
            "v",
            (1,),
        ),
        (
            "2H+6F-consensus",
            "w100",
            "2H+6F, all experts in HBF",
            "#008a17",
            "P",
            (1,),
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3), sharey=True)
    table = []
    for system, label, legend, color, marker, panels in arms:
        arm = select(cells, system=system, label=label)
        pts = sorted((num(r["load"]), num(r["slo_pct"])) for r in arm)
        if not pts:
            continue
        for panel in panels:
            axes[panel].plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                color=color,
                marker=marker,
                label=legend,
            )
        load, censored = slo_capacity(pts)
        weights = legend.split(", ", 1)[1]
        stack = (
            "consensus"
            if "consensus" in system
            else ("HBFSim" if "F" in system else "")
        )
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
    for ax, title in zip(
        axes, ("HBFSim stacks (262 GB/s each)", "consensus stacks (1 TB/s each)")
    ):
        ax.axhline(SLO_SHARE, color=MUTED, linestyle=(0, (3, 2)), linewidth=0.8)
        ax.set_xlabel("load (x traceA native rate)")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=5.5, loc="lower left")
    axes[0].set_ylabel("requests within SLO (%)")
    save(fig, "f7_moe")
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
    experts = {
        "weights in HBM": "none",
        "half the experts in HBF": "half",
        "all experts in HBF": "all",
    }
    write_table(
        "t_moe",
        [
            "System",
            "HBF stack",
            "Experts in HBF",
            "Capacity (req/s)",
            "KV (M tokens/GPU)",
        ],
        [[r[0], r[1] or "", experts.get(r[2], r[2]), r[3], r[4]] for r in table],
        # Units go in the report's caption so the table fits one column.
        header_tex=[r"System & Stack & Experts & Capacity & KV \\"],
    )
    placement = []
    for strategy in ("linear", "round_robin", "eplb"):
        for cell in select(cells, system="8H+SSD4", label=f"place-{strategy}"):
            placement.append(
                [
                    strategy.replace("_", "-"),
                    cell["load"],
                    f"{num(cell['e2e_mean_s']):.2f}",
                    f"{num(cell['tbt_mean_s']) * 1e3:.1f}",
                    f"{num(cell['slo_pct']):.1f}",
                ]
            )
    if placement:
        write_table(
            "t_placement",
            ["placement", "load", "E2E (s)", "TBT (ms)", "in SLO (%)"],
            placement,
        )
