"""E5, ABL and BLOCK: device sensitivity, device-model ablation and block size."""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker

from .common import (
    MUTED,
    num,
    save,
    select,
    write_table,
)
from .policies import POLICY_LABEL


def fig_sensitivity(rows):
    cells = select(rows, experiment="E5")
    if not cells:
        return
    groups = {
        "read GB/s per stack": [
            ("rd25", 25),
            ("rd66", 66),
            ("rd131", 131),
            ("base", 262),
            ("rd1000", 1000),
        ],
        "write GB/s per stack": [("wr3.5", 3.5), ("base", 14), ("wr56", 56)],
        "read latency (us)": [
            ("base", 4),
            ("lat12", 12),
            ("lat30", 30),
            ("lat100", 100),
        ],
    }
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 1.9), sharey=True)
    table = []
    for ax, (xlabel, variants) in zip(axes, groups.items()):
        for k, (policy, color, marker) in enumerate(
            (("dropin", "#257de0", "o"), ("writeback-reuse", "#f47230", "s"))
        ):
            for trace, style in (("traceA", "-"), ("coder", (0, (3, 2)))):
                base = select(cells, system="4H+4F-base", policy=policy, trace=trace)
                pts = []
                for name, x in variants:
                    cell = select(
                        cells, system=f"4H+4F-{name}", policy=policy, trace=trace
                    )
                    if cell and base:
                        pts.append(
                            (x, num(cell[0]["e2e_mean_s"]) / num(base[0]["e2e_mean_s"]))
                        )
                        table.append(
                            [
                                xlabel,
                                name,
                                POLICY_LABEL[policy],
                                trace,
                                f"{num(cell[0]['e2e_mean_s']):.2f}",
                                f"{num(cell[0]['ttft_p99_s']):.2f}",
                            ]
                        )
                if pts:
                    ax.plot(
                        [p[0] for p in pts],
                        [p[1] for p in pts],
                        color=color,
                        marker=marker,
                        linestyle=style,
                        label=f"{POLICY_LABEL[policy]}, {trace}",
                    )
        ax.set_xscale("log")
        ticks = [x for _, x in variants]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(xlabel)
        ax.axhline(1.0, color=MUTED, linewidth=0.8)
    axes[0].set_ylabel("mean E2E vs HBFSim stack")
    axes[0].legend(frameon=False, fontsize=6)
    save(fig, "f6_sensitivity")
    write_table(
        "t_sensitivity",
        ["knob", "variant", "policy", "trace", "E2E (s)", "p99 TTFT (s)"],
        table,
    )
