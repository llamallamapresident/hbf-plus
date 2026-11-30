"""E1, E1C and E1M: the paper's own comparison, its corrections and media sweep."""

from __future__ import annotations

import statistics

import matplotlib.pyplot as plt

from .common import (
    SLO_SHARE,
    STYLE,
    TRACES,
    capacity_table,
    num,
    save,
    select,
    write_table,
)


def in_slo_e2e_ratios(rows, experiment, ssd_name, hbf_name, trace):
    """HBF over SSD mean E2E at each load where both systems meet the SLO."""
    ratios = []
    for cell in select(
        rows, experiment=experiment, system=hbf_name, trace=trace, label=""
    ):
        base = select(
            rows,
            experiment=experiment,
            system=ssd_name,
            trace=trace,
            load=lambda v, l=cell["load"]: num(v) == num(l),
        )
        if (
            base
            and num(base[0]["slo_pct"]) >= SLO_SHARE
            and num(cell["slo_pct"]) >= SLO_SHARE
        ):
            ratios.append(num(cell["e2e_mean_s"]) / num(base[0]["e2e_mean_s"]))
    return ratios


def fig_paper(rows):
    cells = select(rows, experiment="E1", label="")
    if not cells:
        return
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9))
    table = []
    for ax, trace in zip(axes, TRACES):
        ratios_all, ratios_ok = [], []
        by_system = {}
        for system in ("paper-SSD12", "paper-HBF2"):
            pts = sorted(
                (num(r["load"]), num(r["e2e_mean_s"]), num(r["slo_pct"]))
                for r in select(cells, system=system, trace=trace)
            )
            by_system[system] = {p[0]: p for p in pts}
            if pts:
                color, marker = STYLE[system]
                ax.plot(
                    [p[0] for p in pts],
                    [p[1] for p in pts],
                    color=color,
                    marker=marker,
                    label=system.replace("paper-", "").replace("HBF2", "HBF-2"),
                )
                out = [p for p in pts if p[2] < SLO_SHARE]
                ax.plot(
                    [p[0] for p in out],
                    [p[1] for p in out],
                    linestyle="none",
                    marker=marker,
                    markerfacecolor="white",
                    markeredgecolor=color,
                )
        ax.set_yscale("log")
        ax.set_title(trace)
        ax.set_xlabel("load (× native rate)")
        for load, (_, ssd, ssd_slo) in by_system.get("paper-SSD12", {}).items():
            hbf = by_system.get("paper-HBF2", {}).get(load)
            if hbf:
                ratios_all.append(hbf[1] / ssd)
                if ssd_slo >= SLO_SHARE and hbf[2] >= SLO_SHARE:
                    ratios_ok.append(hbf[1] / ssd)
        if ratios_all:
            table.append(
                [
                    trace,
                    f"{statistics.fmean(ratios_all):.2f}",
                    f"{statistics.fmean(ratios_ok):.2f}" if ratios_ok else "n/a",
                    f"{max(ratios_all):.2f}",
                ]
            )
    axes[0].set_ylabel("mean latency (s)")
    axes[0].legend(frameon=False, loc="upper left")
    save(fig, "f1_paper_e2e")
    write_table(
        "t_paper_ratio",
        ["trace", "HBF2/SSD12, all loads", "HBF2/SSD12, both in SLO", "largest"],
        table,
    )


def media_sweep(rows):
    """Exposed fraction f from a 3.75x media-latency change (HBF Sucks? Eq. 7).

    f = (dT / T) / (1 - 1/k), with T the slow medium's mean E2E. Near
    saturation queueing makes dT nonlinear, so f above 100% means the
    first-order model does not apply there.
    """
    sweeps = [
        ("paper tier as printed", "E1", "paper-HBF2-8us", "paper-HBF2-30us"),
        (
            "paper tier, rank share + batched I/O",
            "E1M",
            "paper-HBF2-rank-batch-8us",
            "paper-HBF2-rank-batch-30us",
        ),
        (
            "paper tier, full correction",
            "E1M",
            "paper-HBF2-rank-batch-device-8us",
            "paper-HBF2-rank-batch-device-30us",
        ),
        ("4H+4F (HBFSim stack)", "E1M", "4H+4F-lat1x", "4H+4F-lat3.75x"),
    ]
    out = []
    for label, experiment, fast_name, slow_name in sweeps:
        for trace in TRACES:
            fast = select(rows, experiment=experiment, system=fast_name, trace=trace)
            slow = select(rows, experiment=experiment, system=slow_name, trace=trace)
            if fast and slow:
                tf, ts = num(fast[0]["e2e_mean_s"]), num(slow[0]["e2e_mean_s"])
                change = (ts - tf) / ts
                f = change / (1 - 1 / 3.75)
                out.append(
                    [
                        label,
                        trace,
                        fast[0]["load"],
                        f"{ts:.2f}",
                        f"{tf:.2f}",
                        f"{100 * change:.1f}%",
                        f"{100 * f:.1f}%",
                    ]
                )
    if out:
        cells = {(r[0], r[1]): r[5] for r in out}
        tiers = {
            "paper tier as printed": "HBF-2 as printed",
            "paper tier, full correction": "HBF-2 corrected",
            "4H+4F (HBFSim stack)": "4H+4F",
        }
        write_table(
            "t_media_wide",
            ["Tier"] + list(TRACES),
            [
                [name] + [cells.get((tier, t), "") for t in TRACES]
                for tier, name in tiers.items()
            ],
        )
        write_table(
            "t_media_sweep",
            [
                "tier",
                "trace",
                "load",
                "E2E slow (s)",
                "E2E fast (s)",
                "change",
                "exposed fraction f",
            ],
            out,
        )
    return out


def table_paper_fix(rows):
    """HBF-2 over SSD12 as printed and with each correction added in turn."""
    pairs = [
        ("as printed", "E1", "paper-SSD12", "paper-HBF2"),
        ("rank share", "E1C", "paper-SSD12-rank", "paper-HBF2-rank"),
        ("+ batched I/O", "E1C", "paper-SSD12-rank-batch", "paper-HBF2-rank-batch"),
        (
            "+ access path",
            "E1C",
            "paper-SSD12-rank-batch-path",
            "paper-HBF2-rank-batch-path",
        ),
        (
            "+ device model",
            "E1C",
            "paper-SSD12-rank-batch-device",
            "paper-HBF2-rank-batch-device",
        ),
    ]
    out = []
    for label, experiment, ssd_name, hbf_name in pairs:
        caps = capacity_table(rows, experiment, (ssd_name, hbf_name))
        for trace in TRACES:
            ssd_cap, hbf_cap = caps.get((ssd_name, trace)), caps.get((hbf_name, trace))
            ratios = in_slo_e2e_ratios(rows, experiment, ssd_name, hbf_name, trace)
            if ssd_cap and hbf_cap:
                out.append(
                    [
                        label,
                        trace,
                        f"{statistics.fmean(ratios):.2f}" if ratios else "n/a",
                        f"{hbf_cap[0] / ssd_cap[0]:.2f}",
                    ]
                )
    if out:
        write_table(
            "t_paper_fix",
            ["accounting", "trace", "E2E ratio (loads in SLO)", "SLO capacity ratio"],
            out,
        )
        # Compact view for the report: one row per accounting step, each
        # trace as "E2E ratio / capacity ratio".
        cells = {(r[0], r[1]): f"{r[2]} / {r[3]}" for r in out}
        steps = ["as printed", "rank share", "+ batched I/O", "+ device model"]
        names = {
            "rank share": "+ per-rank tier",
            "+ device model": "+ access path and device model",
        }
        write_table(
            "t_paper_fix_wide",
            ["Correction"] + list(TRACES),
            [
                [names.get(step, step)] + [cells.get((step, t), "") for t in TRACES]
                for step in steps
            ],
        )
    return out
