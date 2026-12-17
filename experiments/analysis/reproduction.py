"""Category 1: HBF Sucks?'s HBF-2 against SSD12, as printed and with each correction (E1, E1C, E1M).

Writes t_paper_fix and t_media_sweep; returns PAPERTRACEA, MEDIAASPRINTED, MEDIAFIXED, COMPAREFIXED, COMPARECAP.
"""

from __future__ import annotations

import statistics

from .common import SLO_PERCENT, TRACES, capacity_table, num, select, write_table

PCT = "\\%"
MEDIA_FACTOR = 3.75  # the media sweep's latency step, 30 us over 8 us
# (label, experiment, fast system, slow system) of each media-latency sweep.
SWEEPS = (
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
)
# (label, experiment, SSD12 system, HBF-2 system): the corrections added in turn.
CORRECTIONS = (
    ("as printed", "E1", "paper-SSD12", "paper-HBF2"),
    ("rank share", "E1C", "paper-SSD12-rank", "paper-HBF2-rank"),
    ("+ batched I/O", "E1C", "paper-SSD12-rank-batch", "paper-HBF2-rank-batch"),
    ("+ access path", "E1C", "paper-SSD12-rank-batch-path", "paper-HBF2-rank-batch-path"),
    (
        "+ device model",
        "E1C",
        "paper-SSD12-rank-batch-device",
        "paper-HBF2-rank-batch-device",
    ),
)


def in_slo_e2e_ratios(rows, experiment, ssd_name, hbf_name, trace):
    """HBF over SSD mean end-to-end latency at each load where both meet the SLO."""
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
        assert len(base) == 1, (experiment, ssd_name, trace, cell["load"], len(base))
        if (
            num(base[0]["slo_pct"]) >= SLO_PERCENT
            and num(cell["slo_pct"]) >= SLO_PERCENT
        ):
            ratios.append(num(cell["e2e_mean_s"]) / num(base[0]["e2e_mean_s"]))
    return ratios


def sweep_row(label, trace, fast, slow):
    """One t_media_sweep row: the latency change and the exposed fraction f.

    f = (dT / T) / (1 - 1/k) (HBF Sucks? Eq. 7), T the slow medium's mean latency.
    """
    tf, ts = num(fast["e2e_mean_s"]), num(slow["e2e_mean_s"])
    change = (ts - tf) / ts
    f = change / (1 - 1 / MEDIA_FACTOR)
    return [
        label,
        trace,
        fast["load"],
        f"{ts:.2f}",
        f"{tf:.2f}",
        f"{100 * change:.1f}%",
        f"{100 * f:.1f}%",
    ]


def media_sweep(rows):
    """t_media_sweep: how much a 3.75x faster flash medium changes mean latency."""
    out = []
    for label, experiment, fast_name, slow_name in SWEEPS:
        for trace in TRACES:
            fast = select(rows, experiment=experiment, system=fast_name, trace=trace)
            slow = select(rows, experiment=experiment, system=slow_name, trace=trace)
            if fast and slow:
                out.append(sweep_row(label, trace, fast[0], slow[0]))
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
    """t_paper_fix: HBF-2 over SSD12 in latency and capacity, per correction and trace."""
    out = []
    for label, experiment, ssd_name, hbf_name in CORRECTIONS:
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
    write_table(
        "t_paper_fix",
        ["accounting", "trace", "E2E ratio (loads in SLO)", "SLO capacity ratio"],
        out,
    )
    return out


def media_macros(sweep):
    """MEDIAASPRINTED, MEDIAFIXED: traceA's latency change before and after the corrections."""
    by = {(r[0], r[1]): r for r in sweep}
    printed = by.get(("paper tier as printed", "traceA"))
    fixed = by.get(("paper tier, full correction", "traceA"))
    return {
        "MEDIAASPRINTED": printed[5].replace("%", PCT) if printed else "n/a",
        "MEDIAFIXED": fixed[5].replace("%", PCT) if fixed else "n/a",
    }


def correction_macros(fixes):
    """COMPAREFIXED, COMPARECAP: the fully corrected HBF-2 over SSD12."""
    by_trace = {r[1]: r for r in fixes if r[0] == "+ device model"}
    a = by_trace.get("traceA")
    caps = [(t, num(r[3])) for t, r in by_trace.items()]
    lower = [f"{t} {100 * (1 - c):.0f}{PCT} lower" for t, c in caps if c < 0.995]
    higher = [f"{t} {100 * (c - 1):.0f}{PCT} higher" for t, c in caps if c > 1.005]
    return {
        "COMPAREFIXED": f"{a[2]} times" if a else "n/a",
        "COMPARECAP": ", ".join(lower + higher) or "n/a",
    }


def results(rows):
    """Write this category's tables; return its macros."""
    ratios = in_slo_e2e_ratios(rows, "E1", "paper-SSD12", "paper-HBF2", "traceA")
    values = {"PAPERTRACEA": f"{statistics.fmean(ratios):.2f}" if ratios else "n/a"}
    values.update(media_macros(media_sweep(rows)))
    values.update(correction_macros(table_paper_fix(rows)))
    return values
