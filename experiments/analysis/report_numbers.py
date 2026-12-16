"""LaTeX macros for the numbers the report's text quotes (tables/numbers.tex)."""

from __future__ import annotations

import math
import statistics

from . import common, cost
from .common import SLO_SHARE, TRACES, capacity_table, num, select, slo_capacity
from .package import geo_ratio, geometric_mean, mean_ci, window_ratios
from .paper import in_slo_e2e_ratios, media_sweep
from .policies import LOW, policy_cell
from .token_cost import price

PCT = "\\%"


def price_swing(a, b):
    """Cost-per-token ratios at the ends of the HBF price sweep, in words."""
    lo, hi = sorted((a, b))
    if hi < 1:
        return f"{100 * (1 - hi):.0f} to {100 * (1 - lo):.0f}{PCT} less"
    if lo > 1:
        return f"{100 * (lo - 1):.0f} to {100 * (hi - 1):.0f}{PCT} more"
    return f"between {100 * (1 - lo):.0f}{PCT} less and {100 * (hi - 1):.0f}{PCT} more"


def grid_bracket(rows, system, base="8H+SSD4"):
    """Capacity ratio over ``base`` allowed by the E2 grid alone, as text.

    Each trace's capacity lies inside the load step where the share in SLO
    first falls below 95%. The ends take the system's step ends over the
    base's opposite ends, as geometric means over the traces.
    """

    def step(name, trace):
        cells = select(rows, experiment="E2", system=name, trace=trace)
        pts = sorted((num(r["load"]), num(r["slo_pct"])) for r in cells)
        for (l0, s0), (l1, s1) in zip(pts, pts[1:]):
            if s0 >= SLO_SHARE > s1:
                return l0, l1
        return None

    lo, hi = [], []
    for trace in TRACES:
        a, b = step(system, trace), step(base, trace)
        if a and b:
            lo.append(a[0] / b[1])
            hi.append(a[1] / b[0])
    if not lo:
        return "n/a"
    return f"{geometric_mean(lo):.2f} to {geometric_mean(hi):.2f}"


def write_numbers(rows, caps, costs, fixes, async_caps=None, more=None):
    """LaTeX macros for the numbers the report's text quotes (tables/numbers.tex).

    ``more`` adds macros computed elsewhere (robust.robust_numbers).
    """
    pct = lambda v: f"{100 * v:.0f}" + PCT if not math.isnan(v) else "n/a"  # noqa: E731
    values = {}
    # Paper as printed, traceA, loads where both systems meet the SLO.
    ratios = in_slo_e2e_ratios(rows, "E1", "paper-SSD12", "paper-HBF2", "traceA")
    values["PAPERTRACEA"] = f"{statistics.fmean(ratios):.2f}" if ratios else "n/a"
    sweep = {(r[0], r[1]): r for r in media_sweep(rows)}
    printed = sweep.get(("paper tier as printed", "traceA"))
    fixed = sweep.get(("paper tier, full correction", "traceA"))
    values["MEDIAASPRINTED"] = printed[5].replace("%", PCT) if printed else "n/a"
    values["MEDIAFIXED"] = fixed[5].replace("%", PCT) if fixed else "n/a"
    values["PKGLOSS"] = pct(1 - geo_ratio(caps, "4H+SSD4"))
    values["MEDIAGAIN"] = pct(geo_ratio(caps, "8H+4F") - 1)
    values["SSDSIXTEENGAIN"] = pct(geo_ratio(caps, "8H+SSD16") - 1)
    values["HBFTWOLOSS"] = pct(1 - geo_ratio(caps, "4H+4F"))
    if async_caps:
        # Each relative to 8H+SSD4 with the same (asynchronous) saves.
        signed = lambda v: (  # noqa: E731
            f"{100 * v:+.0f}".replace("+", "").replace("-", "$-$") + PCT
        )
        values["ASYNCPKGLOSS"] = pct(1 - geo_ratio(async_caps, "4H+SSD4"))
        values["ASYNCHBFTWOLOSS"] = pct(1 - geo_ratio(async_caps, "4H+4F"))
        values["ASYNCMEDIAGAIN"] = signed(geo_ratio(async_caps, "8H+4F") - 1)
        values["ASYNCSSDSIXTEEN"] = signed(geo_ratio(async_caps, "8H+SSD16") - 1)
        # 8H+SSD4 with asynchronous saves over 8H+SSD4 with drop-in.
        base_async = {
            ("8H+SSD4 async", t): async_caps[("8H+SSD4", t)]
            for t in TRACES
            if ("8H+SSD4", t) in async_caps
        }
        values["ASYNCBASEGAIN"] = pct(
            geo_ratio({**caps, **base_async}, "8H+SSD4 async") - 1
        )
        values["ASYNCRATIO"] = f"{costs.get('extra', {}).get('async_ratio', 1.0):.2f}"
        values["ASYNCHALFHBF"] = pct(1 - geo_ratio(async_caps, "4H+4F", base="8H+4F"))
    # Halving HBM with either flash tier (4H+SSD4 over 8H+SSD4, 4H+4F over 8H+4F), under both write timings.
    halves = [1 - geo_ratio(caps, "4H+SSD4"), 1 - geo_ratio(caps, "4H+4F", base="8H+4F")]
    if async_caps:
        halves += [
            1 - geo_ratio(async_caps, "4H+SSD4"),
            1 - geo_ratio(async_caps, "4H+4F", base="8H+4F"),
        ]
    halves = [h for h in halves if not math.isnan(h)]
    values["HALFHBMLOSS"] = (
        f"{100 * min(halves):.0f} to {100 * max(halves):.0f}{PCT}" if halves else "n/a"
    )
    base =[caps[("8H+SSD4", t)][0] for t in TRACES if ("8H+SSD4", t) in caps]
    values["BASECAPS"] = (
        ", ".join(f"{v:.3g}" for v in base[:-1]) + f" and {base[-1]:.3g}"
        if len(base) > 1
        else "n/a"
    )
    windows = select(rows, experiment="WINDOWS")
    for name, system in (("WINFOURFOUR", "4H+4F"), ("WINEIGHTFOUR", "8H+4F")):
        mean, half = mean_ci(window_ratios(windows, system, "1"))
        values[name] = (
            f"{100 * abs(mean - 1):.0f}{PCT} ($\\pm${100 * half:.0f}{PCT})"
            if not math.isnan(mean)
            else "n/a"
        )
    for name, system in (("ASYNCSSD", "8H+SSD4"), ("ASYNCHBF", "8H+4F")):
        cell = policy_cell(rows, system, "async", "traceA", LOW["traceA"])
        values[name] = f"{num(cell['e2e_mean_s']):.2f}\\,s" if cell else "n/a"
    # The reuse-aware write cut over every E3 system, trace and policy.
    cuts = []
    for system in ("8H+SSD4", "4H+4F", "8H+4F"):
        for trace in TRACES:
            base = policy_cell(rows, system, "dropin", trace, LOW[trace])
            for policy in ("selective", "writeback-reuse"):
                cell = policy_cell(rows, system, policy, trace, LOW[trace])
                if base and cell and num(base["flash_write_bytes"]) > 0:
                    written = num(cell["flash_write_bytes"])
                    cuts.append(1 - written / num(base["flash_write_bytes"]))
    values["WRITECUT"] = (
        f"{100 * min(cuts):.0f} to {100 * max(cuts):.0f}{PCT}" if cuts else "n/a"
    )
    moe = select(rows, experiment=lambda e: e in ("E6", "E6B"), model="qwen3-235b")

    def moe_cap(system, label):
        pts = [
            (num(r["load"]), num(r["slo_pct"]))
            for r in select(moe, system=system, label=label)
        ]
        return slo_capacity(pts)[0] if pts else math.nan

    values["MOEPKG"] = pct(1 - moe_cap("4H+4F", "w0") / moe_cap("8H+SSD4", "w0"))
    values["MOEPKGSSD"] = pct(1 - moe_cap("4H+SSD4", "w0") / moe_cap("8H+SSD4", "w0"))
    values["MOECONSHBM"] = (
        f"{moe_cap('4H+4F-consensus', 'w100') / moe_cap('4H+4F', 'w0'):.2f}"
    )
    # A node with no offload tier (NOTIER) over 8H+SSD4 on E2's grid.
    notier = capacity_table(rows, "NOTIER", ["8H"], policy="off")
    values["NOTIERGAIN"] = pct(geo_ratio({**caps, **notier}, "8H") - 1)
    # WIDTH: capacity lost by 4H+SSD4 against 8H+SSD4 at width 1 on traceA and
    # coder, per write timing. A node's SLO share at a load pools replicas 0
    # to 2 by requests, at loads where all three ran.
    def width_cap(trace, system, policy):
        by_load = {}
        for r in select(rows, experiment="WIDTH", trace=trace, system=system, policy=policy):
            by_load.setdefault(num(r["load"]), []).append((num(r["slo_pct"]), num(r["requests"])))
        pts = [(x, sum(s * n for s, n in v) / sum(n for _, n in v)) for x, v in by_load.items() if len(v) == 3]
        return slo_capacity(pts)[0] if pts else math.nan

    for name, policy in (("WIDTHLOSS", "dropin"), ("ASYNCWIDTHLOSS", "async")):
        loss = [1 - width_cap(t, "4H+SSD4", policy) / width_cap(t, "8H+SSD4", policy) for t in ("traceA", "coder")]
        values[name] = "n/a" if any(map(math.isnan, loss)) else f"{100 * min(loss):.0f} to {pct(max(loss))}"
    # ROOMBW: on traceA (drop-in, loads 0.05 apart) the half package's loss
    # against 8H+SSD4, and the losses of HBM bandwidth alone and KV room alone.
    roombw = capacity_table(
        rows, "ROOMBW", ["8H+SSD4", "4H+SSD4", "8H+SSD4bw400", "4H+SSD4bw800"], traces=("traceA",)
    )
    bracketed = {s: c for (s, _), (c, censored, _) in roombw.items() if not censored}
    for name, system in (
        ("ROOMBWPKGLOSS", "4H+SSD4"),
        ("BWONLYLOSS", "8H+SSD4bw400"),
        ("ROOMONLYLOSS", "4H+SSD4bw800"),
    ):
        ok = system in bracketed and "8H+SSD4" in bracketed
        values[name] = f"{100 * (1 - bracketed[system] / bracketed['8H+SSD4']):.1f}{PCT}" if ok else "n/a"
    values["GRIDMEDIA"] = grid_bracket(rows, "8H+4F")
    values["GRIDPKG"] = grid_bracket(rows, "4H+SSD4")
    eight = costs.get("rows", {}).get("8H+4F")
    values["BREAKEVEN"] = "\\$" + (eight[3] if eight else "n/a")
    extra = costs.get("extra", {})
    for key, name in (("equal", "BREAKEVENEQUAL"), ("rental", "BREAKEVENRENTAL")):
        values[name] = "\\$" + price(extra[key]) if key in extra else "n/a"
    gpu = cost.GPU_HOUR_USD * cost.AMORTIZE_YEARS * cost.HOURS_PER_YEAR
    values["GPUFIVEYEARS"] = f"\\${1000 * round(gpu / 1000):,}".replace(",", "{,}")
    stacks = 4 * cost.HBF_STACK_GB * cost.HBF_CENTRAL_USD_PER_GB
    values["HBFFOURSTACKS"] = f"\\${100 * round(stacks / 100):,}".replace(",", "{,}")
    ends = costs.get("ends", {}).get("8H+4F")
    values["PRICESWING"] = price_swing(*ends) if ends else "n/a"
    # Range of the 8H+4F break-even price over every GPU, SSD and HBM3e price
    # of the sensitivity grid (token_cost.table_cost_sensitivity).
    points = costs.get("sensitivity") or {}
    dollars = lambda p: f"\\${price(p)}" if p > 0 else "no price"  # noqa: E731
    for name, policy in (("SENSDROPIN", "dropin"), ("SENSASYNC", "async")):
        found = [
            p
            for (pol, system, *_), (p, _) in points.items()
            if pol == policy and system == "8H+4F"
        ]
        values[name] = (
            f"{dollars(min(found))} to {dollars(max(found))}" if found else "n/a"
        )
    by_trace = {r[1]: r for r in fixes if r[0] == "+ device model"}
    a = by_trace.get("traceA")
    values["COMPAREFIXED"] = f"{a[2]} times" if a else "n/a"
    caps_fixed = [(t, num(r[3])) for t, r in by_trace.items()]
    lower = [f"{t} {100 * (1 - c):.0f}{PCT} lower" for t, c in caps_fixed if c < 0.995]
    higher = [
        f"{t} {100 * (c - 1):.0f}{PCT} higher" for t, c in caps_fixed if c > 1.005
    ]
    values["COMPARECAP"] = ", ".join(lower + higher) or "n/a"
    values.update(more or {})
    lines = ["\\newcommand{\\" + k + "}{" + v + "}" for k, v in values.items()]
    (common.TABLES / "numbers.tex").write_text("\n".join(lines) + "\n")
    return values
