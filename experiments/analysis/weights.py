"""Weights in HBF and expert placement, from the final runs' coverage experiments.

* ``table_dense_weights``: Qwen3-32B's SLO capacity with half or all of its
  feed-forward weights in HBF (E6D), and all of them without prefetch (E6P),
  over the same system with none (E2), with drop-in saves.
* ``table_moe_prefetch``: Qwen3-235B's mean time between tokens with weight
  prefetch off (E6P) and on (E6), write-back with reuse.
* ``table_expert_skew``: rank imbalance (the busiest GPU's routed tokens over
  the mean) and mean time between tokens on 8H+SSD4 for each placement, from
  Zipf 1 routing (E6) to Zipf 2 (E6Z), and with 8 to 64 EPLB copies (E6, E6R).
* ``table_moe_hbf_skew``: 4H+4F with none, half or all of its routed experts
  in HBF across Zipf exponents 1 to 2 (E6Z).
"""

from __future__ import annotations

from .common import TRACES, capacity_table, num, round_up, select, write_table
from .coverage import ratio_row

DENSE_SYSTEMS = ("4H+4F", "8H+4F", "2H+6F")
DENSE_ARMS = (
    ("E6D", "w50", "half in HBF"),
    ("E6D", "w100", "all in HBF"),
    ("E6P", "w100-noprefetch", "all in HBF, no prefetch"),
)
MOE = "qwen3-235b"


def table_dense_weights(rows):
    """Dense weights in HBF over none; returns ratios by (system, label)."""
    control = capacity_table(rows, "E2", DENSE_SYSTEMS)
    out, found = [], {}
    for system in DENSE_SYSTEMS:
        for experiment, label, text in DENSE_ARMS:
            cells = select(rows, experiment=experiment, label=label)
            arm = capacity_table(cells, experiment, (system,))
            row, values = ratio_row([system, text], arm, system, control, system)
            if set(row[2:]) != {"n/a"}:
                out.append(row)
                found[(system, label)] = values
    write_table(
        "t_dense_weights",
        ["System", "Feed-forward weights", *TRACES, "Geometric mean"],
        out,
        tex=False,
    )
    return found


def tbt_ms(row) -> float:
    return 1000 * num(row["tbt_mean_s"])


def table_moe_prefetch(rows):
    """Mean time between tokens with prefetch off over on; returns the ratios."""
    out, ratios = [], []
    off = select(rows, experiment="E6P", model=MOE)
    for r in sorted(off, key=lambda r: (r["system"], r["label"], num(r["load"]))):
        on = select(
            rows,
            experiment="E6",
            model=MOE,
            system=r["system"],
            label=r["label"].removesuffix("-noprefetch"),
            load=r["load"],
        )
        if not on:
            continue
        value = tbt_ms(r) / tbt_ms(on[0])
        ratios.append(value)
        out.append(
            [
                r["system"],
                r["label"].removesuffix("-noprefetch"),
                r["load"],
                f"{tbt_ms(on[0]):.1f}",
                f"{tbt_ms(r):.1f}",
                f"{value:.3f}",
            ]
        )
    write_table(
        "t_moe_prefetch",
        [
            "System",
            "Experts in HBF",
            "Load",
            "Time between tokens, prefetch (ms)",
            "Time between tokens, no prefetch (ms)",
            "Ratio",
        ],
        out,
        tex=False,
    )
    return ratios


def zipf_of(label: str) -> str:
    """Zipf exponent of an E6, E6Z or E6R label; "measured" for the profile."""
    return label.rsplit("zipf", 1)[1] if "zipf" in label else "measured"


def table_expert_skew(rows):
    """Placement under heavier skew and more copies on 8H+SSD4."""
    arms = []
    for r in select(rows, experiment="E6", model=MOE, system="8H+SSD4"):
        if r["label"].startswith("place-"):
            strategy = r["label"].removeprefix("place-").split("-")[0]
            copies = "8" if strategy == "eplb" else ""
            arms.append((strategy, copies, zipf_of(r["label"]), r))
    for r in select(rows, experiment="E6Z", model=MOE, system="8H+SSD4"):
        strategy = r["label"].removeprefix("place-").split("-")[0]
        copies = "8" if strategy == "eplb" else ""
        arms.append((strategy, copies, zipf_of(r["label"]), r))
    for r in select(rows, experiment="E6R", model=MOE):
        copies = r["label"].removeprefix("eplb").split("-")[0]
        arms.append(("eplb", copies, zipf_of(r["label"]), r))
    arms.sort(
        key=lambda a: (
            -1.0 if a[2] == "measured" else float(a[2]),
            a[0],
            int(a[1] or 0),
            num(a[3]["load"]),
        )
    )
    out = [
        [
            strategy,
            copies or "n/a",
            zipf,
            r["load"],
            f"{num(r['moe_rank_imbalance']):.3f}",
            f"{tbt_ms(r):.1f}",
            f"{num(r['slo_pct']):.1f}",
        ]
        for strategy, copies, zipf, r in arms
    ]
    write_table(
        "t_expert_skew",
        [
            "Placement",
            "EPLB copies",
            "Zipf exponent",
            "Load",
            "Rank imbalance",
            "Time between tokens (ms)",
            "Requests in SLO (%)",
        ],
        out,
        tex=False,
    )
    return arms


def table_moe_hbf_skew(rows):
    """4H+4F's experts in HBF across Zipf exponents (E6Z)."""
    cells = select(rows, experiment="E6Z", model=MOE, system="4H+4F")
    by = {(zipf_of(r["label"]), r["load"], r["label"].split("-")[0]): r for r in cells}
    out = []
    for zipf, load in sorted(
        {(z, l) for z, l, _ in by}, key=lambda k: (float(k[0]), num(k[1]))
    ):
        line = [zipf, load]
        for share in ("w0", "w50", "w100"):
            r = by.get((zipf, load, share))
            line.append(f"{tbt_ms(r):.1f}" if r else "n/a")
        out.append(line)
    write_table(
        "t_moe_hbf_skew",
        [
            "Zipf exponent",
            "Load",
            "Time between tokens, none in HBF (ms)",
            "Half in HBF (ms)",
            "All in HBF (ms)",
        ],
        out,
        tex=False,
    )
    return by


def weight_numbers(rows):
    """Write the weight and placement tables and return the report's macros."""
    dense = table_dense_weights(rows)
    prefetch = table_moe_prefetch(rows)
    arms = table_expert_skew(rows)
    skew = table_moe_hbf_skew(rows)
    values = {}
    four = dense.get(("4H+4F", "w100"))
    if four:
        losses = [1 - v for v in four]
        values["DENSEWEIGHTLOSS"] = (
            f"{100 * min(losses):.0f} to {100 * max(losses):.0f}\\%"
        )
    if prefetch:
        worst = 100 * max(abs(v - 1) for v in prefetch)
        values["MOEPREFETCH"] = f"{round_up(worst, 1):.1f}\\%"
    changes = [
        abs(off / on - 1)
        for system in DENSE_SYSTEMS
        for off, on in zip(
            dense.get((system, "w100-noprefetch"), []), dense.get((system, "w100"), [])
        )
    ]
    if changes:
        values["DENSEPREFETCH"] = f"{round_up(100 * max(changes), 1):.1f}\\%"
    values.update(skew_numbers(arms, skew))
    return values


def skew_numbers(arms, skew, load=0.5):
    """Macros for EPLB's copies and skew and 4H+4F's half-in-HBF slowdown."""
    values = {}
    copies = {
        int(c): tbt_ms(r)
        for s, c, z, r in arms
        if s == "eplb" and z == "measured" and num(r["load"]) == load
    }
    if 8 in copies and len(copies) > 1:
        values["EPLBEIGHT"] = f"{copies.pop(8):.1f}"
        more = [f"{copies[c]:.1f}" for c in sorted(copies)]
        values["EPLBMORE"] = ", ".join(more[:-1]) + " and " + more[-1]
    imbalance = {}
    for s, _, _, r in arms:
        imbalance.setdefault(s, []).append(num(r["moe_rank_imbalance"]))
    if {"eplb", "linear", "round_robin"} <= imbalance.keys():
        values["SKEWEPLB"] = f"{round_up(max(imbalance['eplb']), 3):.3f}"
        for s, name in (("linear", "SKEWLINEAR"), ("round_robin", "SKEWROUND")):
            values[name] = f"{min(imbalance[s]):.2f} to {max(imbalance[s]):.2f}"
    slow = {
        float(z): tbt_ms(r) / tbt_ms(skew[(z, l, "w0")])
        for (z, l, share), r in skew.items()
        if share == "w50" and num(l) == load and (z, l, "w0") in skew
    }
    if len(slow) > 1:
        values["HALFHBFLOW"] = f"{slow[min(slow)]:.2f}"
        values["HALFHBFHIGH"] = f"{slow[max(slow)]:.2f}"
    return values
