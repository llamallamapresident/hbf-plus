"""The analysis flow: summary.csv -> one module per result category -> tables, Figure 1 and numbers.tex.

``main`` runs the categories in the order of the paper's evaluation and writes every macro they return.
"""

from __future__ import annotations

from pathlib import Path

# ``common`` selects the Agg backend, so it is imported before any module that imports pyplot.
from . import common
from . import agents, cost, moe, package, reproduction, robustness, step_cost, writes


# write numbers.tex, the paper's macros
def write_numbers(values: dict) -> None:
    """numbers.tex: one LaTeX macro per value, \\newcommand{\\NAME}{value}."""
    lines = ["\\newcommand{\\" + k + "}{" + v + "}" for k, v in values.items()]
    (common.TABLES / "numbers.tex").write_text("\n".join(lines) + "\n")


# generate figures, tables, and macros from summary rows
def main(figs: Path | str | None = None, tables: Path | str | None = None) -> dict:
    """Write every table, Figure 1 and numbers.tex; ``figs`` and ``tables`` redirect the output."""
    if figs is not None:
        common.FIGS = Path(figs)
    if tables is not None:
        common.TABLES = Path(tables)
    rows = common.load_rows()
    caps, async_caps = package.capacities(rows)  # drop-in and background-write capacity
    values = reproduction.results(rows)  # 1: HBF-2 against SSD12
    values.update(package.results(rows, caps, async_caps))  # 2: packages, Figure 1
    values.update(writes.results(rows))  # 3: write policies and endurance
    values.update(cost.results(rows, caps, async_caps))  # 4: DRAM and cost
    values.update(step_cost.results(rows))  # 5: fixed step cost
    values.update(robustness.results(rows, caps, async_caps))  # 6: robustness
    values.update(agents.results(rows))  # 7: agents and public traces
    values.update(moe.results(rows))  # 8: MoE weights in HBF
    write_numbers(values)
    print(values)
    print("figures ->", common.FIGS, "tables ->", common.TABLES)
    return values
