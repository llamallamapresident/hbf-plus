"""Figures and tables from experiments/results/summary.csv.

``main`` writes PDF figures to experiments/figures/ (with PNG copies of the
README's figures) and CSV tables to experiments/tables/ (with LaTeX copies of
the report's tables). Every figure uses one y-axis, the same
categorical colors in a fixed order per system (never cycled), and marker
shapes as a second cue. ``experiments/analyze.py`` runs it, and the package
expects ``experiments/`` on ``sys.path`` because the public-trace analyses
read ``matrix.EXTERNAL``.

Modules by experiment: ``paper`` (E1, E1C, E1M), ``package`` (E2, E2B,
WINDOWS), ``policies`` (E3, E4), ``device`` (E5, ABL, BLOCK), ``moe`` (E6,
E6B), ``traces`` (CALX, X1, X2), ``robust`` (AGX, MEAS, MEASA),
``splits`` (E2S, E3CS), ``token_cost`` (cost per token and its price
sensitivity, priced by ``cost``), the final runs' coverage experiments in
``coverage`` (DRAM, BUDGET, AGXW, E4D), ``weights`` (E6D, E6P, E6Z, E6R)
and ``scenario_sets`` (SCEN, TORNADO), ``ranges`` (each headline result's
floor, ceiling and center), ``dram_cost`` (host DRAM against HBF per token),
``step_cost`` (FIXED: the step-cost profiles), and ``report_numbers``
(numbers.tex).
"""

from __future__ import annotations

from pathlib import Path

# ``common`` selects the Agg backend, so it is imported before any module that
# imports pyplot.
from . import common
from .coverage import coverage_numbers
from .device import fig_sensitivity, table_ablation, table_block, table_presets
from .moe import fig_moe
from .package import (
    fig_capacity,
    fig_load_curves,
    fig_windows,
    table_capacity_policies,
)
from .paper import fig_paper, media_sweep, table_paper_fix
from .policies import fig_endurance, fig_eviction, fig_policies, table_traffic
from .ranges import range_figures
from .report_numbers import write_numbers
from .robust import robust_numbers, table_closed_loop, table_measured
from .scenario_sets import scenario_numbers
from .splits import table_splits
from .dram_cost import table_dram_cost
from .step_cost import table_step_cost
from .token_cost import fig_cost, table_cost_sensitivity
from .traces import fig_traces, table_trace_policies, trace_stats_table
from .weights import weight_numbers


def main(figs: Path | str | None = None, tables: Path | str | None = None) -> None:
    """Write every figure and table and print the report's numbers.

    ``figs`` and ``tables`` replace the experiments/figures and
    experiments/tables output directories.
    """
    if figs is not None:
        common.FIGS = Path(figs)
    if tables is not None:
        common.TABLES = Path(tables)
    rows = common.load_rows()
    fig_paper(rows)
    media_sweep(rows)
    fixes = table_paper_fix(rows) or []
    caps = fig_capacity(rows)
    async_caps = table_capacity_policies(rows, caps)
    fig_load_curves(rows)
    fig_policies(rows)
    table_traffic(rows)
    fig_endurance(rows)
    fig_eviction(rows)
    fig_sensitivity(rows)
    fig_moe(rows)
    fig_windows(rows)
    costs = fig_cost(rows, caps, async_caps)
    if costs:
        costs["sensitivity"] = table_cost_sensitivity(caps, async_caps)
    ranges = range_figures(rows, caps, async_caps, (costs or {}).get("sensitivity"))
    table_ablation(rows)
    table_block(rows)
    fig_traces(rows)
    table_trace_policies(rows)
    table_presets(rows)
    trace_stats_table()
    robust = robust_numbers(table_closed_loop(rows), table_measured(rows))
    robust.update(table_splits(rows))
    robust.update(coverage_numbers(rows))
    robust.update(weight_numbers(rows))
    robust.update(scenario_numbers(rows))
    robust.update(table_dram_cost(rows, caps, async_caps))
    robust.update(table_step_cost(rows))
    robust.update(ranges)
    print(write_numbers(rows, caps, costs, fixes, async_caps, robust))
    print("figures ->", common.FIGS, "tables ->", common.TABLES)
