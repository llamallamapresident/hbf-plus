"""Figures and tables from experiments/results/summary.csv.

    python experiments/summarize.py && python experiments/analyze.py

Writes PDF and PNG figures to experiments/figures/ and CSV and LaTeX tables to
experiments/tables/. The analysis lives in the ``analysis`` package next to
this script, and ``main(figs=..., tables=...)`` redirects the output.
"""

from analysis import main

if __name__ == "__main__":
    main()
