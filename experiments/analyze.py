"""Tables, figures and paper macros from experiments/results/summary.csv (the last step of the pipeline).

    python experiments/summarize.py && python experiments/analyze.py

The analysis lives in the ``analysis`` package; ``main(figs=..., tables=...)`` redirects the output.
"""

from analysis import main

if __name__ == "__main__":
    # use the default figure and table directories for the paper build
    main()
