"""experiments/demo.py rebuilds three paper numbers from the committed rows."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import demo  # noqa: E402


def test_paper_numbers_match_numbers_tex(capsys):
    demo.part_paper_numbers()
    out = capsys.readouterr().out
    assert "mean of the kept ratios = 1.2216" in out
    assert "\\newcommand{\\PAPERTRACEA}{1.22}" in out
    assert "= 1.5507 times traceA's rate" in out
    assert "9.27 requests/s" in out
    assert "geometric mean 1.1288, a gain of 12.9%" in out
    assert "\\newcommand{\\MEDIAGAIN}{13\\%}" in out


def test_demo_cells_reuse_the_windows_cells():
    cells = demo.demo_cells()
    windows = [c["id"] for c in cells if c["experiment"] == "WINDOWS"]
    assert windows == [
        "qwen3-32b_traceA_w0_x1.5_8HpSSD4_dropin",
        "qwen3-32b_traceA_w0_x1.5_8Hp4F_dropin",
        "qwen3-32b_traceA_w0_x1.5_4HpSSD4_dropin",
    ]
