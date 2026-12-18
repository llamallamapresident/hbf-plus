"""experiments/demo.py: the hand arithmetic, the cells it runs and the paper numbers it rebuilds."""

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


def test_drop_in_cells_at_a_stored_load_are_the_windows_cells():
    cells = demo.demo_cells(1.5)
    windows = [c["id"] for c in cells if c["experiment"] == "WINDOWS"]
    assert windows == ["qwen3-32b_traceA_w0_x1.5_8HpSSD4_dropin", "qwen3-32b_traceA_w0_x1.5_8Hp4F_dropin"]
    assert all(c["experiment"] == "DEMO" for c in demo.demo_cells(1.2))


def test_full_cells_bracket_each_committed_crossing():
    cells = demo.full_cells()
    assert len(cells) == 16 and all(c.get("full_trace") for c in cells)
    ids = {c["id"] for c in cells}
    # 8H+SSD4 drop-in crosses 95% between loads 1.5 (100%) and 1.75 (75.3%)
    assert {"qwen3-32b_traceA_wfull_x1.5_8HpSSD4_dropin", "qwen3-32b_traceA_wfull_x1.75_8HpSSD4_dropin"} <= ids


def test_full_capacity_ratios_from_committed_rows(capsys):
    rows = demo.load_rows()
    demo.show_full([demo.select(rows, experiment=c["experiment"], cell=c["id"])[0] for c in demo.full_cells()])
    out = capsys.readouterr().out
    assert "8H+4F     10.74 requests/s  ratio 1.158  (committed rows: 1.158)" in out
    assert "4H+SSD4    7.76 requests/s  ratio 0.837" in out
    assert "8H+4F     10.79 requests/s  ratio 1.006" in out
    assert "columns differ" not in out


def test_kv_bytes_per_token_by_hand():
    # Qwen3-32B: K and V, 64 layers, 8 KV heads, 128 values, 2 bytes (bf16), over 8 GPUs
    assert demo.kv_bytes_per_token_per_gpu() == 2 * 64 * 8 * 128 * 2 // 8 == 32_768


def test_write_rate_per_gpu_by_hand():
    # four 6.75 GB/s drives shared by eight GPUs, and four 14 GB/s HBF stacks on each GPU
    assert demo.write_rate_per_gpu("8H+SSD4")[0] == 4 * 6.75e9 / 8
    assert demo.write_rate_per_gpu("8H+4F")[0] == 4 * 14e9
