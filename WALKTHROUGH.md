# Walkthrough

This page explains how the simulator works, what hbf-plus adds to it, and how a number in the paper ("HBF Might Not Suck") is made and checked.
[README.md](README.md) has the setup and the commands; [experiments/README.md](experiments/README.md) has every experiment's design.

## How TokenSim works

TokenSim is a discrete-event simulator of LLM serving, built on SimPy.
It never runs a model: it prices each step of the serving engine from the model's dimensions and a hardware description, and advances a simulated clock.

- **Workload** (`TokenSim/workload/`): requests arrive at the trace's timestamps, each with an input length, an output length and `hash_ids`, one id per 16-token block of the prompt.
  Two requests with the same leading ids share that prefix.
- **Scheduler** (`TokenSim/llm/llm_scheduler.py`, `paged_scheduling.py`): a vLLM-V1-style loop that fills each step with prefill chunks and decode tokens up to `max_num_batched_tokens`, pauses requests when KV memory runs out and resumes them later.
- **KV cache** (`TokenSim/block/`): paged blocks on the GPU with prefix reuse by block hash.
- **Step time** (`TokenSim/latency/`): each step is a list of operators (GEMMs, attention, elementwise, all-reduces).
  The analytical backend prices each as bytes over HBM bandwidth times an efficiency, or compute time when that is longer, plus kernel launch and step overhead.
  The table backend looks the same operators up in measured vLLM, SGLang or TensorRT-LLM tables.
- **Parallelism and communication** (`TokenSim/comm/`, `data/topologies/`): collectives are priced from the cluster's link hierarchy.
  A tensor-parallel group is simulated through its rank 0, which stands for all eight GPUs.
- **KV offload** (`TokenSim/kv_transfer/`, `TokenSim/mooncake/`): a connector saves new KV blocks to a Mooncake-style store and loads prefix hits back, with memory and disk tiers behind it.
- **Results** (`TokenSim/reporting/`): per-request TTFT, time between tokens and end-to-end latency, throughput, cache hits and store counters, written as `result_<qps>.json`.

Upstream's HBF branch (`ca65c0c`) adds an HBF storage plugin (`examples/storage/hbf/`) that the store uses as its disk tier.

## What hbf-plus adds

Every addition is an option whose default reproduces upstream TokenSim.
[docs/report-map.md](docs/report-map.md) maps each one to its option, code, tests and documentation; the main pieces are these.

| Addition | Where |
|---|---|
| Flash device model: access path, queue depth, reads behind programs on planes, erase-unit reclaim, read reclaim, command credits | `TokenSim/mooncake/ssd.py`, `media_lanes.py`, `flash_log.py`, `flash_planes.py`, `TokenSim/kv_transfer/connectors/block_store/paths.py` (the access path), `examples/storage/hbf/tokensim_hbf/` |
| Batched I/O: a request's blocks form one I/O | `TokenSim/mooncake/media_lanes.py` (`batch`, `_service`, `_book_lane`); the `batch_io` option |
| Eviction orders (LRU, FIFO, LFU, ARC, S3-FIFO) and second-hit admission, write budget | `TokenSim/hbfplus/eviction.py`, `admission.py` |
| Write path: drop-in, asynchronous with a 1 GiB buffer, write-back, write-back with reuse | `TokenSim/kv_transfer/connectors/block_store/`, `TokenSim/hbfplus/write_buffer.py` |
| MoE expert placement (EPLB) and weights held in HBF | `TokenSim/hbfplus/moe.py`, `deepseek_eplb.py`, `weights.py`, `shared_stacks.py` |
| Measured B200 all-reduce and fixed step-cost profiles | `data/topologies/` (`hgx_b200_8x_xdr_measured`), `TokenSim/hbfplus/step_cost.py`, `data/step_costs/` |
| Device presets: HBFSim's stack, HBF Sucks?'s, the KIOXIA CM7-V, CXL DRAM | `examples/storage/hbf/tokensim_hbf/presets.py` |

The three corrections to TokenSim-HBF that the paper lists live in `experiments/systems.py`: each rank sees its 1/8 share of the tier (`as_printed=False`), `batch_io`, and the access path (the `path` piece of `device`).

## From a cell to a paper number

```text
matrix*.py -> cells -> run.py -> results/<exp>/<cell>/ -> summarize.py -> summary.csv -> analysis/ -> tables/, numbers.tex -> paper
```

1. **Cells.** `experiments/systems.py` names each hardware system, and `experiments/cells.py` builds a cell: one system, write policy, model, trace and load.
   Each experiment is a function in `experiments/matrix*.py` that returns its cells; `matrix.EXPERIMENTS` lists 4,083 of them.
2. **Run.** `experiments/run.py` writes a cell's inputs to `settings/` in its folder (`cell.json`, `cluster.json`, `kv_transfer.json`, `cmd.txt`), runs `benchmark.py`, and keeps `result.json`, `status.json` and `log.txt`.
   A load multiplies the trace's own arrival rate: timestamps are divided by it (except AGX, see category 7).
3. **Summarize.** `experiments/summarize.py` turns each folder into one row of `experiments/results/summary.csv` (4,081 rows): latency means and percentiles, the share of requests in SLO (`slo_pct`), and node-level flash traffic, wear life and power.
   Only rank 0 runs the KV connector, so node write volume is 8 times rank 0's.
4. **Analyze.** `experiments/analyze.py` reads `summary.csv` and runs one module of `experiments/analysis/` per result category; each writes its tables and returns its macros, and `numbers.tex` collects them as `\newcommand{\NAME}{value}`.
5. **Paper.** `experiments/tables/numbers.tex` holds every number the analysis computes, and [docs/report-map.md](docs/report-map.md#where-each-paper-number-comes-from) maps the paper's numbers to its macros or to the table that holds them, including the numbers the paper typed by hand.

A request meets the SLO when its TTFT is at most 2 s and its mean time between tokens at most 0.2 s (MLPerf's Llama-2-70B server limits); the public traces use 6 s and 0.175 s.
A load is sustained when 95% of requests meet it (90% on the public traces), and SLO capacity is the largest sustained load, interpolated linearly between grid loads (`slo_capacity` in `analysis/common.py`).
Capacity ratios divide by 8H+SSD4 on the same trace and average geometrically over traces (except AGX, one closed-loop trace, see category 7).

### Worked example: HBF-2 is 1.22 times slower than SSD12

The paper says that within the SLO, HBF Sucks?'s HBF-2 has 1.22 times SSD12's mean latency on traceA.
The macro is `\PAPERTRACEA`, written by `analysis/reproduction.py`.

1. The cells are E1's (`matrix.E1`): `paper-HBF2` and `paper-SSD12` as printed, on the full two-hour traceA, at loads 0.5 to 2.0.
2. `in_slo_e2e_ratios` takes every load where both systems have at least 95% of requests in SLO and divides HBF-2's `e2e_mean_s` by SSD12's.

| Load | HBF-2 mean (s) | SSD12 mean (s) | HBF-2 in SLO | Ratio |
|---|---|---|---|---|
| 0.5 | 5.289 | 4.279 | 99.91% | 1.2361 |
| 1.0 | 8.644 | 7.146 | 100.00% | 1.2096 |
| 1.25 | 11.537 | 9.464 | 100.00% | 1.2190 |
| 1.5 | 16.999 | 12.653 | 85.50% | excluded |

3. At 1.5x only 85.50% of HBF-2's requests meet the SLO, so that load and every higher one are left out.
4. The mean of the three ratios is 1.2216, printed with two decimals as `\newcommand{\PAPERTRACEA}{1.22}`.

Every other macro follows the same path: rows selected from `summary.csv`, a capacity or ratio computed by a named function, a format string, and a line in `numbers.tex`.

## How we know it works

- **Upstream match.** `experiments/validation/validate_regression.py` runs the same configuration through upstream TokenSim (`ca65c0c`) and this fork with every option at its default; 105 of the 108 result fields match (the other 3 hold wall-clock time and checkout paths, so the script skips them), for a dense model and for Qwen3-235B-A22B with expert parallelism ([docs/hbf-plus.md](docs/hbf-plus.md#validation)).
  The eviction ports match libCacheSim (`experiments/validation/policies.csv`).
- **Tests.** `python -m pytest tests -q` gives 357 passed with the `eplb` extra installed, and 356 passed and 1 skipped (EPLB) without PyTorch.
  `tests/test_hbfplus*.py` hold known answers for the simulator changes, and `tests/test_experiments_*.py` for the pipeline, including both cell-folder layouts (`test_experiments_summarize.py`).
- **vLLM calibration.** [experiments/calibration/](experiments/calibration/README.md) replays a Bailian window against a real vLLM server on an L40S and simulates the same requests under a rule registered before the run.
  In the formula arm, which the experiment cells use, the median time per output token is 2.3% to 3.7% above measured at the four loads, inside the registered 15% bar, and the median TTFT is 35.1% to 36.9% below measured, outside it; the tables arm's TTFT is 23.1% to 30.7% low ([result](experiments/calibration/results/2026-12-12-1gpu.md)).
- **Determinism.** TokenSim is deterministic, so a rerun reproduces a row exactly.
  `python experiments/rerun_sample.py --n 30 --seed 2430` picks 30 cells spread over the experiments (`--n` is the total), reruns them and compares every field of each row with `summary.csv` as text, apart from wall time and code version.
  [experiments/README.md](experiments/README.md#rerunning-a-sample) lists the samples rerun so far and their outcome.
- **Snapshot comparison.** [experiments/snapshot/](experiments/snapshot/README.md) runs HBF Sucks?'s own TokenSim snapshot (`0b8d751`) and this fork on the same 1,200 traceA requests.
  On traceA's five windows the snapshot gives 1.867 to 1.898 (our paper prints 1.93), 1.161 to 1.171 with a fixed 7.8 ms per decode step (1.18), and this fork without its fixed cost 1.911 to 1.938 (1.95).
  Our paper's snapshot runs used a 20-minute window that was not archived, and no window here gives its numbers exactly.

## The result categories

Each category is one module of `experiments/analysis/`.
To rebuild one from scratch, run its experiments, replace their rows and analyze:

```bash
python experiments/run.py <EXPERIMENTS> --workers 12
python experiments/summarize.py --only <EXPERIMENTS>
python experiments/analyze.py
```

EXTRA files its cells under E1, E1C, E2 and E2B, so run it with any of those.
Loads are multipliers on the trace's rate: 0.5 to 2.0 on traceA and traceB, 0.1 to 0.8 on coder (to 1.2 for full-HBM systems) and 0.2 to 1.75 on thinking.

### 1. Reproducing HBF Sucks? (`reproduction.py`)

E1 (68 cells, plus 3 EXTRA coder cells filed under E1) runs HBF Sucks?'s HBF-2 and SSD12 as printed; E1C (240) applies the three corrections and the device model one at a time; E1M (24) sweeps the media latency from 8/80 µs to 30/300 µs.
Output: `t_paper_fix`, `t_media_sweep` and `PAPERTRACEA`, `MEDIAASPRINTED`, `MEDIAFIXED`, `COMPAREFIXED`, `COMPARECAP`.
Command: `run.py E1 E1C E1M EXTRA`.

### 2. Package comparison (`package.py`)

E2 (150) compares 8H+SSD4, 4H+SSD4, 4H+4F, 8H+4F and 2H+6F with drop-in writes on the four Bailian traces; E2B (60) adds a 16-drive SSD pool; E3C (171) repeats both with asynchronous writes; E2S (120) and E3CS (108) try the other HBM-HBF splits; WINDOWS (50) repeats the comparison on five 20-minute traceA windows; NOTIER (8) removes the offload tier.
Output: `t_capacity`, `t_capacity_policies`, `t_splits`, Figure 1 (`figures/f_ranges_capacity.pdf`) and the package (`PKGLOSS`, `MEDIAGAIN` and the rest of `package_macros`), split, window and `NOTIERGAIN` macros.
Command: `run.py E2 E2B E3C E2S E3CS WINDOWS NOTIER EXTRA`.

### 3. Write policies and endurance (`writes.py`)

E3 (96) runs the asynchronous, second-hit, write-back and write-back-with-reuse policies at each trace's LOW and MID loads (`matrix.py`); E4 (80) the eviction orders and admission rules when KV gets part of the flash; BUDGET (303) holds flash writes to a five-year life and measures the capacity left.
Output: `t_policies`, `t_endurance`, `t_endurance_compact`, `t_eviction`, `t_budget` and `WRITECUT`, `ASYNCSSD`, `ASYNCHBF`, `BUDGETSSD`, `BUDGETMEDIAGAIN`.
Command: `run.py E3 E4 BUDGET`.

### 4. Host DRAM and cost per token (`cost.py`, `prices.py`)

DRAM (600) puts CXL expanders or host DRAM in place of, or above, the flash tier.
`prices.py` prices a node per hour from owned GPU-hours, HBM, SSD and HBF prices, with flash amortized over the shorter of five years and its wear life; `cost.py` divides by capacity.
Output: `t_dram`, `t_cost`, `t_dram_cost` and the DRAM, break-even and price macros.
Command: `run.py DRAM` (with E2, E2B and E3C present).

### 5. Fixed per-step cost (`step_cost.py`)

FIXED (758) reruns the package comparison, host DRAM and HBF-2 against SSD12 under the `practice` and `sota` step-cost profiles and the `ragged` control ([docs/step-cost.md](docs/step-cost.md)) on traceA and traceB.
`step_breakdown.py` prices one batch-1 decode step under each profile.
Output: `t_step_cost`, the paper's Table 3 (for example our runs' 4.4 ms step with a 3.2 ms fixed part, and `practice`'s 3.8 and 2.6 ms), and the abstract's 13% to 18% capacity cost of halving HBM, `PKGLOSSABOURS` to `PKGLOSSABRAGGED` (with `PKGLOSSABPRACTICE` and `PKGLOSSABSOTA` between).
These macros average traceA and traceB only, the two traces FIXED runs, so our runs give 13%; `PKGLOSS` in category 2 averages all four traces and gives 16% for the same two systems.
Command: `run.py FIXED`.

### 6. Robustness (`robustness.py`)

E5 (60) changes one HBF stack parameter at a time and swaps in other sources' stacks; SCEN (366) runs whole parameter sets from `experiments/scenarios.csv`; MEAS and MEASA (195 each) replace the analytical step model with measured vLLM kernel tables on the stock B200.
Output: `t_sensitivity`, `t_scenarios`, `t_measured`, `t_ranges` and `SCENSPREAD`, `MEASGAIN`, `MEASGAINANALYTICAL`, `RANGE*`.
Command: `run.py E5 SCEN MEAS MEASA`.

### 7. Agents and public traces (`agents.py`)

CALX (40) finds where each public trace saturates and X1 (201) compares the packages on them, with the long-context SLO; AGX (90) replays WEKA's Claude Code trees in closed loop, setting load by the number of concurrent trees.
Every AGX row has `load` 1; the tree count is in `label` (`c16` to `c96`), and `concurrency` in `analysis/agents.py` reads it back.
The traces are converted by `experiments/traces/` ([README](experiments/traces/README.md)).
Output: `t_traces`, `t_closed_loop_compact`, `t_closed_loop_long`, `t_trace_stats` and `AGXGAIN`, `AGXGAINASYNC`.
Command: `run.py CALX X1 AGX`.

### 8. MoE weights in HBF (`moe.py`)

E6 (54) runs Qwen3-235B-A22B with EPLB placement and moves half or all of each GPU's least-used experts to HBF; E6B (18) uses 1 TB/s consensus stacks; E6F (4) adds loads 0.025 apart around E6's 4H+4F crossings.
These cells need PyTorch (the `eplb` extra).
Output: `t_moe`, `t_moe_long` and `MOEPKG`, `MOEPKGSSD`, `MOECONSHBM`, `MOECONSBASE`, `MOEFINEHALF`, `MOEFINEALL`.
Command: `run.py E6 E6B E6F`.

## Paper statements this repository does not reproduce

- "With the full 8 TB/s of HBM, HBF-2 comes within 2% of SSD12" in the snapshot: no script here runs that configuration.
- "The HBF Sucks? snapshot counts each write twice": the snapshot's store writes through `_put_one` and `_evict_memory_lru` (`TokenSim/mooncake/store.py` at `0b8d751`), but no script here measures the double count.
- "Read reclaim then wears them out within three years" for experts on consensus stacks: `t_moe_long` gives a reclaim life of 23.6 years for 4H+4F with all experts on consensus stacks.
- "In total, we simulate 5,946 configurations" and "The 5,188 configurations and the 758 runs ... took about 1,490 core-hours": this repository defines 4,083 cells (`run.py --list`; FIXED has the 758), `summary.csv` holds 4,081 rows, and their `sim_wall_s` sums to 980 core-hours.
  Before experiments the submitted paper does not use were removed (ABL, AGXW, BLOCK, E4D, E6D, E6P, E6R, E6Z, SMOKE, SMOKEX, TORNADO and X2, 1,986 rows), `summary.csv` held 6,055 rows; neither count equals the paper's, so its totals cannot be recomputed here.
  The two AGX cells without a row are `qwen3-32b_weka-closed_wfull_x1_8HpSSD4_async_c48` and `qwen3-32b_weka-closed_wfull_x1_8HpSSD16_dropin_c96`; the first lies between c40 and c56, which both keep at least 90% of requests in the SLO, and the second above c80, which keeps 38%, so neither sits at a crossing.
- "We assume ... 3,000 [P/E cycles] for triple-level cells": the TLC preset and the experiments use 3,300 (`pe_cycles` in `examples/storage/hbf/tokensim_hbf/presets.py`, `TLC_PE` in `experiments/matrix_coverage.py`).
