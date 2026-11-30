# Experiments

The scripts in this directory regenerate the study's numbers from the fork.
Results go to `experiments/results/`, which git ignores except `summary.csv`.
Figures go to `experiments/figures/` and tables to `experiments/tables/`.

## Files

| Path | Role |
| --- | --- |
| `systems.py` | Named hardware systems and the cluster and store JSON each one produces |
| `matrix.py` | The experiments: each function returns its cells, and `EXPERIMENTS` lists them in order |
| `matrix_public.py` | The experiments on public traces (CALX, X1, X2) |
| `cells.py` | The cell record that `matrix.py` and `matrix_public.py` build |
| `run.py` | Runs cells in parallel and keeps each cell's inputs next to its result |
| `summarize.py` | Turns finished cells into `results/summary.csv` |
| `analyze.py`, `analysis/` | Figures, tables and the cost model from `summary.csv` (one `analysis` module per group of experiments) |
| `aws/launch.py` | Runs shards of the matrix on AWS spot instances |
| `traces/` | Bailian windows (`prepare_windows.py`) and converters for the public traces |
| `validation/` | Regression and eviction-policy checks and their outputs |

## Setup

Install the simulator, the HBF plugin and the experiment extras as in the [quick start](../README.md#quick-start).
Then download the four Bailian traces and cut the windows that WINDOWS and SMOKE replay.

```bash
mkdir -p dataset/bailian
for t in traceA traceB coder thinking; do
  curl -sSL -o dataset/bailian/qwen_${t}_blksz_16.jsonl \
    https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/5f7439c51ec248a0c585f7d90a41a6f57773b912/qwen_${t}_blksz_16.jsonl
done
python experiments/traces/prepare_windows.py
```

The `dataset/qwen-bailian-usagetraces-anon` submodule pins the same commit, but its repository stores the traces as Git Large File Storage (LFS) objects.
A submodule checkout without Git LFS holds only pointer files.
The URL above serves the LFS object of that commit, and each file's SHA-256 checksum equals the object id in its pointer.

| File | SHA-256 |
|---|---|
| qwen_traceA_blksz_16.jsonl | 07cedc9ed8aff301994ac68ed4aede8123b7603673575eeba9dd677de663db17 |
| qwen_traceB_blksz_16.jsonl | 68e3f98e2d601d60d0abf4b89bc8a3654372abab7b1cde6373a13d0054379d59 |
| qwen_coder_blksz_16.jsonl | 3d74974cebb7bccb69b1ca6ea210a44d9a3033443c0271ed015327284dea1aff |
| qwen_thinking_blksz_16.jsonl | 41ac36d9d1b54d084eeb6b05e9d142ba9d02f8bf79cfc9fff418d8ab7cdee906 |

`prepare_windows.py` writes five 20-minute windows of each trace to `dataset/windows/`.
WINDOWS replays the traceA windows, and SMOKE replays `smoke_w0.jsonl`, the first 400 requests of traceA's first window.
The other Bailian cells replay the full two-hour traces.
CALX, X1, X2 and BLOCK also need the converted traces of [Public traces](#public-traces).

## Running

```bash
python experiments/run.py --list                        # experiments, cells and finished cells
python experiments/run.py SMOKE                         # six cells, one per feature
python experiments/run.py E2 --workers 12               # run locally; finished cells are skipped
python experiments/run.py E2 --match coder_wfull_x0.5   # only cells whose id contains the text
python experiments/run.py E2 --shard 0/2                # cells 0, 2, 4 and so on, for one of two machines
python experiments/summarize.py
python experiments/analyze.py
```

Each cell writes `experiments/results/<experiment>/<cell id>/`.

- `cluster.json` and `kv_transfer.json` are TokenSim's inputs, built by `systems.py`.
- `cmd.txt` is the exact TokenSim command, which reruns the cell outside the runner.
  It holds the absolute paths of the machine that ran the cell, `/opt/hbf` on AWS.
- `cell.json` holds the cell's settings and its code revision (`code_version`).
  The revision is the git commit and whether files other than results differ from it (`dirty`).
  A checkout without `.git` reads the `CODE_VERSION` file that `aws/launch.py` writes into its code package.
  Cells run before the field existed do not record it.
  Three of them rerun with later code reproduced their committed `result.json` exactly, apart from wall time.
- `log.txt` and `status.json` record the run, and `result.json` is TokenSim's result.

A cell is finished when `result.json` exists.
A cell takes 1 to 30 minutes of one core, and the 1,441 cells of the matrix take about 300 core-hours.
Machines short of memory can rerun failed cells with fewer workers.

The same matrix runs on AWS spot instances, one shard per instance.

```bash
python experiments/aws/launch.py data                       # upload converted public traces once
python experiments/aws/launch.py up E1 E2 E3 --machines 4   # package the code and launch 4 shards
python experiments/aws/launch.py status
python experiments/aws/launch.py pull
```

`experiments/aws/setup.json` holds the account-specific ids: bucket, key pair, security group, instance profile and machine image.
Copy `setup.example.json` to create it.
Credentials come from the AWS command-line interface's configuration (`AWS_SHARED_CREDENTIALS_FILE` and `AWS_PROFILE`).

## The experiments

| Name | Question | Cells |
|---|---|---|
| SMOKE | every feature once on 400 requests | 6 |
| E1 | the paper's own HBF-2 versus SSD12 comparison as printed, and its media-latency sweep | 68 |
| E1C | the same two systems with each correction in turn: rank share, batched I/O, access path, device model | 240 |
| E1M | the media-latency sweep on the corrected paper tier and on 4H+4F | 24 |
| E2 | package organization with the HBFSim (MBZUAI) device | 150 |
| E2B | the same against a 16-drive SSD pool | 60 |
| E3 | KV write policies (asynchronous, second-hit, write-back, write-back with reuse) | 96 |
| E4 | flash eviction and admission when KV gets only part of the flash, with live blocks dropped or copied on erase-unit reclaim | 80 |
| E5 | device sensitivity (read and write bandwidth, latency) and whole stacks from other sources | 60 |
| E6 | MoE: EPLB placement and expert weights held in HBF | 48 |
| E6B | MoE weights in HBF with the 1 TB/s consensus stack | 18 |
| WINDOWS | the package comparison on five 20-minute traceA windows, for intervals | 50 |
| EXTRA | coder loads above 0.8x for the full-HBM and paper SSD systems | 24 |
| BLOCK | traceA paged and shared in 128- and 512-token blocks (`traces/coarsen.py`), against E2's 16-token cells | 36 |
| ABL | the device model added one piece at a time, with drop-in and asynchronous saves | 144 |
| CALX | where each public trace saturates | 40 |
| X1 | package organization on the public traces | 201 |
| X2 | write policies on the public traces | 96 |

EXTRA files its cells under the experiments they extend: 3 under E1, 12 under E1C, 6 under E2 and 3 under E2B.
`summary.csv` therefore holds more rows for those four experiments than their grids have.
`matrix.py` explains how each experiment chooses its systems and loads.

Every cell holds the following conventions.

- TokenSim's analytical latency model, the only one that sees a change of HBM bandwidth.
- Paged attention with 16-token blocks unless BLOCK says otherwise, at most 256 running sequences and 8,192 batched tokens per step.
- Open-loop arrivals at the trace's timestamps divided by the load.
- Tensor parallelism over one 8-GPU B200 node (TP8), with expert parallelism over the same GPUs (EP8) for the MoE model.
- The device model of `systems.py` ([docs/hbf-plus.md](../docs/hbf-plus.md#device-model)) on every default system, none of it on the paper's systems as printed, and one piece at a time in E1C and ABL.

A request meets the service-level objective (SLO) when its time to first token (TTFT) is at most 2 s and its mean time between tokens (TBT) is at most 0.2 s.
A load is sustained when 95% of requests meet the SLO.
The public traces use MLPerf's long-context limits, TTFT at most 6 s and TBT at most 0.175 s.
Their capacity is the largest load with 90% of requests within these limits, because their attainment levels off below 95%.

## Figures and tables

`analyze.py` writes each figure as a PDF to `figures/` and each table as a CSV to `tables/`.
The two figures that the top-level README shows also get a PNG copy, and the tables that the report sets also get a LaTeX copy.
`tables/numbers.tex` holds the numbers that the report's text quotes.

| Output | Experiments | Content |
| --- | --- | --- |
| `f1_paper_e2e`, `t_paper_ratio` | E1 | HBF-2 against SSD12 as the paper prints them |
| `t_paper_fix`, `t_paper_fix_wide` | E1, E1C | The HBF-2 over SSD12 ratios as each correction is added |
| `t_media_sweep`, `t_media_wide` | E1, E1M | Latency change from a 3.75 times faster medium |
| `f2_capacity`, `t_capacity` | E2, E2B | SLO capacity of each package relative to `8H+SSD4` |
| `f3_ttft_load` | E2 | Time to first token against load |
| `f8_windows`, `t_windows` | WINDOWS | The package comparison on five 20-minute traceA windows |
| `f4_policies`, `t_policies` | E3 | Flash writes of each write policy relative to drop-in |
| `t_endurance`, `t_endurance_compact` | E2, E3 | Node writes per day and flash life for each policy |
| `t_traffic` | E1, E2, E3 | Flash traffic per trace against Table 8 of "HBF Sucks?" |
| `f5_eviction`, `t_eviction` | E4 | Flash-served tokens for each eviction policy and admission rule |
| `f6_sensitivity`, `t_sensitivity`, `t_presets` | E5 | One stack parameter at a time, and whole stacks from other sources |
| `t_ablation` | ABL | Largest latency change from each piece of the device model |
| `f10_block`, `t_block`, `t_block_long` | BLOCK, E2 | traceA in 16-, 128- and 512-token blocks |
| `f7_moe`, `t_moe`, `t_moe_long`, `t_placement` | E6, E6B | MoE expert placement and expert weights held in HBF |
| `f9_cost`, `t_cost` | E2, E2B | Cost per token and the HBF price that breaks even |
| `f11_traces`, `t_traces` | CALX, X1 | SLO capacity on the public traces |
| `t_trace_policies` | X1, X2 | Write policies on the public traces |
| `t_trace_stats`, `t_trace_stats_long` | none | Workload statistics of every trace, read from the trace files |

## Public traces

`experiments/traces/` converts public traces to TokenSim's JSONL with 16-token hash ids under `dataset/external/`, which git ignores.
Each script's docstring gives the source, revision, license, download command and conversion rule.
[references/README.md](../references/README.md#traces) lists every trace with its revision and license.
The converters need the `experiments` extra (`orjson`, `zstandard` and the `hf` command of `huggingface_hub`).
`cap_context.py` drops requests above 128K tokens, and `coarsen.py` builds the BLOCK traces.
`launch.py data` uploads the files that the matrix uses.

```bash
python -I experiments/traces/mooncake.py                 # conversation, toolagent
python -I experiments/traces/freeinference_agentic.py    # busiest two hours
python -I experiments/traces/weka.py weka_062126         # busiest two hours
python experiments/traces/cap_context.py \
  dataset/external/freeinference_agentic/freeinference_agentic_20260706T10_2h_blksz_16.jsonl \
  131072
python experiments/traces/coarsen.py dataset/bailian/qwen_traceA_blksz_16.jsonl 128
python experiments/traces/coarsen.py dataset/bailian/qwen_traceA_blksz_16.jsonl 512
```

## Validation

`experiments/validation/` holds the regression and eviction-policy checks and their outputs.
[docs/hbf-plus.md](../docs/hbf-plus.md#validation) describes the commands and results.
