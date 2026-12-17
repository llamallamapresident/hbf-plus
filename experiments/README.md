# Experiments

The scripts in this directory regenerate the study's numbers from the fork.
Results go to `experiments/results/`, which git ignores except `summary.csv`.
Figures go to `experiments/figures/` and tables to `experiments/tables/`.

## Files

| Path | Role |
| --- | --- |
| `systems.py` | Named hardware systems and the cluster and store JSON each one produces |
| `matrix.py` | The experiments: each function returns its cells, and `EXPERIMENTS` lists them in order |
| `matrix_public.py` | The experiments on public traces (CALX, X1) |
| `matrix_moe.py` | The MoE experiments (E6, E6B, E6F) and their routing: the measured profile of `data/moe_routing/` |
| `matrix_robust.py` | The robustness experiments: closed-loop agent replay (AGX) and measured kernel latencies (MEAS, MEASA) |
| `matrix_coverage.py` | The coverage experiments: built mechanisms that no earlier experiment ran |
| `matrix_scenarios.py` | The device scenario experiment (SCEN) |
| `matrix_fixed.py` | The step-cost experiment (FIXED): the package comparison under the `practice` and `sota` profiles |
| `scenarios.csv`, `scenarios.py` | The HBF stack's parameter sets and their loader, which checks units, ranges and that each whole set delivers its stated rates |
| `cells.py` | The cell record that the `matrix` modules build |
| `run.py` | Runs cells in parallel and keeps each cell's inputs in its `settings/` folder next to its result |
| `summarize.py` | Turns finished cells into `results/summary.csv` |
| `rerun_sample.py` | Reruns a sample of finished cells and compares them with `results/summary.csv` |
| `analyze.py`, `analysis/` | Figure 1, tables, `numbers.tex` and the cost model from `summary.csv` (one `analysis` module per result category) |
| `step_breakdown.py` | The parts of one Qwen3-32B decode step (HBM reads, launches, all-reduces) on the full- and half-HBM packages under three all-reduce settings; `--ladder` prints the kernel optimization ladder, and `--profiles` the step under each step-cost profile ([docs/step-cost.md](../docs/step-cost.md)) |
| `kernel_ladder.py`, `ladder_tables.py` | The kernel optimization ladder: the decode step with one production optimization added per rung, from the analytical model to the fastest measured B200 kernels and the HBM speed of light |
| `aws/launch.py` | Runs shards of the matrix on AWS spot instances |
| `traces/` | Bailian windows (`prepare_windows.py`) and converters for the public traces ([README](traces/README.md)) |
| `validation/` | Regression and eviction-policy checks and their outputs |

## Setup

Install the simulator, the HBF plugin and the experiment extras as in [Setup](../README.md#setup).
Then download the four Bailian traces and cut the windows that WINDOWS replays.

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
WINDOWS replays the traceA windows, and the quick start of [docs/hbf-plus.md](../docs/hbf-plus.md#example) replays `smoke_w0.jsonl`, the first 400 requests of traceA's first window.
The other Bailian cells replay the full two-hour traces.
CALX, X1 and AGX also need the converted traces of [Public traces](#public-traces).
`dataset/bailian`, `dataset/windows` and `dataset/external` may be symbolic links to another checkout's copies.
Git ignores them either way, so they do not mark a run's code version as changed.

## Running

```bash
python experiments/run.py --list                        # experiments, cells and finished cells
python experiments/run.py E2 --workers 12               # run locally; finished cells are skipped
python experiments/run.py E2 --match coder_wfull_x0.5   # only cells whose id contains the text
python experiments/run.py E2 --shard 0/2                # cells 0, 2, 4 and so on, for one of two machines
python experiments/summarize.py
python experiments/summarize.py --only FIXED            # replace one experiment's rows, keep the rest
python experiments/run.py NOTIER E6F --workers 2        # the no-tier node and E6F, about 45 minutes on two workers
python experiments/summarize.py --only NOTIER E6F       # then analyze.py writes their macros
python experiments/analyze.py
```

`summarize.py` rebuilds `summary.csv` from every cell folder present, so it needs all of them.
A checkout that holds only some cell folders adds an experiment with `--only`, which keeps every other row as it is.

Each cell writes `experiments/results/<experiment>/<cell id>/`, with its four input files in a `settings/` subfolder.
`summarize.py` reads the four files from the folder's top when `settings/` is absent.

- `settings/cluster.json` and `settings/kv_transfer.json` are TokenSim's inputs, built by `systems.py`.
- `settings/cmd.txt` is the exact TokenSim command, which reruns the cell outside the runner.
  It holds the absolute paths of the machine that ran the cell, `/opt/hbf` on AWS.
- `settings/cell.json` holds the cell's settings and its code revision (`code_version`).
  The revision is the git commit and whether files other than results differ from it (`dirty`).
  A checkout without `.git` reads the `CODE_VERSION` file that `aws/launch.py` writes into its code package.
  `summarize.py` copies the revision into the `code_commit` and `code_dirty` columns of `summary.csv`, which stay empty when `cell.json` records no revision.
- `log.txt` and `status.json` record the run, and `result.json` is TokenSim's result.

A cell is finished when `result.json` exists.
A cell takes 1 to 30 minutes of one core.
The matrix has 4,083 single-node cells, and `summary.csv` holds the 4,081 that finished.
They took about 980 core-hours by their recorded wall times (`sim_wall_s`).
NOTIER's 8 cells and E6F's 4 ran on a laptop (Apple M4 Pro, 48 GB) one at a time in 0.9 of those hours.
Machines short of memory can rerun failed cells with fewer workers.
An AGX cell holds all 392 WEKA trees in memory and peaks near 4 GB, so AGX needs at most one worker per 4 GB of memory.

### Code version of the committed rows

Every row's `code_commit` is a commit in this repository:

- 3,119 rows at `93c6e86` and 192 MEAS and MEASA rows at `9dc8ae5`, with `code_dirty` False.
- All 758 FIXED rows carry `code_dirty=True`: 578 at `07192c8` and 180 at `0f09a6c`, so the tree that ran them had uncommitted changes.
  A rerun of 4 FIXED cells with committed code (`rerun_sample.py --experiments FIXED --n 4 --seed 7`, at `cb52e74`) gave `equal` for all 4: `traceA_wfull_x3_8Hp4F_async_ragged`, `traceA_wfull_x2.5_8Hp4F_dropin_ragged`, `traceB_wfull_x1.25_8HpSSD4_async_practice` and `traceB_wfull_x3.75_4HpSSD4_async_sota` (all `qwen3-32b`).
- The 12 NOTIER and E6F rows were rerun at `10810d7` (`run.py NOTIER E6F`, then `summarize.py --only NOTIER` and `--only E6F`) and committed with `code_dirty` False.
  Every latency and SLO column equals the earlier rows, whose commits were not in this repository; `duration_s`, the per-second rates derived from it and `hbf_weight_lane_wait_s` differ in the last digits (relative 1e-16, and 1e-6 for the lane wait of about 2e-8 s), and `NOTIERGAIN`, `MOEFINEHALF`, `MOEFINEALL` and `MOECONSBASE` are unchanged.

### Rerunning a sample

`rerun_sample.py` checks that the code still produces the committed `summary.csv`.
It picks cells across the experiments, reruns them two at a time and compares each rerun's summary row with the committed row.

```bash
python experiments/rerun_sample.py --n 30 --seed 2430 --list   # the pick, and the cells this machine skips
python experiments/rerun_sample.py --n 30 --seed 2430           # rerun and compare
python experiments/rerun_sample.py --experiments WINDOWS --n 3  # three 20-minute windows, about a minute
python experiments/rerun_sample.py --experiments NOTIER E6F --n 12  # every NOTIER and E6F cell, about 45 minutes on two workers
python experiments/rerun_sample.py --cells sample.txt           # one "EXPERIMENT CELL_ID" line per cell
```

The pick visits the experiments in a seeded random order and takes one cell from each per round.
A pick of 30 cells therefore includes every one of the 25 experiments in `summary.csv`.
The same seed, `summary.csv` and matrix give the same pick.
Each cell runs through `run_cell` of `run.py` into a new temporary directory, so `experiments/results/` stays unchanged.
`--out DIR` keeps the reruns in `DIR`, and a later run with the same `DIR` compares the finished cells without running them again.

A full-trace cell held up to 8.8 GB resident in the reruns below (`ps` RSS), so a laptop with 16 GB runs one cell at a time; two, the default of `--workers`, need about 18 GB free.
With the Bailian traces, and without the public traces or `torch`, 22 of the 30 cells of the default pick run.
Their committed wall times add up to 5.4 hours, about 2.7 hours on two workers.

`summarize.row_for` turns each rerun into a summary row, and the script compares it with the committed row field by field as text.
The comparison leaves out the run's wall time (`sim_wall_s`) and its code version (`code_commit` and `code_dirty`).
Samples rerun with the code in this repository, all `equal`:

- `--experiments WINDOWS E2 E3 E3C FIXED --n 6 --seed 2430`: 6 cells, before and after the code-review cleanup.
- `--experiments FIXED --n 4 --seed 7`: 4 cells (above).
- Six E4 `gccopy` cells on traceA after reclaim began visiting an erase unit's keys in write order: cap32G arc-always, lfu-always and lru-second_hit, cap128G s3fifo-always, fifo-always and fifo-second_hit.

Each cell is reported as one of the following outcomes.

- `equal`: every compared field has the same text.
- `different`: the report lists each differing field with both values and their relative difference.
- `skipped`: an input is missing on this machine, a trace that was not downloaded or converted, or `torch` for the EPLB expert placement of E6 and E6B.
- `failed`: the simulator exited with an error, and the report names the cell's `log.txt`.

The script exits with status 1 when a cell is different or failed.

### Running on AWS

The same matrix runs on AWS spot instances, one shard per instance.

```bash
python experiments/aws/launch.py data                       # upload converted public traces once
python experiments/aws/launch.py up E1 E2 E3 --machines 4   # package the code and launch 4 shards
python experiments/aws/launch.py up MEAS --machines 1 --match _vllm --tag check   # only cells whose id contains _vllm
python experiments/aws/launch.py status
python experiments/aws/launch.py pull
```

`experiments/aws/setup.json` holds the account-specific ids: bucket, key pair, security group, instance profile and machine image.
Its `project_tag` (default `hbfplus`) is the `project` tag on every instance, for accounts whose policy allows launches only with a given tag.
Copy `setup.example.json` to create it.
Credentials come from the AWS command-line interface's configuration (`AWS_SHARED_CREDENTIALS_FILE` and `AWS_PROFILE`).

## The experiments

| Name | Question | Cells |
|---|---|---|
| E1 | the paper's own HBF-2 versus SSD12 comparison as printed, and its media-latency sweep | 68 |
| E1C | the same two systems with each correction in turn: rank share, batched I/O, access path, device model | 240 |
| E1M | the media-latency sweep on the corrected paper tier and on 4H+4F | 24 |
| E2 | package organization with the HBFSim (MBZUAI) device | 150 |
| E2B | the same against a 16-drive SSD pool | 60 |
| E3 | KV write policies (asynchronous, second-hit, write-back, write-back with reuse) | 96 |
| E3C | SLO capacity under asynchronous saves: the E2 and E2B comparison with async | 171 |
| E2S | the other splits of the package's 8 memory sites between HBM and HBF (7H+1F, 6H+2F, 5H+3F, 3H+5F) on E2's grid | 120 |
| E3CS | the same splits under asynchronous saves, on E3C's grid | 108 |
| E4 | flash eviction and admission when KV gets only part of the flash, with live blocks dropped or copied on erase-unit reclaim | 80 |
| E5 | device sensitivity (read and write bandwidth, latency) and whole stacks from other sources | 60 |
| SCEN | whole HBF parameter sets from `scenarios.csv` against 8H+SSD4 at SLO capacity: Base, Min, Optimistic, Pessimistic (the slow corner) and Max (a stress set of range ends that records what it delivers) | 366 |
| E6 | MoE: expert placement under the measured routing profile and under Zipf with exponent 1, and expert weights held in HBF | 54 |
| E6B | MoE weights in HBF with the 1 TB/s consensus stack | 18 |
| WINDOWS | the package comparison on five 20-minute traceA windows, for intervals | 50 |
| EXTRA | coder loads above 0.8x for the full-HBM and paper SSD systems | 24 |
| CALX | where each public trace saturates | 40 |
| X1 | package organization on the public traces | 201 |
| AGX | WEKA agent trees replayed in closed loop over the number of concurrent trees, with drop-in and asynchronous saves | 90 |
| MEAS | the full-HBM package comparison with measured vLLM kernel tables and with the analytical model, both on the stock B200 | 195 |
| MEASA | MEAS with asynchronous saves | 195 |
| DRAM | CXL memory expanders and host-DRAM tiers against SSDs and HBF at 8 and 4 HBM stacks, drop-in and asynchronous saves | 600 |
| BUDGET | SLO capacity under the DWPD write budget that holds SSD and HBF writes to a five-year life | 303 |
| FIXED | the package controls, host DRAM in place of the SSDs and the paper's HBF-2 against SSD12 under the `practice` and `sota` step-cost profiles and the `ragged` control, on traceA and traceB | 758 |
| NOTIER | a node with no offload tier (8 HBM stacks, the store admits no block), at the two E2 loads around its crossing on each Bailian trace | 8 |
| E6F | E6's 4H+4F MoE arms at loads 0.025 apart next to their crossings | 4 |

FIXED (`matrix_fixed.py`) asks how the fixed per-step cost changes the cost of halving HBM.
Each cell's label names its step-cost profile ([docs/step-cost.md](../docs/step-cost.md)), and the cells without a profile are those of E2, E3C, DRAM and E1.
The `ragged` control keeps the main runs' latency model and changes only how attention launches are counted, as both profiles also do.
Each profile's loads sit 0.25 apart and reach past the capacity its steps should give, so one pass brackets every crossing.

EXTRA files its cells under the experiments they extend: 3 under E1, 12 under E1C, 6 under E2 and 3 under E2B.
`summary.csv` therefore holds more rows for those four experiments than their grids have.
`matrix.py` explains how each experiment chooses its systems and loads.
SCEN runs 4H+4F and 8H+4F with drop-in saves and with write-back with reuse, on traceA and coder over the load grid of E2 and EXTRA.
[docs/hbf-plus.md](../docs/hbf-plus.md#device-scenarios) describes its parameter sets and how to edit them.

Every cell holds the following conventions.

- TokenSim's analytical latency model, the only one that sees a change of HBM bandwidth.
  The measured arm of MEAS and MEASA uses TokenSim's vLLM operator tables for the B200 instead.
- Paged attention with 16-token blocks, at most 256 running sequences and 8,192 batched tokens per step.
- Open-loop arrivals at the trace's timestamps divided by the load, except AGX, which replays agent trees in closed loop.
- Tensor parallelism over one 8-GPU B200 node (TP8), with expert parallelism over the same GPUs (EP8) for the MoE model.
  The analytical cells use the `hgx_b200_8x_xdr_measured` topology, which prices the all-reduce from the B200's measured vLLM custom all-reduce and every other collective as upstream ([operator-latency-model.md](../docs/operator-latency-model.md#b200-measured-all-reduce)).
  The measured arms of MEAS and MEASA keep upstream's `hgx_b200_8x_xdr`.
  The committed analytical rows ran on `hgx_b200_8x_xdr_measured`: reruns of WINDOWS, E2, E3, E3C and FIXED cells with the current matrix reproduce their rows exactly ([Rerunning a sample](#rerunning-a-sample)).
- The device model of `systems.py` ([docs/hbf-plus.md](../docs/hbf-plus.md#device-model)) on every default system, none of it on the paper's systems as printed, and one piece at a time in E1C.

A request meets the service-level objective (SLO) when its time to first token (TTFT) is at most 2 s and its mean time between tokens (TBT) is at most 0.2 s.
A load is sustained when 95% of requests meet the SLO.
The public traces use MLPerf's long-context limits, TTFT at most 6 s and TBT at most 0.175 s.
Their capacity is the largest load with 90% of requests within these limits, because their attainment levels off below 95%.
AGX uses the same limits and share, and its capacity is the largest number of concurrent trees that meets them.

### Robustness experiments

AGX, MEAS and MEASA test whether two modeling choices of the main matrix change its conclusions.
`matrix_robust.py` defines them.

AGX replays the WEKA Claude Code trees with TokenSim's AgentX workload ([docs/agentx.md](../docs/agentx.md)) in closed loop.
A request waits for the requests it depends on and then for the gap the recording shows before it, so the agents keep their think time.
The open-loop WEKA cells of X1 divide every timestamp by the load, which also shortens the think time.
AGX instead sets the load by the number of trees replayed at once, from 16 to 96.
Each cell warms the caches with 10 requests per tree and then measures a one-hour window, with TokenSim's default grace period and idle-gap caps.
The trees come from `traces/weka_closed.py`, which drops the requests above 128K tokens as X1 does.
A dropped request's time stays in the gap before the next request of its stream.
AGX runs 8H+SSD4, 4H+4F, 8H+4F, 8H+SSD16 and 4H+SSD4 with drop-in and with asynchronous saves.

MEAS reruns 8H+SSD4, 8H+4F and 8H+SSD16 on the four Bailian traces with TokenSim's measured vLLM operator tables for the B200 (`data/operator_data/b200_sxm/vllm`).
Shapes the tables lack fall back to the analytical formulas (`--latency_fallback table_first`).
The tables come from the stock B200, which has 180 GiB at 7.7 TB/s instead of the 192 GiB at 8.0 TB/s of the study's 8-stack package.
MEAS therefore runs an analytical arm on the stock B200 as well, so the two arms differ only in the latency model.
The analytical arm uses the load grid of E2 and EXTRA.
On the first 30 minutes of traceA at 1.0x, the measured tables make attention 2.3 times slower and the mean time between tokens 3.4 times longer than the analytical model.
The measured arm therefore saturates at lower loads and has its own grid (`MEASURED_LOADS`).
MEASA repeats MEAS with asynchronous saves.
`run.py` keeps TokenSim's `missing_shapes_<qps>.json` as `missing_shapes.json` in each measured cell.

### Coverage experiments

The coverage experiments run mechanisms that the experiments above build but never run, and `matrix_coverage.py` defines them.
Each one reuses the systems, traces and loads of its closest earlier experiment, whose cells are its control, so only the new arm runs.

Every earlier cell sizes the store's host-memory tier at one block (`memory_capacity_blocks: 1` in `systems.kv_transfer_config`), as HBF Sucks? does, so KV moves between the GPU and flash.
DRAM gives the store a real host-memory tier instead, as rank 0's share of a node pool (`global_segment_size_gb`), or a CXL tier.
DRAM measures SLO capacity, so it runs the load grids of E2 (with EXTRA's coder loads for full-HBM systems) and E3C.
Its systems at 8 and at 4 HBM stacks per GPU are the following.

- `CXL8` has 8 expanders of the `cxl_dram` preset per node (256 GiB and 52 GB/s each), reached over the node's PCIe as the SSDs are.
  DRAM serves reads and writes on the same channels, so its reads queue behind its writes (`media_rw: shared`).
- `DRAM1T` and `DRAM2T` hold 1 TiB and 2 TiB of host DRAM per node and no flash, behind the host link.
  A DGX B200 has 2 TB of host memory, and `DRAM2T` matches the capacity of `CXL8`.
- `DRAM1T+SSD4` puts 1 TiB of host DRAM above the 4-drive SSD pool, the hierarchy of Mooncake and SGLang HiCache, and `DRAM1T+4F` puts it above 4 HBF stacks per GPU.

`summary.csv` reports the tokens loaded from host DRAM as `dram_hit_tokens`, and a CXL tier's hits as `flash_hit_tokens`, the column of every offload tier.

BUDGET holds flash writes to a five-year life, the period `analysis/cost.py` amortizes flash over, and measures the SLO capacity that remains.
It runs E3's systems with drop-in saves over the load grid of E2 with EXTRA and with write-back with reuse over the grid of E3C (`capacity_loads`).
MID lies past SLO capacity in 12 of the 20 E2 cells, so a budget there would only change how far the queue has collapsed.
E2 with EXTRA is the drop-in control.
Write-back with reuse has an unbudgeted control over the same grid on traceA and coder only, in the base and 8H+SSD4 arms of SCEN, because E3 runs it at LOW and MID.
The CM7-V's rating of 3 DWPD on its 3.2 TB covers five years, so the SSD budget is 3 DWPD, which the store states on the rated capacity.
HBF has no DWPD rating, so its budget is its program/erase (P/E) cycles over five years: 54.8 DWPD of the modeled capacity for the 100,000-cycle SLC stack and 1.81 DWPD for a 3,300-cycle TLC stack (`-tlc`, the `hbf_sucks` preset's endurance).
Over E2's grid, the committed HBF cells write at most 23.6 DWPD (8H+4F on traceB at 2x), so the SLC budget is a check that a loose budget changes nothing.

`hbf_weights` prefetches by default, so E6 reads weights without a per-layer latency.
Under Zipf routing with exponent 1 or more, `moe_imbalance` (the busiest expert over the mean) reads 16 in every cell, because a token picks an expert at most once and the top share is capped at 1/8; `moe_rank_imbalance`, the busiest GPU's routed load over the mean, compares placements instead.

NOTIER is `8H` with no offload tier: the store policy `off` (`admission_policy: never`) admits no block, so no step saves or loads KV and the GPU's prefix cache is the only cache.
E2's `8H+SSD4` and `8H+4F` are its controls, and on each Bailian trace it runs only the two loads of E2's grid with EXTRA on either side of its 95% crossing.
E6F (`matrix_moe.py`) adds loads 0.025 apart to E6's three 4H+4F arms next to their crossings.
The analysis merges them with E6's loads for the same arm in both `t_moe` and `t_moe_long` (`table_moe`) and in the `MOEFINE*` macros (`moe_macros`); `MOEPKG`, `MOEPKGSSD`, `MOECONSHBM` and `MOECONSBASE` use E6 and E6B alone.
So `t_moe`'s 4H+4F row with no experts in HBF reads 3.04 req/s, where `MOEPKG` (34%) and `MOECONSHBM` (1.25) use E6's 3.06; with 3.04 they would read 34% and 1.26.
E6F's cells use EPLB placement, so they need PyTorch (the `eplb` extra).

## Figures and tables

`analyze.py` writes Figure 1 as a PDF to `figures/` and each table as a CSV to `tables/`.
The tables that the paper's source inputs also get a LaTeX copy (`t_cost`, `t_endurance_compact`), and `tables/numbers.tex` holds the numbers that the paper's text quotes.
Each `analysis/` module writes one result category.

| Output | Experiments | Module | Content |
| --- | --- | --- | --- |
| `t_paper_fix` | E1, E1C | `reproduction.py` | The HBF-2 over SSD12 ratios as each correction is added |
| `t_media_sweep` | E1, E1M | `reproduction.py` | Latency change from a 3.75 times faster medium |
| `t_capacity` | E2, E2B | `package.py` | SLO capacity of each package relative to `8H+SSD4` |
| `t_capacity_policies` | E2, E2B, E3C | `package.py` | SLO capacity relative to `8H+SSD4` under drop-in and asynchronous writes |
| `t_splits` | E2S, E3CS, E2, E3C | `package.py` | The other HBM-HBF splits of the package's 8 memory sites |
| `f_ranges_capacity` | E2, E2B, E3C | `package.py` | Figure 1: each package's capacity relative to `8H+SSD4` across the four Bailian traces |
| `t_policies` | E3 | `writes.py` | Flash writes of each write policy relative to drop-in |
| `t_endurance`, `t_endurance_compact` | E2, E3 | `writes.py` | Node writes per day and flash life for each policy |
| `t_eviction` | E4 | `writes.py` | Flash-served tokens for each eviction policy and admission rule |
| `t_budget` | BUDGET, E2, SCEN | `writes.py` | SLO capacity under a five-year write budget relative to no budget, and relative to the budgeted `8H+SSD4` |
| `t_dram` | DRAM, E2, E3C | `cost.py` | SLO capacity of each CXL and host-DRAM arm relative to 4 SSDs at the same HBM |
| `t_cost` | E2, E2B, E3C | `cost.py` | Cost per token and the HBF price that breaks even |
| `t_dram_cost` | DRAM, E2, E3C | `cost.py` | Cost per token of host DRAM in place of the SSDs, taken from the node's host memory or bought, and its break-even price |
| `t_step_cost` | FIXED, E2, E3C, DRAM, E1 | `step_cost.py` | The decode step and SLO capacity under each fixed-cost model (the paper's Table 3) |
| `t_sensitivity` | E5 | `robustness.py` | One stack parameter at a time, and whole stacks from other sources |
| `t_scenarios` | SCEN | `robustness.py` | SLO capacity relative to `8H+SSD4` across the HBF parameter sets |
| `t_measured` | MEAS, MEASA | `robustness.py` | Capacity ratios over 8H+SSD4 under measured and analytical latencies |
| `t_ranges` | E2, E2B, E3C, BUDGET, MEAS, SCEN | `package.py`, `robustness.py` | Figure 1's rows with floor, ceiling and center, and what moves the `8H+4F` gain |
| `t_traces` | CALX, X1 | `agents.py` | SLO capacity on the public traces |
| `t_closed_loop_compact`, `t_closed_loop_long` | AGX | `agents.py` | Closed-loop capacity in concurrent trees, and SLO attainment, latency and throughput at every concurrency |
| `t_trace_stats`, `t_trace_stats_long` | none | `agents.py` | Workload statistics of every trace, read from the trace files |
| `t_moe`, `t_moe_long` | E6, E6B, E6F | `moe.py` | MoE expert placement and expert weights held in HBF |

## Public traces

`experiments/traces/` converts public traces to TokenSim's JSONL with 16-token hash ids under `dataset/external/`, which git ignores.
[traces/README.md](traces/README.md) gives each converter's source, revision, license, download command and conversion rule.
[references/README.md](../references/README.md#traces) lists every trace with its revision and license.
The converters need the `experiments` extra (`orjson`, `zstandard` and the `hf` command of `huggingface_hub`).
`cap_context.py` drops requests above 128K tokens.
`weka_closed.py` keeps the WEKA trees in TokenSim's AgentX format for AGX.
It drops the requests above 128K tokens and rehashes the trees at 16-token blocks, because the AgentX replay needs the engine block to be a multiple of the trace's 64-token block.
`launch.py data` uploads the files that the matrix uses.

```bash
python -I experiments/traces/mooncake.py                 # conversation, toolagent
python -I experiments/traces/freeinference_agentic.py    # busiest two hours
python -I experiments/traces/weka.py weka_062126         # busiest two hours
python -I experiments/traces/weka_closed.py weka_062126  # all trees, for AGX
python experiments/traces/cap_context.py \
  dataset/external/freeinference_agentic/freeinference_agentic_20260706T10_2h_blksz_16.jsonl \
  131072
```

## Validation

`experiments/validation/` holds the regression and eviction-policy checks and their outputs.
[docs/hbf-plus.md](../docs/hbf-plus.md#validation) describes the commands and results.
