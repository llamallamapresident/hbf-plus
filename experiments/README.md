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
| `matrix_moe.py` | The MoE experiments (E6, E6B) and their routing: the measured profile of `data/moe_routing/` |
| `matrix_robust.py` | The robustness experiments: closed-loop agent replay (AGX) and measured kernel latencies (MEAS, MEASA) |
| `matrix_coverage.py` | The coverage experiments: built mechanisms that no earlier experiment ran |
| `matrix_scenarios.py` | The device scenario experiments (SCEN, TORNADO) |
| `matrix_fixed.py` | The step-cost experiment (FIXED): the package comparison under the `practice` and `sota` profiles |
| `scenarios.csv`, `scenarios.py` | The HBF stack's parameter sets and their loader, which checks units, ranges and that each whole set delivers its stated rates |
| `cells.py` | The cell record that the `matrix` modules build |
| `run.py` | Runs cells in parallel and keeps each cell's inputs next to its result |
| `summarize.py` | Turns finished cells into `results/summary.csv` |
| `migrate_ssd_endurance.py` | Recomputes the SSD endurance columns of a `summary.csv` written before the SSD write budget used the drive's rated capacity, without the raw cells |
| `rerun_sample.py` | Reruns a sample of finished cells and compares them with `results/summary.csv` |
| `analyze.py`, `analysis/` | Figures, tables and the cost model from `summary.csv` (one `analysis` module per group of experiments) |
| `step_breakdown.py` | The parts of one Qwen3-32B decode step (HBM reads, launches, all-reduces) on the full- and half-HBM packages under three all-reduce settings; `--ladder` prints the kernel optimization ladder, and `--profiles` the step under each step-cost profile ([docs/step-cost.md](../docs/step-cost.md)) |
| `kernel_ladder.py`, `ladder_tables.py` | The kernel optimization ladder: the decode step with one production optimization added per rung, from the analytical model to the fastest measured B200 kernels and the HBM speed of light |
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
CALX, X1, X2, BLOCK and AGX also need the converted traces of [Public traces](#public-traces).
`dataset/bailian`, `dataset/windows` and `dataset/external` may be symbolic links to another checkout's copies.
Git ignores them either way, so they do not mark a run's code version as changed.

## Running

```bash
python experiments/run.py --list                        # experiments, cells and finished cells
python experiments/run.py SMOKE                         # six cells, one per feature
python experiments/run.py E2 --workers 12               # run locally; finished cells are skipped
python experiments/run.py E2 --match coder_wfull_x0.5   # only cells whose id contains the text
python experiments/run.py E2 --shard 0/2                # cells 0, 2, 4 and so on, for one of two machines
python experiments/summarize.py
python experiments/summarize.py --only FIXED            # replace one experiment's rows, keep the rest
python experiments/run.py NOTIER --workers 2            # the no-tier node, about 35 minutes on two workers
python experiments/summarize.py --only NOTIER           # then analyze.py writes its macro
python experiments/analyze.py
```

`summarize.py` rebuilds `summary.csv` from every cell folder present, so it needs all of them.
A checkout that holds only some cell folders adds an experiment with `--only`, which keeps every other row as it is.

Each section of the short report (`overleaf-short/`) reruns from the experiments below, followed by `summarize.py` and `analyze.py`.
The core-hours are the committed rows' recorded wall times (`sim_wall_s`); sections share experiments, and all 21 together take about 1,185.
The final runs used four AWS m7a.16xlarge spot instances (64 vCPUs and 256 GiB each) with 44 workers each through `aws/launch.py`, and a laptop with 16 GB runs two cells at once.

```bash
python experiments/run.py E1 E1C E1M FIXED                                    # H1 and Table 3, about 217 core-hours
python experiments/run.py E2 E2B E3C WINDOWS WIDTH BUDGET MEAS SCEN TORNADO ROOMBW  # H2 and Figure 1, about 692
python experiments/run.py E2 E2B E3C NOTIER DRAM AGX                          # H3 and Table 4, about 291
python experiments/run.py E2 E3                                               # H4 and Table 5, about 68
python experiments/run.py E5 E3C BUDGET MEAS MEASA SCEN TORNADO BLOCK         # H5, about 699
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
  `summarize.py` copies the revision into the `code_commit` and `code_dirty` columns of `summary.csv`, which stay empty for cells that do not record it.
- `log.txt` and `status.json` record the run, and `result.json` is TokenSim's result.

A cell is finished when `result.json` exists.
A cell takes 1 to 30 minutes of one core.
The matrix has 6,126 single-node cells, 116 of them SMOKE and SMOKEX.
The 5,297 finished cells of the final runs of 12/11/2026 took about 1,368 core-hours by their recorded wall times (`sim_wall_s`).
FIXED's 758 cells, run on 12/13/2026, took about 122 more.
NOTIER's 8 cells, run on 12/15/2026 on a laptop (Apple M4 Pro, 48 GB) one or two at a time, took about 1.1 more, WIDTH's 48 cells, run the same day on the same laptop two at a time, about 1.1 more, and ROOMBW's 8 cells, run the same way, about 0.5 more, so `summary.csv` holds 6,119 finished cells.
The 1,425 finished cells of the coverage experiments (SMOKEX aside) took about 374 of them, and the 1,422 cells of SCEN and TORNADO about 443.
Machines short of memory can rerun failed cells with fewer workers.
An AGX cell holds all 392 WEKA trees in memory and peaks near 4 GB, so AGX needs at most one worker per 4 GB of memory.

### Rerunning a sample

`rerun_sample.py` checks that the code still produces the committed `summary.csv`.
It picks cells across the experiments, reruns them two at a time and compares each rerun's summary row with the committed row.
The committed rows predate the `hgx_b200_8x_xdr_measured` topology (see [The experiments](#the-experiments)), so analytical cells compare equal only when their cluster uses `hgx_b200_8x_xdr`.

```bash
python experiments/rerun_sample.py --n 30 --seed 2430 --list   # the pick, and the cells this machine skips
python experiments/rerun_sample.py --n 30 --seed 2430           # rerun and compare
python experiments/rerun_sample.py --experiments WINDOWS --n 3  # three 20-minute windows, about a minute
python experiments/rerun_sample.py --experiments NOTIER --n 8  # every NOTIER cell, about 35 minutes on two workers
python experiments/rerun_sample.py --cells sample.txt           # one "EXPERIMENT CELL_ID" line per cell
```

The pick visits the experiments in a seeded random order and takes one cell from each per round.
A pick of 30 cells therefore includes every one of the 22 experiments in `summary.csv`.
The same seed, `summary.csv` and matrix give the same pick.
Each cell runs through `run_cell` of `run.py` into a new temporary directory, so `experiments/results/` stays unchanged.
`--out DIR` keeps the reruns in `DIR`, and a later run with the same `DIR` compares the finished cells without running them again.

A full-trace cell peaks near 3.7 GB of memory, so a laptop with 16 GB runs two cells at once, the default of `--workers`.
With the Bailian traces and the BLOCK traces that `coarsen.py` builds from them, and without the public traces or `torch`, 24 of the 30 cells of the default pick run.
Their committed wall times add up to 6.0 hours, about 3.0 hours on two workers.

`summarize.row_for` turns each rerun into a summary row, and the script compares it with the committed row field by field as text.
The comparison leaves out the run's wall time (`sim_wall_s`) and its code version (`code_commit` and `code_dirty`).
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
| SMOKE | every feature once on 400 requests | 6 |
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
| TORNADO | each HBF parameter at its min and its max with the others at Base, at SLO capacity | 1,056 |
| E6 | MoE: expert placement under the measured routing profile and under Zipf with exponent 1, and expert weights held in HBF | 54 |
| E6B | MoE weights in HBF with the 1 TB/s consensus stack | 18 |
| WINDOWS | the package comparison on five 20-minute traceA windows, for intervals | 50 |
| EXTRA | coder loads above 0.8x for the full-HBM and paper SSD systems | 24 |
| BLOCK | traceA paged and shared in 128- and 512-token blocks (`traces/coarsen.py`), against E2's 16-token cells | 36 |
| ABL | the device model added one piece at a time, with drop-in and asynchronous saves | 160 |
| CALX | where each public trace saturates | 40 |
| X1 | package organization on the public traces | 201 |
| X2 | write policies on the public traces | 96 |
| AGX | WEKA agent trees replayed in closed loop over the number of concurrent trees, with drop-in and asynchronous saves | 90 |
| MEAS | the full-HBM package comparison with measured vLLM kernel tables and with the analytical model, both on the stock B200 | 195 |
| MEASA | MEAS with asynchronous saves | 195 |
| SMOKEX | each arm of the coverage experiments below once on SMOKE's 400 requests, except AGXW | 110 |
| E6D | dense (Qwen3-32B) feed-forward weights held in HBF, half or all, against E2 | 186 |
| AGXW | AGX's closed-loop agent replay with second-hit admission and write-back with reuse | 90 |
| DRAM | CXL memory expanders and host-DRAM tiers against SSDs and HBF at 8 and 4 HBM stacks, drop-in and asynchronous saves | 600 |
| BUDGET | SLO capacity under the DWPD write budget that holds SSD and HBF writes to a five-year life | 303 |
| E4D | E4 with blocking (drop-in) writes | 80 |
| E6Z | MoE placement and experts in HBF under Zipf routing with exponents 1.2, 1.5 and 2 | 42 |
| E6R | MoE EPLB placement with 16, 32 and 64 redundant experts | 12 |
| E6P | weights in HBF without prefetch, for E6's MoE arms at E6's loads and E6D's dense all-weights arms on E6D's grid | 117 |
| FIXED | the package controls, host DRAM in place of the SSDs and the paper's HBF-2 against SSD12 under the `practice` and `sota` step-cost profiles and the `ragged` control, on traceA and traceB | 758 |
| NOTIER | a node with no offload tier (8 HBM stacks, the store admits no block), at the two E2 loads around its crossing on each Bailian trace | 8 |
| WIDTH | the half package at tensor-parallel width 1: 8H+SSD4 and 4H+SSD4 as eight one-GPU replicas, on traceA and coder, drop-in and asynchronous saves | 48 |
| ROOMBW | the half package's two changes one at a time on traceA with drop-in saves (96 GiB at 8 TB/s, 192 GiB at 4 TB/s) beside 8H+SSD4 and 4H+SSD4, at the two loads 0.05 apart around each crossing | 8 |

FIXED (`matrix_fixed.py`) asks how the fixed per-step cost changes the cost of halving HBM.
Each cell's label names its step-cost profile ([docs/step-cost.md](../docs/step-cost.md)), and the cells without a profile are those of E2, E3C, DRAM and E1.
The `ragged` control keeps the main runs' latency model and changes only how attention launches are counted, as both profiles also do.
Each profile's loads sit 0.25 apart and reach past the capacity its steps should give, so one pass brackets every crossing.

EXTRA files its cells under the experiments they extend: 3 under E1, 12 under E1C, 6 under E2 and 3 under E2B.
`summary.csv` therefore holds more rows for those four experiments than their grids have.
`matrix.py` explains how each experiment chooses its systems and loads.
SCEN and TORNADO run 4H+4F and 8H+4F with drop-in saves and with write-back with reuse, on traceA and coder over the load grid of E2 and EXTRA.
[docs/hbf-plus.md](../docs/hbf-plus.md#device-scenarios) describes their parameter sets and how to edit them.

Every cell holds the following conventions.

- TokenSim's analytical latency model, the only one that sees a change of HBM bandwidth.
  The measured arm of MEAS and MEASA uses TokenSim's vLLM operator tables for the B200 instead.
- Paged attention with 16-token blocks unless BLOCK says otherwise, at most 256 running sequences and 8,192 batched tokens per step.
- Open-loop arrivals at the trace's timestamps divided by the load, except AGX, which replays agent trees in closed loop.
- Tensor parallelism over one 8-GPU B200 node (TP8; WIDTH runs width 1), with expert parallelism over the same GPUs (EP8) for the MoE model.
  The analytical cells use the `hgx_b200_8x_xdr_measured` topology, which prices the all-reduce from the B200's measured vLLM custom all-reduce and every other collective as upstream ([operator-latency-model.md](../docs/operator-latency-model.md#b200-measured-all-reduce)).
  The measured arms of MEAS and MEASA keep upstream's `hgx_b200_8x_xdr`.
  Every row of the committed `summary.csv` except those of NOTIER, WIDTH and ROOMBW ran on `hgx_b200_8x_xdr`, as its cells' `cluster.json` files record, because the measured topology was added after those runs.
  A rerun of an analytical cell with the current matrix prices its all-reduces lower and differs from the committed row.
- The device model of `systems.py` ([docs/hbf-plus.md](../docs/hbf-plus.md#device-model)) on every default system, none of it on the paper's systems as printed, and one piece at a time in E1C and ABL.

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

E6D moves half or all of Qwen3-32B's feed-forward weights to the HBF stacks of 4H+4F, 2H+6F and 8H+4F on E2's grid, so E2's cells are its control.
`hbf_weights` prefetches by default, so E6 and E6D read weights without a per-layer latency, and E6P turns prefetch off.
E6P's dense arms are the prefetch-off twins of E6D's all-weights (`w100`) arms on the same grid, so they give an SLO capacity, and its MoE arms keep E6's loads.

AGXW needs the closed-loop WEKA trees of AGX, and E4D repeats E4 with drop-in saves.
The EPLB arms of E6Z, E6R and E6P need PyTorch (the `eplb` extra).
Under Zipf routing with exponent 1 or more, `moe_imbalance` (the busiest expert over the mean) reads 16 in every cell, because a token picks an expert at most once and the top share is capped at 1/8.
E6Z and E6R therefore compare `moe_rank_imbalance`, the busiest GPU's routed load over the mean.

SMOKEX runs each arm of the other coverage experiments once on SMOKE's window and marks the EPLB cells `eplb: true`.
SMOKE's 400 requests fit in the GPU's KV cache, so a SMOKEX cell exercises store writes but not store reads.

NOTIER is `8H` with no offload tier: the store policy `off` (`admission_policy: never`) admits no block, so no step saves or loads KV and the GPU's prefix cache is the only cache.
E2's `8H+SSD4` and `8H+4F` are its controls, and on each Bailian trace it runs only the two loads of E2's grid with EXTRA on either side of its 95% crossing.

WIDTH asks how much halving HBM loses when Qwen3-32B runs at tensor-parallel width 1, as eight one-GPU replicas, instead of width 8.
A cell runs one replica (`tp: 1`, which `systems.cluster_config` reads) on its share of the trace (`replica`).
`run.replica_trace` deals whole sessions round robin to the eight replicas in the order of their first turn and keeps the timestamps, so a load is the same node-wide request rate as at width 8.
The replica keeps one GPU's share of the tier, as every cell does, so it has an eighth of the four SSDs; this assumes a router that keeps each session on one replica.
Replicas 0 to 2 run at the two loads around each arm's 95% crossing.
`analysis/report_numbers.py` pools their SLO shares at each load, weighted by requests, before it finds the crossing (`WIDTHLOSS` for drop-in saves, `ASYNCWIDTHLOSS` for asynchronous ones).
E2 and E3C are the controls at width 8.
`python experiments/run.py WIDTH --workers 2`, then `python experiments/summarize.py --only WIDTH` and `python experiments/analyze.py`, rerun it.
Its 48 cells took about 68 minutes of one core on an Apple M4 Pro laptop, and each peaked under 1.5 GB of memory.

ROOMBW asks which of the half package's two changes, KV room or HBM bandwidth, loses its capacity at width 8.
`4H+SSD4bw800` is 4H+SSD4 with 8H's 8 TB/s (`b200_sxm_4hbm_bw800`), and `8H+SSD4bw400` is 8H+SSD4 with 4H's 4 TB/s (`b200_sxm_8hbm_bw400`); each device file is its B200 base with the other package's HBM bandwidth.
On traceA with drop-in saves, the two arms, 8H+SSD4 and 4H+SSD4 each run the two loads 0.05 apart around their 95% crossing, so the four capacities share one load spacing (E2's grid steps by 0.25).
`analysis/report_numbers.py` writes each arm's loss against 8H+SSD4: `ROOMBWPKGLOSS` for 4H+SSD4, `BWONLYLOSS` for 192 GiB at 4 TB/s and `ROOMONLYLOSS` for 96 GiB at 8 TB/s.
`python experiments/run.py ROOMBW --workers 2`, then `python experiments/summarize.py --only ROOMBW` and `python experiments/analyze.py`, rerun it.
Its 8 cells took about 31 minutes of one core on an Apple M4 Pro laptop, two at a time, and each peaked under 5 GB of memory.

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
| `t_capacity_policies` | E2, E2B, E3C | SLO capacity relative to `8H+SSD4` under drop-in and asynchronous writes |
| `f4_policies`, `t_policies` | E3 | Flash writes of each write policy relative to drop-in |
| `t_endurance`, `t_endurance_compact` | E2, E3 | Node writes per day and flash life for each policy |
| `t_traffic` | E1, E2, E3 | Flash traffic per trace against Table 8 of "HBF Sucks?" |
| `f5_eviction`, `t_eviction` | E4 | Flash-served tokens for each eviction policy and admission rule |
| `f6_sensitivity`, `t_sensitivity`, `t_presets` | E5 | One stack parameter at a time, and whole stacks from other sources |
| `t_ablation` | ABL | Largest latency change from each piece of the device model |
| `f10_block`, `t_block`, `t_block_long` | BLOCK, E2 | traceA in 16-, 128- and 512-token blocks |
| `f7_moe`, `t_moe`, `t_moe_long`, `t_placement` | E6, E6B | MoE expert placement and expert weights held in HBF |
| `f9_cost`, `t_cost` | E2, E2B | Cost per token and the HBF price that breaks even |
| `t_cost_sensitivity`, `t_cost_sensitivity_long` | E2, E2B, E3C | The 8H+4F break-even price and cost per token under other GPU, SSD and HBM3e prices |
| `f11_traces`, `t_traces` | CALX, X1 | SLO capacity on the public traces |
| `t_trace_policies` | X1, X2 | Write policies on the public traces |
| `t_closed_loop`, `t_closed_loop_compact`, `t_closed_loop_long` | AGX | Closed-loop capacity in concurrent trees (the compact table is the report's), and SLO attainment, latency and throughput at every concurrency |
| `t_measured`, `t_measured_coverage` | MEAS, MEASA | Capacity ratios over 8H+SSD4 under measured and analytical latencies, and where the measured latencies came from |
| `t_dram` | DRAM, E2, E3C | SLO capacity of each CXL and host-DRAM arm relative to 4 SSDs at the same HBM |
| `t_budget`, `t_budget_vs_ssd` | BUDGET, E2, SCEN | SLO capacity under a five-year write budget relative to no budget, and relative to the budgeted `8H+SSD4` |
| `t_dense_weights`, `t_moe_prefetch` | E6D, E6P, E2, E6 | Dense feed-forward weights in HBF, and weight reads without prefetch |
| `t_expert_skew`, `t_moe_hbf_skew` | E6, E6Z, E6R | Rank imbalance and time between tokens under heavier routing skew and more EPLB copies |
| `t_agent_writes` | AGX, AGXW | Closed-loop capacity and flash writes of the four save policies |
| `t_rules_blocking` | E4, E4D | The best eviction and admission rule with background and with blocking writes |
| `f_scenarios`, `t_scenarios`, `t_tornado` | SCEN, TORNADO | SLO capacity relative to `8H+SSD4` across the HBF parameter sets, and with one parameter at a time at each end of its range |
| `f_ranges_capacity`, `f_ranges_drivers`, `f_ranges_cost`, `t_ranges` | E2, E2B, E3C, BUDGET, MEAS, SCEN, TORNADO and the cost grid | Each headline result with its floor, ceiling and center: capacity over the traces, what moves the `8H+4F` gain, and the break-even HBF price over the 27 price sets |
| `t_trace_stats`, `t_trace_stats_long` | none | Workload statistics of every trace, read from the trace files |

## Public traces

`experiments/traces/` converts public traces to TokenSim's JSONL with 16-token hash ids under `dataset/external/`, which git ignores.
Each script's docstring gives the source, revision, license, download command and conversion rule.
[references/README.md](../references/README.md#traces) lists every trace with its revision and license.
The converters need the `experiments` extra (`orjson`, `zstandard` and the `hf` command of `huggingface_hub`).
`cap_context.py` drops requests above 128K tokens, and `coarsen.py` builds the BLOCK traces.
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
python experiments/traces/coarsen.py dataset/bailian/qwen_traceA_blksz_16.jsonl 128
python experiments/traces/coarsen.py dataset/bailian/qwen_traceA_blksz_16.jsonl 512
```

## Validation

`experiments/validation/` holds the regression and eviction-policy checks and their outputs.
[docs/hbf-plus.md](../docs/hbf-plus.md#validation) describes the commands and results.
