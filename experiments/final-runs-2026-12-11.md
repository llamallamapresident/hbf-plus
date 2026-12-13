# Final runs of 12/11/2026: plan and predictions

Written on 2026-12-11 at 15:27 EST, before any result of these runs exists.
This file is committed before any instance starts, so every cell's recorded commit contains it.

## What runs

- **Code:** the `simon/final-runs` branch at 18e5705, which is the team's f8e6dc1 plus the cleanup (#6), the slide 8 coverage experiments, the parameter scenarios, three matrix fixes and the launcher's project tag.
  The commit that adds this file changes nothing else.
- **Machines:** Amazon Web Services (AWS) us-east-1, m7a.16xlarge spot instances (64 vCPUs, 256 GiB), 60 workers each.
  The account's spot quota is 256 vCPUs, so at most 4 run at once.
  Each instance has a hard shutdown timer and terminates itself when its shard is done.
- **Storage:** results go to a fresh S3 prefix, `hbf-plus/final-2026-12-11/`, so no earlier result is reused.
- **Cells and core-hours,** estimated from the wall time of the same or the closest committed cell:

| Batch | Experiments | Cells | Core-hours |
|---|---|---|---|
| 1 | every experiment of f8e6dc1 | 2,342 | 517.0 |
| 2 | DRAM, E6D, SCEN | 1,152 | 310.0 |
| 3 | TORNADO, BUDGET, E4D, E6Z, E6R, E6P, AGXW | 1,700 | 455.9 |
| | total | 5,194 | 1,282.9 |

## Ladder

A failed rung stops the ladder until the cause is fixed locally.

1. **Local:** the unit suite (265 tests pass) and a smoke-window run of SMOKE, SMOKEX and one cell each of SCEN Max and Pessimistic: 90 cells ok, and 26 expert-placement cells skipped because the laptop has no torch.
2. **AWS smoke,** three instances at once:
   - two run the 192 measured-kernel cells of MEAS and MEASA (`up MEAS MEASA --machines 2 --match _vllm`), estimated at 36 minutes of simulation, with a 75-minute cap;
   - one runs SMOKE, SMOKEX and AGXW (206 cells), estimated at 20 minutes, with a 60-minute cap.
   It checks the code package, the S3 sync, the instance role, the torch install for the expert-placement cells, the public traces, and control C1.
   Its results count: the waves skip any cell whose result is already on S3.
3. **Wave 1:** batch 1 on 4 instances, estimated at 138 to 151 minutes of simulation per instance, with a 240-minute cap.
4. **Wave 2:** batches 2 and 3 on 4 instances, estimated at 200 to 209 minutes per instance, with a 300-minute cap.

An interrupted or capped shard is relaunched with `--indices`; its finished cells are kept.

## Money

- Spot prices for m7a.16xlarge in us-east-1 on 12/11 were $1.10 to $1.74 an hour.
- Expected: about 28 instance-hours with setup, which is $31 to $49.
- Worst case, with every instance running to its cap at $1.74: 39.5 instance-hours, $69.
- Disks (60 GB gp3 per instance) and S3 add under $1.
- Cap approved by Simon: $90.
  Before wave 2, if the money spent plus wave 2's worst case exceeds $90, the runs stop and Simon decides.

## Controls

- **C1, exact reproduction:** the 192 `_vllm` cells of MEAS and MEASA read the measured vLLM tables on `hgx_b200_8x_xdr`, which nothing on this branch changes.
  Each must reproduce its committed `summary.csv` row in every column the committed file has, except `sim_wall_s` and the code version.
  Columns added since (`dram_hit_tokens`, `moe_rank_imbalance`, `code_commit`, `code_dirty` and the budget fields) are not in the committed file and are not compared.
  Any difference stops the analysis until it is explained.
- **C2, known answer:** BUDGET's SLC arms hold HBF writes to 54.8 drive writes per day (DWPD).
  Where the unbudgeted cell with the same system, policy, trace and load (in E2, EXTRA or E3C) writes less than that, the arm's `budget_denied_blocks` must be 0 and its SLO capacity must equal the unbudgeted arm's.
  Every committed E2 HBF cell writes less, at most 23.6 DWPD (8H+4F on traceB at 2x).
- **C3, known answer:** in the DRAM arms, `dram_hit_tokens` must be above 0 on traceA, where prefixes repeat.
- **C4, determinism:** six TORNADO settings change no delivered rate (P/E cycles at min and max, read energy at min, write energy at min, power budget at max, link bandwidth at max), 396 cells.
  Each must equal SCEN's base cell with the same system, policy, trace and load in every column except `experiment`, `cell`, `system`, `sim_wall_s`, the code version, `pe_cycles`, `life_years`, `flash_power_w_per_device` and `read_bound`.
- **C5, determinism across experiments:** the 63 SCEN cells whose configuration equals a batch 1 cell's (8H+SSD4 and the base arms) must equal that cell's row apart from `experiment`, `cell`, `system`, `label`, `sim_wall_s` and the code version.
- **Smallest detectable effect:** for SLO capacity ratios, about ±0.05 to ±0.08, the load grid's step near capacity after interpolation.
  For C1, C4 and C5, any difference.

## Predictions

The SLO (service-level objective) capacity is the highest load at which 95% of requests meet the latency limits, interpolated on the load grid.

| # | Quantity | Prediction | Basis | Counts against | What it changes |
|---|---|---|---|---|---|
| P1 | SLO capacity of every analytical system in batch 1, against the committed rows | rises 4% to 10% | the 12/01 traceA rerun with a measured-like all-reduce price | any system falling by more than 0.08 in ratio | the absolute capacities in the report |
| P2 | Loss from halving HBM with the same SSDs (`\PKGLOSS`, committed 15%) | 12% to 20% | the per-step penalty rises from 1.15 to 1.28, and queues shorten | outside 8% to 25% | the halved-HBM headline |
| P3 | Gain of HBF beside full HBM with blocking writes (`\MEDIAGAIN`, committed 13%) | 8% to 16% | write stalls set it, and HBM speed does not | below 5% | the full-HBM headline |
| P4 | HBF beside full HBM with background writes (committed 0%) | within ±3% of 8H+SSD4 | write bandwidth is far from binding, 0.4 to 4 GB/s against 27 GB/s | above 5% | the full-HBM headline |
| P5 | Halved against full HBM mean latency at low load | 1.20 to 1.35 | the kernel ladder's 1.28 with measured all-reduce times | outside 1.1 to 1.5 | the request-level latency number |
| P6 | SSD and HBF life in the MID cells | within ±15% of committed | write volume per request is unchanged, and run duration shifts | beyond ±30% | the endurance and cost rows |
| P7 | DRAM in front of 4 SSDs against 4 SSDs, drop-in saves | 0% to +10% SLO capacity | DRAM serves repeated prefixes, and drop-in SSD writes still hold steps | above +20% | the DRAM paragraph |
| P8 | Dense FFN weights in HBF, all weights on 4H+4F, against E2 | SLO capacity falls by more than 15% | the smoke run added 12.6 to 19.5 ms mean time between tokens | a gain | the weights-in-HBF paragraph |
| P9 | SCEN: SLO capacity of 8H+4F across the 5 sets | spread under 10% with background writes, larger with blocking writes | media speed moves latency by a few percent once input and output are batched | Pessimistic above Base by more than the resolution | the parameter-range figure |
| P10 | TORNADO: the largest swing | a write-path parameter (write rate or program time) with blocking writes | blocking saves wait on writes | a read parameter largest with blocking writes | which parameter the report names |

The coverage experiments without a prediction (E4D, E6Z, E6R, E6P, AGXW, and BUDGET's SSD and TLC arms) are reported as measured.
Every prediction is reported, hit or miss.

## What these runs cannot say

- They are simulations: no HBF part exists.
- The KV-cache studies use one node with tensor parallelism 8 and Qwen3-32B.
- The measured all-reduce comes from vLLM's custom kernel on a stock B200, and the halved-HBM package has never been measured.
- The cell times above are estimates from earlier runs on the old all-reduce topology, so wave times may differ.

## Changes after the AWS smoke run (2026-12-11 17:49 EST)

The text above is unchanged from the commit that preceded every result.
These changes follow the smoke run and precede any batch result outside it.

- **Smoke outcome:** the three instances ran from 16:00 to 16:39 EST on 9dc8ae5.
  - C1: 169 of the 192 cells reproduce their committed rows in every committed column, and none differs.
    The other 23 (22 on traceB, 1 on coder) were killed by the kernel for memory (exit -9) about 450 seconds in, with 60 full-trace cells running at once.
    One of them, rerun alone on a laptop, reproduces its committed row and peaks at 4.9 GB of resident memory.
  - SMOKE 6 of 6 and SMOKEX 110 of 110 are ok, the expert-placement cells included, and every cell records the pre-registered commit and the expected topology.
  - AGXW: 85 of 90 are ok.
    Five overloaded cells (weka-closed at concurrency 48 and 96, mean prefill time above 100 seconds) stop with "AgentX cancellation timed out with 110 unacknowledged requests": requests still in flight at the end of the profile do not acknowledge cancellation within the replay's 10-second limit.
  - Cell times were 1.03 times the committed ones (0.98 to 1.08), so the estimates above hold.
- **Workers:** 44 per instance instead of 60, and a second pass on 16 workers reruns any cell the first pass did not finish (`launch.py up --retry-workers 16`).
  The launcher change is the only code change, and it touches no simulator or matrix code.
- **One launch instead of two waves:** batches 1 to 3 run together on 4 instances, estimated at 429 to 456 minutes of simulation each, with a 600-minute cap.
  At 44 workers two waves would take longer and need a second approval mid-evening.
  The worst case, 4 instances to the cap at $1.74 an hour, is $70, and the smoke run cost about $3, so the $90 stop rule holds before the launch.
- **AGXW's five cells** stay as they are in this launch and are reported as failed at overload.
  Whether they bound a capacity is checked against the cells at lower concurrency before any rerun with a longer cancellation limit.
