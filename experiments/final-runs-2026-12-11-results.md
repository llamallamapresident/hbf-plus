# Final runs of 12/11/2026: results

**Outcome.** mixed
**Positive control.** The 192 measured-kernel cells reproduce their committed rows exactly (C1, 192 of 192); the loose SLC write budget denies no block in any of its 120 cells and leaves the 104 that have an unbudgeted twin equal to it (C2); the 396 TORNADO cells that change no rate equal SCEN's base (C4); the 63 SCEN cells that repeat a batch 1 cell equal it (C5). C3 holds in 9 of 10 store arms and fails in 8H+DRAM1T, explained below.
**Detectable effect.** About ±0.05 to ±0.08 in SLO capacity ratio on the main load grids, as pre-registered; a factor of 2 in load on CALX's 4, 8 and 16 grid; any difference for C1, C2's row comparison, C4 and C5.

The plan and the predictions are in [final-runs-2026-12-11.md](final-runs-2026-12-11.md), committed before any result.
This note reports every control and every prediction, hits and misses.

## What ran

- Smoke: 3 instances from 16:00 to 16:39 EST on 12/11/2026, at 9dc8ae5.
- Full run: 4 m7a.16xlarge spot instances in us-east-1, launched at 17:54 EST on 12/11/2026 at 93c6e86, which differs from 9dc8ae5 only in the launcher, its test and the plan's amendment.
- Command: `python experiments/aws/launch.py up <every experiment except SMOKEX and AGXW> --machines 4 --workers 44 --retry-workers 16 --cap-min 600 --tag all`.
- The shards finished at 01:29, 01:57, 02:03 and 02:22 EST on 12/12/2026, and each instance terminated itself.
- Outputs: `s3://cs2430-runs-165337435679/hbf-plus/final-2026-12-11/`, 5,297 cells with a `result.json`, 25.8 GB.
- `summary.csv`, the figures, the tables and `numbers.tex` were regenerated from them with `summarize.py` and `analyze.py`.

## Cost

- Instance time from launch to each shard's finish: 32.3 instance-hours.
- At the 12/11 spot range of $1.10 to $1.74 an hour that is $36 to $56, and the smoke run added about $3.
- The billed amount is not read yet: AWS Cost Explorer lags by about a day.
- Everything stayed under the $90 cap approved for these runs.

## Completeness

- 5,297 of 5,304 cells finished.
- The 23 measured-kernel cells that the smoke run lost to memory kills were rerun in the full run.
  For 16 of them the `result.json` comes from the full run while `status.json`, `log.txt` and `cell.json` still hold the smoke run's files (see What went wrong).
  The shard logs record each of the 16 as ok, and all 16 reproduce their committed rows under C1.
- 7 cells failed, all closed-loop AgentX replays past overload: 2 in AGX (8H+SSD4 asynchronous at 48 trees, 8H+SSD16 drop-in at 96) and AGXW's 5 from the smoke run.
  Each stops with "AgentX cancellation timed out", as recorded after the smoke run.
- None of the 7 bounds a capacity: in every curve with a missing point the crossing of 90% lies between 56 and 64 trees, with the points at 40 and 56 above 90%, or far below the missing point.
  Under the rule written after the smoke run, none is rerun.
- Every other cell records a clean 9dc8ae5 or 93c6e86 and the expected all-reduce topology.

## Controls

| Control | Result | Verdict |
|---|---|---|
| C1, exact reproduction | 192 of 192 measured-kernel cells equal their committed rows in every committed column | holds |
| C2, loose SLC budget | 120 cells, 0 denied blocks, every one under 54.8 DWPD; the 104 with an unbudgeted twin equal it in every column except the labels; 16 of 16 arms have equal SLO capacity | holds |
| C3, DRAM hits on traceA | hits in 12 of 12 cells of 4H+DRAM1T, 4H+DRAM2T, 8H+DRAM2T and each DRAM1T arm above SSD4 or 4F; the CXL8 arms, whose expanders are the store tier, record tier hits in 12 of 12; 8H+DRAM1T records 0 of 12 | fails in 8H+DRAM1T |
| C4, determinism | 396 of 396 equal | holds |
| C5, across experiments | 63 of 63 equal | holds |

> Superseded 12/13/2026: the counters below do not show that every block in DRAM is also in HBM, so the explanation that follows is a hypothesis that no run has tested.
> They show that 8H+DRAM1T records no DRAM hit on traceA, traceB and coder, while thinking records hits in 7 of its 15 cells, so a DRAM share smaller than HBM's KV does not by itself rule hits out.
> The store's prefix scan stops at the first missing or unready block, and DRAM keeps its own access order and readiness rules, so capacity alone does not decide which blocks each tier holds, and no run traced residency.
> What the counters do support is narrower: on those three traces 8H+DRAM1T gains without DRAM serving any read.

The C3 failure has a capacity explanation.
8H+DRAM1T gives each GPU a 128 GiB share of host DRAM, and each GPU's own KV cache holds 5.91 million tokens at 32 KiB, 180 GiB (our arithmetic).
The store saves every block and evicts the oldest, and so does HBM, so with a smaller DRAM every block in DRAM is also in HBM and no load can hit it.
8H+DRAM2T (256 GiB a GPU) and 4H+DRAM1T (84 GiB of KV a GPU) both record hits, as this explanation requires.
The control's bar is unchanged: 8H+DRAM1T is reported as a store arm with no usable tier.

Scenario settings take effect: on 8H+4F with drop-in saves on traceA at 1.5x, the total save wait is 9.2 s with the Optimistic set, 28.9 s with Base and 52.1 s with Pessimistic, and mean latency moves 2.6%.

## Predictions

> Superseded 12/12/2026: two cells of this table were misread from the check output, and the tables of `experiments/analysis/weights.py` and `scenario_sets.py` show the right values.
> P8's largest 4H+4F loss is 16% (thinking, 16.5% before rounding), not 17% (`tables/t_dense_weights.csv`).
> P10's largest swing is 0.4% of 8H+SSD4's capacity, in 4H+4F with write-back with reuse (read latency on traceA, write bandwidth on coder), not 0.3% with a write-path parameter and blocking writes (`tables/t_tornado.csv`).
> P10's verdict, below the resolution, is unchanged.

| # | Prediction | Measured | Verdict |
|---|---|---|---|
| P1 | every analytical batch 1 system's SLO capacity rises 4% to 10% | 203 groups with interior capacities: geometric mean +4.3%, median +2.0%, 10th percentile +0.2%, 90th +13.2%; 196 rise by up to 19%, 7 fall, 1 by more than 0.08 | mixed |
| P2 | `\PKGLOSS` 12% to 20% | 16% (was 15%) | hit |
| P3 | `\MEDIAGAIN` 8% to 16% | 13% (was 13%) | hit |
| P4 | 8H+4F with background writes within ±3% of 8H+SSD4 | 0% (was 0%) | hit |
| P5 | halved against full HBM latency 1.20 to 1.35 | `\PAPERTRACEA` 1.22 (was 1.16) | hit |
| P6 | life in the MID cells within ±15% | 48 cells, 0.943 to 1.000 of committed | hit |
| P7 | DRAM1T above SSD4 against SSD4, 0% to +10% | 0.997 to 1.024 over both HBM sizes, both policies and four traces | hit |
| P8 | dense weights all in HBF on 4H+4F lose more than 15% | 5% (traceB) to 17% (thinking), 13% geometric mean | miss on size, direction holds |
| P9 | 8H+4F across the 5 sets: under 10% with background writes, larger with blocking writes | 0.0% to 0.1% with background writes, 0.5% with blocking writes | first part hit, second part below the resolution |
| P10 | a write-path parameter swings most with blocking writes | the largest swing is 0.3% of 8H+SSD4's capacity (power budget, or write bandwidth for 4H+4F on traceA) | below the resolution |

P1's one falling group is CALX's 8H+SSD4 on freeinference, from 8.2x to 6.3x native load.
Its 8x point went from 97.4% to 91.5% of requests within the SLO, so the crossing moved down one step of a grid whose steps double.
At that point the mean time to first token tripled (0.25 s to 0.74 s) while 4H+4F at the same load improved (85.9% to 89.8%), a change in queueing near saturation.
The other falls are smaller: X1's 2H+6F on weka by 5.2%, X1's 8H+SSD4 and 8H+SSD16 on freeinference by 2.2% and 2.0%, and three groups by 0.1%.
All four falls above 1% are on the public traces.
P1's range was too narrow: the measured all-reduce lifts capacity by up to 19%, depending on how much of each step it took.

P8's miss: on 8H+4F the same arm loses 10% to 15% (12% geometric mean), and on 2H+6F it loses nothing (−1% to +8.5%).
P9 and P10 show that across the parameter range the media change latency by a few percent and SLO capacity by less than the test resolves.

## Coverage experiments, as measured

- **BUDGET, SSD:** holding 8H+SSD4's writes to the CM7-V's five-year rating raises its SLO capacity with drop-in saves by 14% on traceA, 23% on traceB and 11% on coder (0.5% on thinking), because denied saves no longer hold decode steps.
  On traceA the budgeted 8H+SSD4 reaches 1.764x native load against 8H+4F's 1.796x.
  With write-back with reuse the budget changes capacity by 0.2% or less.
- **BUDGET, TLC:** 4H+4F with TLC stacks loses 11% with drop-in saves on traceA and coder and gains 4% on traceB, and loses 2% to 4% with write-back with reuse.
  8H+4F with TLC stacks moves 1.6% or less.
> Superseded 12/12/2026: the E4D bullet below holds only for the two systems whose garbage collection drops valid blocks (`tables/t_rules_blocking.csv`).
> Where garbage collection copies them (the `-gccopy` systems), blocking writes make the slowest rule's mean latency 1.7 to 15 times the fastest's (1.005 to 1.83 times in E4).
> FIFO eviction, which leaves no valid blocks to copy, stays within 2% of its E4 latency, while ARC, LFU, LRU and S3-FIFO with every block admitted fall to 60% to 72% of requests within the SLO on traceA at 128 GiB.
> So the rule matters with blocking writes when garbage collection copies.

- **E4D:** with blocking writes the best eviction and admission rule changes in 6 of 8 settings, and the ten rules lie within 1.2% to 1.5% of each other's mean latency (0.1% to 0.8% in E4), so the choice of rule does not matter at these loads.
> Superseded 12/13/2026: in the E6Z bullet, linear placement reaches 1.668 at Zipf 1 (1.62 is its value at Zipf 1.2), and in the E6P bullet, prefetch off changes Qwen3-235B's mean time between tokens by up to 1.4% (4H+4F with half the experts in HBF at load 0.25), above the bullet's 1% or less, and EPLB's imbalance reaches 1.0013 where the bullet gives 1.001 (`tables/t_expert_skew.csv`, `results/summary.csv`).
> The reports state both maxima rounded up, as 1.5% and 1.002.

- **E6Z:** EPLB keeps the GPUs balanced up to Zipf 2 (imbalance 1.001).
  Linear placement reaches 1.62 and round robin 2.14, and mean time between tokens differs by 3% or less among the three.
  Experts in HBF on 4H+4F at load 0.5 raise mean time between tokens from 64 ms to 99 ms (half) and 141 ms (all) at Zipf 1, and from 51 ms to 58 ms and 104 ms at Zipf 2.
- **E6R:** 16, 32 or 64 EPLB copies leave the imbalance at 1.001 and lengthen mean time between tokens from 36 ms to 37, 39 and 43 ms at load 0.5.
- **E6P:** turning weight prefetch off changes dense SLO capacity by 0.0% to 2.0% and Qwen3-235B's mean time between tokens by 1% or less.
- **AGXW:** against drop-in saves, second-hit admission and write-back with reuse cut flash writes at 32 trees by 14% to 35%.
  Second-hit admission costs 0% to 6% of closed-loop capacity, and write-back with reuse 1% to 22% (22% on 4H+4F).

## What went wrong

- **The launcher's sync overwrote newer files.**
  At boot every instance copies all results already on S3, and every 2 minutes it syncs its whole results folder back.
  `aws s3 sync` uploads any file whose size differs, so the three instances that held the smoke run's 38-byte `status.json` of a killed cell kept replacing the 33-byte one the fourth wrote when it reran the cell.
  The rerun's `result.json` was new to the other instances and survived, which is why the 16 cells above are complete with stale metadata.
  Fix for the next launch: copy only `result.json` files down at boot, so an instance never holds another shard's unfinished cell.
- **AgentX cancellation at overload** stopped 2 AGX cells as it stopped AGXW's 5.
  The replay's 10-second cancellation limit is short for overloaded cells.

## Changes after results

- No simulator, matrix or analysis code changed after any result.
- The check scripts in `experiments/validation/final_runs_*.py` were corrected while reading their first output: they now key cells by the experiment each cell records (EXTRA's cells are E2's, E2B's, E1's and E1C's), compare numbers as numbers (an explicit override writes 100000.0 for 100000), include the model when pairing cells by name, and pair SCEN's base arms by name because they spell the preset's values out.
  None of these changes a control's bar.

## What it changes

- Every analytical cell now uses the measured all-reduce, so the report's statement that only the measured-kernel check does, and that the effect on capacity is untested, no longer holds.
- `numbers.tex` changed in 45 of its 72 macros, among them `\PAPERTRACEA` (1.16 to 1.22), `\HBFTWOLOSS` (8% to 3%), `\ASYNCPKGLOSS` (20% to 15%), `\ASYNCSSD` (7.91 s to 5.97 s), `\COMPAREFIXED` (1.13 to 1.18 times), `\AGXGAINASYNC` (1.08 to 1.11) and the split rows (`\SPLITFOURCAP` 0.92 to 0.97).
- The BUDGET result bears on the full-HBM headline: HBF's 13% gain with blocking writes comes from SSD write stalls, and a five-year write budget on the SSDs removes most of those stalls.
- The parameter-range figure can say that the five HBF parameter sets move SLO capacity by under 1%.

## What it cannot say

- These are simulations: no HBF part exists.
- The KV-cache studies use one node with tensor parallelism 8 and Qwen3-32B.
- The measured all-reduce comes from vLLM's custom kernel on a stock B200, and the halved-HBM package has never been measured.
- Differences smaller than the load grid resolves (P9's second part, P10) are reported as below the resolution, not as equal.

## Rerun the checks

```bash
PYTHONPATH=$PWD/examples/storage/hbf python experiments/validation/final_runs_checks.py
PYTHONPATH=$PWD/examples/storage/hbf python experiments/validation/final_runs_predictions.py
PYTHONPATH=$PWD/examples/storage/hbf python experiments/validation/final_runs_coverage.py
```
