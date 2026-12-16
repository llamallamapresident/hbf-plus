# Calibration against real vLLM servers on L40S GPUs

This folder checks hbf-plus's simulator against real vLLM 0.24.0 servers on rented NVIDIA L40S GPUs.
It uses the settings of the hbf-plus experiments wherever they apply.
It matches only the measured machine's physical facts: the key/value (KV) cache size the server reports, and the model's context limit.
No high-bandwidth flash (HBF) hardware exists, so this check covers the serving step and the scheduler that every hbf-plus result rests on.
It does not test any flash or SSD tier.

Status: 1gpu smoke and full runs done 12/12/2026, with the result in `results/2026-12-12-1gpu.md`, and 4gpu not run.
The registration below was written before any measured run, and version 2 after the 1gpu smoke and before its full run.

## Two measured runs

| Run | Instance | Model | Parallelism | What it tests |
| --- | --- | --- | --- | --- |
| 1gpu | g6e.xlarge, one L40S | Qwen3-14B, BF16 | none | The step model with no traffic between GPUs |
| 4gpu | g6e.12xlarge, four L40S over PCIe | Qwen3-32B, BF16 | tensor parallelism (TP) 4 | The whole model, including the all-reduce over PCIe |

Qwen3-32B in BF16 needs 65.5 GB and does not fit one L40S, so the one-GPU run uses Qwen3-14B, the same dense design and precision.
Both servers use the hbf-plus batching: at most 256 running requests, 8,192 batched tokens per step, 16-token blocks, chunked prefill and prefix caching.
Both use the model's configured context limit of 40,960 tokens and vLLM's default memory share of 0.92.
vLLM 0.24.0 is the version of the L40S vLLM operator tables in `data/operator_data/l40s/vllm/`.

## Workload

Both runs replay window 0 of the Bailian traceA trace, cut by `experiments/traces/prepare_windows.py`: 4,932 requests over 20 minutes.
A load is a multiplier on the window's arrival rate, as in `experiments/run.py`.
Each load replays the requests whose scaled arrival falls in the first 10 minutes (`loads.py`).
The measured replay and the simulator read the same subset file.
No request in window 0 exceeds 40,960 tokens.
The replay builds each prompt from the trace's 16-token hash ids, one block of token ids per id, so requests that share a prefix in the trace share it on the server and requests whose prefixes differ stay different.
Each block's tokens come from the SHA-256 digest of its id, and a test checks that ids 0 to 299,999 give 300,000 different blocks (the window's largest id is 298,295).
Every load starts with an empty prefix cache on both sides.
No chat template is applied, because the trace's hashes were taken after one, and each output has the trace's exact length (`ignore_eos`), so decode work matches.
`replay.py` counts TTFT from the scheduled arrival, as TokenSim counts it from `arrival_time`, and TBT as (last - first token time) / (tokens - 1), TokenSim's `decode_time_sum / (steps - 1)`, with 0 for one-token outputs as in `TokenSim/llm/request_time.py`.
On the server, vLLM's reset endpoint returns success without checking that the engine reset, so `on_instance.sh` checks the server log for vLLM's failed-reset warning after each reset and restarts the server when it appears.
`resets.txt` records what happened before each load, and the prefix-cache counters before and after each load go into `metrics_before_*.txt` and `metrics_after_*.txt`.

## Simulator arms

| Arm | Latency model | Notes |
| --- | --- | --- |
| formula | TokenSim's analytical model | The model every hbf-plus experiment cell uses |
| tables | vLLM's measured L40S operator tables | Elementwise operators fall back to formulas |
| link | The formula arm with the PCIe link set from the measured all-reduce | 4gpu only, declared before the run |

Both clusters use the `pcie_8x_gen4` topology.
The cluster file carries the KV capacity the server logged at startup (`kv_cache_capacity_tokens_per_dp_rank`).
On four GPUs without NVLink, vLLM 0.24.0 disables its custom all-reduce and uses NCCL.
`allreduce.py` measures that NCCL all-reduce on the instance, and the link arm feeds its largest-message bus bandwidth into `pcie4_x16` only.

## Registered rule

- A measured request counts only when it returned HTTP 200 with no error, produced its full output length and, where vLLM reported it, its exact prompt length.
- A load keeps up when every request counted and at least 95% of requests meet the hbf-plus SLO on the measured side, the sustained-load rule of `experiments/summarize.py` (`slo_ok`).
  `compare.py` also reports, for information, whether served requests per second reach 90% of the offered rate and whether the median TTFT is at most 2 s.
  The median alone would pass a load where 49 of 100 requests wait 30 s, and a test shows the 95% rule refuses it.
- At a load that keeps up, the median time per output token (TPOT) and the median time to first token (TTFT) each fall within 15% of measured.
- A load that does not keep up is saturated and gets no verdict.
  Gaps are still reported at every load.
- A load with a missing measured or simulated run, a request that did not count, or a simulated request that did not finish is invalid and gets no verdict.
- Every registered load gets a row, and when no load gets a verdict the outcome is inconclusive.
- Both sides use the nearest-rank percentiles of `experiments/summarize.py` on per-request lists.
- The hbf-plus service-level objective (SLO) share, TTFT at most 2 s and time between tokens at most 0.2 s per request, is reported for both sides.
- The lowest load runs twice, and the gap between the two runs is reported beside every gap.
  A verdict whose distance from the 15% bar is within that repeat gap is marked unresolved.
- The repeat gap and the bootstrap intervals of the medians describe spread only.
  The bootstrap treats requests as independent, which arrivals and prefix reuse are not, and one repeat does not establish the smallest gap the check can detect.

## Frozen load selection

The smoke run measures capacity on each box, and one rule, fixed before the smoke, turns it into the full run's loads (`register.py`).

1. Each probe load replays its first 3 minutes of arrivals, lowest load first.
   A probe is unusable when a request did not count or the 99th percentile of send lateness passed 50 ms, and the smoke then stops with a failure.
2. Capacity C is the largest probe load such that it and every lower probe load kept up under the registered rule.
3. The full run's loads are C times 0.25, 0.5, 0.75 and 1.0, rounded to four decimals.
   When even the lowest probe did not keep up, they are that load times the same factors.
4. `register.py write` records each box's capacity, logged KV size, loads and the SHA-256 of each request set in `registration.json`.
   The simulated medians at those loads (prediction version 2) are written below, and both are committed before the full run.
5. `launch.sh full` refuses to start unless the request sets on disk match the manifest and `registration.json`, and `compare.py --registration` judges exactly the registered loads.

The 3-minute probes see the start of the window, where arrivals are sparser (154 requests in its first minute against 322 in its last), so the full run at C can fall short of keeping up.
The lower three loads bracket that.

## Registered prediction

On the 1gpu run, the formula arm's median TPOT falls within 30% of measured at the lowest load.
The simulated medians for every load are listed below before any measured run.

Version 1 uses an estimated KV size of 68,000 tokens on one GPU and 365,000 per rank on four.
Version 2 uses the size each server logs during the smoke run and the loads chosen by the frozen selection above, and is committed before the full runs.

| Run | Load | Requests | Formula TTFT p50 (s) | Formula TPOT p50 (ms) | Tables TTFT p50 (s) | Tables TPOT p50 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 1gpu | 0.1 | 154 | 0.087 | 46.6 | 0.096 | 47.9 |
| 1gpu | 0.2 | 327 | 0.104 | 54.0 | 0.118 | 57.5 |
| 1gpu | 0.3 | 541 | 0.139 | 65.1 | 0.228 | 72.8 |
| 1gpu | 0.4 | 760 | 31.639 | 73.7 | 45.274 | 79.0 |
| 4gpu | 0.05 | 84 | 0.101 | 49.3 | 0.798 | 36.8 |
| 4gpu | 0.1 | 154 | 0.138 | 51.8 | 1.594 | 53.3 |
| 4gpu | 0.25 | 437 | 0.182 | 69.8 | 33.675 | 999.0 |
| 4gpu | 0.5 | 964 | 1.035 | 163.0 | 524.462 | 966.6 |

On four GPUs the two arms saturate about 4.5 times apart, so the version 1 loads cover both.
The smoke run probes these loads with 3-minute windows, and the full-run loads follow the measured capacity.

### Version 2, 1gpu (12/12/2026 21:41 EST, after the smoke, before the full run)

The 1gpu smoke ran on a g6e.xlarge spot instance (i-0d5b93ce5498bb298) from commit d1cf2a5, with vLLM 0.24.0, torch 2.11.0 and CUDA 13.0.
The server logged a KV cache of 76,384 tokens, against version 1's estimate of 68,000.
The lowest probe, load 0.1, did not keep up: 45 of its 48 requests met the SLO (93.8%), below the 95% rule.
Two of the three misses were the probe's longest prompts (16,744 and 14,023 tokens), whose first tokens took 2.90 and 2.51 s.
The third (746 tokens) took 2.05 s.
Median time between tokens was 47.5 ms, against version 1's formula prediction of 46.6 ms at that load.
The frozen selection therefore sets the full loads to 0.1 times 0.25, 0.5, 0.75 and 1.0 (`registration.json`), and nothing in the rule changed.
The request sets for loads already in version 1 regenerated with the same SHA-256 digests.

| Run | Load | Requests | Formula TTFT p50 (s) | Formula TPOT p50 (ms) | Formula SLO share | Tables TTFT p50 (s) | Tables TPOT p50 (ms) | Tables SLO share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1gpu | 0.025 | 43 | 0.081 | 43.7 | 95.3% | 0.089 | 45.1 | 95.3% |
| 1gpu | 0.05 | 84 | 0.080 | 43.6 | 97.6% | 0.093 | 45.7 | 97.6% |
| 1gpu | 0.075 | 124 | 0.079 | 44.1 | 98.4% | 0.094 | 46.5 | 98.4% |
| 1gpu | 0.1 | 154 | 0.086 | 46.6 | 98.1% | 0.096 | 47.9 | 97.4% |

Both arms use the logged 76,384 tokens.
The formula arm predicts that every full load keeps up, the lowest by a margin of one request.
Two or three of each set's requests have prompts over 11,600 tokens, which a single L40S prefilled in over 2 s during the smoke.
A load whose measured share falls below 95% for that reason is still saturated under the registered rule and gets no verdict.
The registered prediction above still applies at load 0.025.

## Files

| File | Role |
| --- | --- |
| `loads.py` | Writes one subset file per load and a manifest |
| `replay.py` | Replays a subset against vLLM and times each request (standard library only) |
| `allreduce.py` | Measures the NCCL all-reduce between the instance's GPUs |
| `on_instance.sh` | Runs on the instance: installs vLLM, measures, replays each load, uploads, powers off |
| `launch.sh` | Preflight, launch and collection from a workstation with AWS credentials |
| `engines.env` | The vLLM version and the two models |
| `register.py` | Judges each smoke probe, chooses the full loads and checks the request sets against `registration.json` |
| `simulate.py` | Runs the simulator arms on the same subsets |
| `compare.py` | Applies the registered rule and writes the comparison tables |
| `results/` | Results notes and comparison tables of finished runs |

## Budget and stops

The user data schedules each instance's power-off before it downloads anything: 60 minutes from boot for a smoke, 160 for the full 4gpu run and 140 for the full 1gpu run.
At on-demand prices that bounds compute at 12.35 dollars for a smoke and 32.32 for a full run, 44.68 in all, which leaves about 5 dollars of the 50-dollar budget for storage, transfer and the minutes a power-off takes.
`launch.sh` records every launch in `dataset/windows/calibration/launches.tsv`.
`launch.sh status` prints the most each recorded instance can have cost, its minutes since launch capped at its stop times its hourly price.
A launch is refused when every recorded launch at its full stop time, plus the new boxes' bound, would pass the budget, so a launch still running counts at its whole bound.
A lock folder beside the ledger keeps two shells from checking and launching at once.
`AWS_PROFILE` must be set, so the launcher never falls back to default credentials.

## Commands

Prepare the traces (`experiments/README.md` has the download) and the probe request sets:

```bash
python experiments/traces/prepare_windows.py
python experiments/calibration/loads.py \
  --window dataset/windows/traceA_w0.jsonl \
  --loads 0.05 0.1 0.2 0.25 0.3 0.4 0.5 0.6 0.8 \
  --out dataset/windows/calibration
```

Smoke, then freeze the full run:

```bash
AWS_PROFILE=<profile> bash experiments/calibration/launch.sh check
AWS_PROFILE=<profile> bash experiments/calibration/launch.sh smoke
AWS_PROFILE=<profile> bash experiments/calibration/launch.sh collect smoke
python experiments/calibration/register.py choose \
  --smoke experiments/calibration/measured/<date>-smoke/4gpu
python experiments/calibration/loads.py \
  --window dataset/windows/traceA_w0.jsonl \
  --loads <both boxes' chosen loads> \
  --out dataset/windows/calibration
python experiments/calibration/register.py write \
  --manifest dataset/windows/calibration/traceA_w0_manifest.json \
  --box 1gpu --capacity <C> --kv-tokens <N> --loads <loads> \
  --box 4gpu --capacity <C> --kv-tokens <N> --loads <loads>
python experiments/calibration/simulate.py \
  --box 4gpu \
  --arm formula \
  --manifest dataset/windows/calibration/traceA_w0_manifest.json \
  --kv-tokens <N> \
  --loads <loads> \
  --out experiments/results/calibration/sim
```

Commit `registration.json` and the version 2 predictions, then run and compare:

```bash
AWS_PROFILE=<profile> bash experiments/calibration/launch.sh full
AWS_PROFILE=<profile> bash experiments/calibration/launch.sh collect full
python experiments/calibration/compare.py \
  --manifest dataset/windows/calibration/traceA_w0_manifest.json \
  --measured experiments/calibration/measured/<date>-full/4gpu \
  --simulated experiments/results/calibration/sim \
  --box 4gpu \
  --arm formula \
  --registration experiments/calibration/registration.json
```

## What this check does not cover

- HBF, SSD and the KV offload path.
- B200 GPUs and NVLink, which the hbf-plus experiments model, and tensor parallelism over eight GPUs.
  This check runs on L40S GPUs because of budget and quota.
  An 8 × B200 instance (p6-b200.48xlarge) costs about 82 dollars an hour as an AWS Capacity Block and about 114 on demand, so a run of this length (about 4 hours) would cost about 330 to 460 dollars against this run's 50.
  It also needs 192 vCPUs of P-instance quota, which the account used here has not requested.
  The L40S runs test the simulator code the B200 cells share (the scheduler, batching, prefix caching and the step formula), not the B200's own rates or its NVLink all-reduce.
  A B200 run can follow once the team clears the cost and the quota.
- Caching of generated tokens.
  The traces carry no hashes for outputs, so TokenSim never registers output blocks for reuse, while vLLM caches them.
  How much this moves the comparison is not measured.
- A guaranteed empty cache.
  The failed-reset check and the prefix-cache counters are evidence that each load started empty, not proof.

The Bailian traces are from alibaba-edu/qwen-bailian-usagetraces-anon (Apache-2.0), described in the KVCache paper (USENIX ATC 2025).
