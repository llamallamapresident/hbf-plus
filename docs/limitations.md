# Limitations: weights read from HBF and the reported metrics

This page answers two questions about the study.
How does the simulator time weights read from High-Bandwidth Flash (HBF), and what can each reported metric show?
Each statement cites the code that settles it, and the page says so where the code does not settle a question.
[docs/hbf-plus.md](hbf-plus.md#weights-in-hbf) lists the `hbf_weights` options and how the weights share the key/value (KV) tier's stacks, and this page does not repeat it.

## Expert and FFN weights read from HBF

### What a decode step waits for

`hbf_weights` moves the feed-forward network (FFN) weights of a dense model, or a rank's routed experts of a mixture-of-experts (MoE) model, from High Bandwidth Memory (HBM) to HBF (`offloaded_weights` in `TokenSim/hbfplus/weights.py`).
The GPU then reads those weights in place at HBF's rate.
The model has no step that copies weights from HBF into HBM before they are used.

For each layer that holds HBF-resident weights, `step_cost` of `HBFWeightStreamingBackend` takes `b`, the HBF-resident bytes the step touches, and `c`, their floating-point operations divided by the GPU's peak rate.
It adds `max(b / BW_hbf, c) - max(b / BW_hbm, c)` per layer, clipped at zero.
`BW_hbm` is the device's HBM bandwidth times its `memory_efficiency` (`HBFWeightStreamingBackend`'s `__init__`).
The step takes the base latency backend's estimate plus this sum (`estimate_step_latency`).

- `fraction` is the share of the FFN weights, or of the rank's routed experts, held in HBF.
  Experts move coldest first under the routing distribution (`_routed_expert_weights`).
- `read_bandwidth_bytes_per_s` is `BW_hbf` per GPU.
  The experiments set it to the stacks per GPU times the per-stack bound (`hbf_read_bandwidth_per_gpu` in `experiments/systems.py`).
- `read_latency_us` (default 4.0) is added once per HBF-resident layer when `prefetch` is off (`step_cost`), and it is the first-byte latency of the lane booking under `share_stacks` (`estimate_step_latency`).
- `prefetch` (default `true`) is described in the next section.
- `derate` (default `false`) multiplies `BW_hbf` by `memory_efficiency` (`HBFWeightStreamingBackend`'s `__init__`).
- `share_stacks` (default `false`) reserves the weight bytes on the KV tier and books each step's weight reads in the tier's read lane (`TokenSim/hbfplus/shared_stacks.py`).
  A wait for the lane adds to the step (`estimate_step_latency`).

The MoE weight arms set `fraction` and `read_bandwidth_bytes_per_s` (`weights_in_hbf` in `experiments/matrix_moe.py`).
`cluster_config` adds `derate: true`, and `share_stacks: true` on HBF systems (`cluster_config` in `experiments/systems.py`).
`read_latency_us` and `prefetch` keep their defaults.

### Prefetch on and off

- With `prefetch: true`, a layer's weight read runs under that layer's compute, and the layer takes the longer of the two (`step_cost`).
  The read's fixed latency is hidden, as if the read were issued before the layer starts.
- With `prefetch: false`, the same overlap holds, and each HBF-resident layer adds one `read_latency_us`, as if the read were issued when the layer starts (`step_cost`).
- Neither setting places the whole read before compute, which would cost read time plus compute time.
- Neither setting moves a layer's reads under the previous layer's attention or other operators, because the overlay compares rooflines of the HBF-resident share alone, layer by layer.
- The fixed latency is `read_latency_us` alone, without the preset's 0.25 µs error-correcting code (ECC) decode.

On 94 layers, turning `prefetch` off adds 94 × 4 µs = 0.376 ms per step, against 2.82 to 45.1 ms of HBF reads per step in the worked example below.
At 1 token it raises the added time from 0.60 to 0.98 ms, and at 256 tokens from 9.66 to 10.04 ms.

### KV loads and weight reads in the same stacks

A step waits for its KV loads before it computes (the `start_load_kv` call in `TokenSim/llm/engine/worker.py`), and its weight reads enter the tier's read lane when the compute starts.
[docs/hbf-plus.md](hbf-plus.md#weights-in-hbf) describes the lane, and two details of the code add to that description.

- The lane books one read for the whole step, the HBF read time summed over all layers (`KVTierReadLane.charge` in `shared_stacks.py`).
- On a tier that books programs per plane, that read waits until every plane is free of programs and erases (`_on_planes` in `TokenSim/mooncake/media_lanes.py`), so an asynchronous KV write on any plane delays it.

In the committed E6 cells with HBFSim stacks, the lane waits total at most 0.015 s per run, against 737 to 16,203 s added by the slower reads (`hbf_weight_lane_wait_s` and `hbf_weight_added_s` in `experiments/results/summary.csv`).

### Which experts a step reads

Three pieces of code decide the bytes of an MoE layer.

- Routing gives each expert a share of the routed tokens (`routing_weights` in `TokenSim/hbfplus/moe.py`).
  `uniform` gives equal shares, `zipf` gives `1 / rank^s`, and `empirical` gives the measured profile's shares, both assigned to experts in a seeded order.
  Shares are capped at `1 / k` for top-`k` routing (`feasible_shares`).
- Placement assigns experts to expert-parallel (EP) ranks (`_assign_experts` in `TokenSim/moe/placement.py`).
  `linear` takes contiguous blocks, `round_robin` deals expert `e` to rank `e mod EP`, and `eplb` runs DeepSeek's Expert Parallelism Load Balancer (EPLB) once on the routing shares with `--eplb_redundant_experts` replicas.
  A replicated expert's probability is split over its copies (`_routed_expert_weights` in `weights.py`, with `replica_counts`).
- The overlay counts the expected distinct experts the step touches on the simulated rank, `sum(1 - (1 - p_e)^T)` over its HBF-resident experts (`_touched_per_layer` in `weights.py`).
  `p_e` is `k` times the expert's share over its copies, and `T` is the step's tokens times the data-parallel replicas in the EP group, 1 in the experiments.

`--moe_expert_count` sets the count of the base operator only, which prices every expert it counts at the HBM rate (`moe_work` in `TokenSim/operator_data/workload.py`).
The overlay ignores the option and always uses its expected count.
With `pairs`, the default, the base charges `min(E_local, pairs)` experts while the overlay subtracts the HBM time of the expected count, so the step keeps HBM time for experts the overlay does not read.
At 16 tokens the base charges all 16 local experts and the overlay subtracts 10.3 (worked example below).
The experiments use `expected` (`EXPECTED` in `experiments/matrix_moe.py`), which matches the two counts under uniform routing.
Under skewed routing, the base counts the mean rank and the busiest rank (`_routed_active_experts` in `TokenSim/latency/operator_table/queries.py`), while the overlay counts the simulated rank's own experts.

The simulated rank is tensor-parallel (TP) rank 0 (`LLMEngine._is_schedulable_worker` in `TokenSim/llm/engine/core.py`), which is EP rank 0 in the experiments.
Whether it is the busiest rank depends on placement.
Under the measured profile with seed 308, `linear` gives rank 0 the busiest set, 1.34 expected expert picks per token against a mean of 1.0.
`round_robin` gives rank 0 1.05 picks while rank 1 takes 1.45 (our calculation with `routing_weights` and `_assign_experts`).
The experiments' weight arms use EPLB, which needs PyTorch (the `eplb` extra), so this page leaves open whether rank 0 is their busiest rank.

### Worked example: one decode step of Qwen3-235B-A22B on 2H+6F

The setting uses the code's defaults and the experiments' options.

- Qwen3-235B-A22B has 94 MoE layers of 128 experts with top-8 routing, hidden size 4,096 and expert width 1,536 in bfloat16 (`data/models/qwen3-235b-a22b.yaml`).
  One expert holds 3 × 4,096 × 1,536 parameters, 37.7 MB.
- TP8 with EP8 on one node gives each GPU 16 experts per layer, 56.8 GB in HBF, which `share_stacks` reserves on its KV tier.
- 2H+6F has 2 HBM stacks of 1.0 TB/s, so `BW_hbm` is 2.0 TB/s × 0.8 = 1.6 TB/s.
  Its 6 HBFSim stacks give `read_bandwidth_bytes_per_s` = 6 × 262 GB/s = 1.572 TB/s, derated to 1.258 TB/s.
- Routing is uniform with linear placement, the lane is idle and `read_latency_us` is 4.

| Tokens in the step | Experts read per layer | Bytes read per step per GPU | HBF read time | Same bytes from HBM | Added, prefetch on | Added, prefetch off |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.00 | 3.55 GB | 2.82 ms | 2.22 ms | 0.60 ms | 0.98 ms |
| 16 | 10.30 | 36.6 GB | 29.1 ms | 22.8 ms | 6.22 ms | 6.60 ms |
| 64 | 15.74 | 55.9 GB | 44.4 ms | 34.9 ms | 9.51 ms | 9.88 ms |
| 256 | 16.00 | 56.8 GB | 45.1 ms | 35.5 ms | 9.66 ms | 10.04 ms |

Compute on the experts takes at most 4.3 µs per layer at 256 tokens, so every row is bound by the read.
The added time compares HBF with this package's 2 HBM stacks, whose 1.6 TB/s is a quarter of an 8-stack B200's 6.4 TB/s.
Under the measured profile with linear placement, rank 0 reads 1.34 experts per layer at 1 token, 4.75 GB per step, and the step gains 0.81 ms.
The following command prints the table's bytes, read times and added times from the repository root.
The HBM column is the bytes over 1.6 TB/s, and the experts per layer are the bytes over 94 layers of 37.7 MB experts.

```bash
PYTHONPATH=$PWD:$PWD/examples/storage/hbf:$PWD/experiments python - <<'EOF'
from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.hardware import HardwareContext
from TokenSim.hbfplus.weights import HBFWeightPlacement, HBFWeightStreamingBackend
from TokenSim.moe.placement import build_expert_placement
from systems import DEFAULT, hbf_read_bandwidth_per_gpu

hw = HardwareContext.load("data")
device = hw.device("b200_sxm_2hbm")
model = hw.models.resolve("data/models/qwen3-235b-a22b.yaml")
parallel = ParallelConfig(
    tensor_parallel_size=8, enable_expert_parallel=True, expert_parallel_size=8
)
experts = build_expert_placement(model.moe, parallel, model.num_layers)
bandwidth = hbf_read_bandwidth_per_gpu(DEFAULT["2H+6F"])
for prefetch in (True, False):
    placement = HBFWeightPlacement(
        fraction=1.0,
        read_bandwidth_bytes_per_s=bandwidth,
        prefetch=prefetch,
        derate=True,
    )
    cache = CacheConfig(
        16, device, model, parallel_config=parallel,
        expert_placement=experts, hbf_weights=placement,
    )
    backend = HBFWeightStreamingBackend(
        None, device=device, model=model, placement=placement,
        offloaded=cache.hbf_offloaded_weights,
    )
    for tokens in (1, 16, 64, 256):
        before = backend.read_bytes
        added, read = backend.step_cost(tokens)
        gb = (backend.read_bytes - before) / 1e9
        print(f"prefetch={prefetch} tokens={tokens} {gb:.2f} GB "
              f"read {read * 1e3:.2f} ms added {added * 1e3:.2f} ms")
EOF
```

### What the model does not capture

- The overlay adds a roofline difference per layer and schedules no kernel, so it cannot show reads overlapping attention, the all-to-all dispatch or other layers.
- Its compute term uses the GPU's peak rate (`step_cost`), while the base MoE roofline uses `moe_mfu`, 0.5 by default (`TokenSim/operator_data/analytical/gpu.py`).
  The overlay therefore hides less read time behind compute than the base would in a compute-bound prefill.
- The added time is clipped at zero (`step_cost`), so HBF stacks faster than the package's HBM never shorten a step.
  With the 1 TB/s consensus stacks of E6B, the overlay adds only lane waits.
- Reads are priced per whole expert at a flat bandwidth, as an expected count that is the same for every step of the same size.
  The model has no layout of an expert over pages, planes or channels, no partial reads, and no step-to-step variation in which experts are picked.
- An expert read in one step is not kept in HBM, since `step_cost` holds no state across steps, and the next step reads every touched expert from HBF again.
  The only HBM residency is static: with `fraction` below 1, the rank's hottest experts stay in HBM.
- Routing and placement stay fixed for the run, and EPLB runs once on the expected shares without rebalancing.
- Weight reads count toward read disturb (`read_bytes`, counted in `step_cost`) but enter neither the KV tier's reclaim writes nor `life_years`.
  `weights_reclaim_life` in `experiments/analysis/moe.py` reports that wear separately.
- Weight reads carry no energy in the reported HBF power (see [HBF power](#hbf-power)).

## What each metric can and cannot show

`experiments/summarize.py` turns each cell's `result.json` into one row of `experiments/results/summary.csv`, and `experiments/analysis/` turns the rows into figures and tables.
Each cell is one deterministic run of one trace at one load.
The open-loop cells exclude no warm-up period: the GPU and flash caches start empty, and every request counts.
TokenSim's analytical latency model times every cell except the measured arms of MEAS and MEASA ([experiments/README.md](../experiments/README.md#robustness-experiments)).

### SLO capacity

A request meets the service-level objective (SLO) when its time to first token (TTFT) is at most 2 s and its mean time between tokens (TBT) is at most 0.2 s (the limits `SLO_TTFT_S` and `SLO_TBT_S` in `experiments/summarize.py`, the per-request test in `latency_fields` and the attained share it reports).
`slo_capacity` in `experiments/analysis/common.py` returns the largest load with at least 95% of requests in the SLO, interpolated linearly between the two grid loads around the 95% crossing.
`capacity_table` converts the load to requests per second with each trace's native rate.
`capacity_ratios` and `geometric_mean` in `experiments/analysis/common.py` divide by 8H+SSD4 per trace and average the ratios geometrically.

- The load grid sets the resolution (`LOADS` in `experiments/matrix.py`).
  Its steps are 0.25x above 1.0x on traceA and traceB, 0.05x to 0.15x on coder and 0.1x to 0.25x on thinking, and `EXTRA` adds coder at 0.9x, 1.0x and 1.2x for the full-HBM systems (`EXTRA` in `experiments/matrix.py`).
- In the committed E2 and E2B cells, each capacity lies in a grid step 12% to 40% as wide as the load at its middle.
  Attainment falls steeply across that step, for example from 98.6% at 1.5x to 69.1% at 1.75x for 8H+SSD4 on traceA, and the interpolation assumes a straight line across the drop.
- Systems in the same grid step differ only through the interpolation.
  On thinking, 4H+4F, 4H+SSD4 and 4H+SSD16 all lie between 0.3x and 0.4x, at 0.353x to 0.355x.
- A censored estimate, where every load passes or the lowest load fails, is left out of the ratios, so a geometric mean can rest on fewer than four traces.
- A load divides the trace's timestamps by a constant (`--trace_timestamp_scale` in `prepare`, `experiments/run.py`), which compresses bursts along with the mean rate.
- Only WINDOWS gives an interval, from five 20-minute windows of traceA.

### TTFT and TBT percentiles

TTFT runs from a request's arrival to its first token, and TBT is the request's mean gap between output tokens (`Request.step` in `TokenSim/llm/llm_request.py` and `RequestTime.decode_time` in `TokenSim/llm/request_time.py`).
`pct` in `experiments/summarize.py` takes the nearest-rank percentile over the finished requests, without interpolation.
Every committed cell finished all of its requests (`unfinished` is 0 in `summary.csv`).

- `tbt_p99_s` is the 99th percentile of per-request means, so it cannot show a stall inside one answer.
  A 4 s stall in a 1,000-token answer raises that answer's mean by 4 ms.
- A request with one output token has a TBT of 0 and always passes the TBT limit.
- TTFT includes queueing, so above capacity it grows with the length of the run and describes the trace's length more than a steady state.
- A full traceA replay has 43,058 requests, so its 99th percentile is the 431st slowest request, and the 20-minute windows hold 4,932 to 9,011 requests.
  One run gives no interval.
- On the first 30 minutes of traceA at 1.0x, measured kernel tables give a mean TBT 3.4 times the analytical model's ([experiments/README.md](../experiments/README.md#robustness-experiments)), so absolute latencies depend on the latency model.

### Flash endurance

`flash_fields` (`experiments/summarize.py`) scales the simulated rank's flash writes to the node's 8 GPUs and adds the preset's write amplification, the erase-unit copies and the read-reclaim rewrites.
It divides these physical bytes by the simulated duration and multiplies by 86,400 s to get bytes written per day.
Drive writes per day (DWPD) divides that by the tier's capacity, and `life_years` is program/erase (P/E) cycles times capacity over one year of writes.
The endurance tables use each trace's MID load (`table_endurance` in `experiments/analysis/writes.py` and `MID` in `experiments/matrix.py`).

- The duration runs until the last request finishes (`duration = env.now` in `TokenSim/cli/run.py`).
  At MID, arrivals span 1.33 h on traceA and traceB at 1.5x, 4 h on coder at 0.5x and 2 h on thinking at 1.0x, and the E2 runs last 1.34 to 4.88 h with their drain.
- Scaling that window to 24 hours a day, every day, assumes the node replays the same window back to back, with no daily trough and with the fill from empty counted as steady state.
- In 12 of the 20 E2 cells at MID, fewer than 95% of requests meet the SLO, so most of these write rates belong to an overloaded node (`matrix.py` says so beside `MID`).
  The thinking trace at 1.0x is far above its SLO capacity of 0.21x to 0.45x in E2, so only 5% to 18% of its requests meet the SLO and its runs drain for up to 2.9 h after the last arrival.
  2H+6F on coder at 0.5x is above its capacity of 0.41x.
  At 1.5x, traceA is above the capacity of 2H+6F, 4H+4F and 4H+SSD4, and traceB is above that of 2H+6F, 4H+SSD4 and 8H+SSD4, with 54% to 93% of requests in the SLO.
- The P/E rating is an assumption.
  HBFSim fixes none, and the preset uses 100,000, the single-level cell (SLC) value (the HBFSim preset in `examples/storage/hbf/tokensim_hbf/presets.py`).
  SSDs turn their DWPD rating over 5 years, stated on the drive's rated capacity, into P/E cycles of the modeled capacity (`dwpd_pe_cycles` in `summarize.py`, used by `pe_rating`).
- `life_years` assumes writes spread evenly over the KV tier's capacity, which excludes the bytes reserved for weights.
- Under `gc_mode: drop`, the default systems' setting, reclaim drops live blocks without copying them, so those blocks add no write amplification.
- Read disturb from weight reads stays outside `life_years`.
- The cost model amortizes flash over the median `life_years` of the E2 and E2B cells at every grid load (`median_life` in `experiments/analysis/cost.py`), whose runs last 1.0 to 20 h.

### Cost per token

`node_usd_per_hour` in `experiments/analysis/prices.py` prices one 8-GPU node per hour.
It starts from the GPU-hour, credits the HBM stacks a package gives up over 5 years, and adds flash at its purchase price over the shorter of 5 years and its wear-out life.
`table_cost` in `experiments/analysis/cost.py` divides each node's cost by its capacity ratio over 8H+SSD4 and reports the result relative to 8H+SSD4.
`break_even_hbf_price` (`prices.py`) solves for the HBF price per GB that gives the same cost per token as 8H+SSD4.

The prices carry their sources and dates in the constants at the top of `prices.py`.

- GPU time costs $1.73 per GPU-hour to own a B200 with its 8 HBM3e stacks (SemiAnalysis), and `t_cost` also gives the break-even price at AWS's $14.24 on-demand rate.
- HBM3e costs $12.40 per GB, and an enterprise triple-level cell (TLC) SSD costs $0.753 per GB.
- No HBF part is on sale and no HBF price is published.
  The central price, $1.55 per GB, is this project's estimate: the HBM3e price divided by 8, after the one-eighth cost ratio in Sandisk's HBF announcement.
  A sweep runs from $0.25 to $5.00 per GB.
- Device sizes are fixed at 24 GiB per HBM3e stack, 512 GiB per HBF stack and 3.2 TB per SSD.

What the number cannot show:

- The cost is per request served at SLO capacity, which equals cost per token only as a ratio between systems on the same traces.
- It inherits the grid, the interpolation and the censoring of SLO capacity.
- The HBF price is an assumption, so the break-even price is the result to read.
- 8H+4F needs 12 memory sites, a package larger than the B200's 8 (the module docstring of `experiments/systems.py`), and the model prices only the flash bits, with no package, power or cooling cost.
- Flash and SSD power are not priced, while the GPU-hour includes the GPU's power.
- Flash life enters through a median over all grid loads, including loads above capacity.

### HBF power

`power_per_device` (`experiments/summarize.py`) multiplies the tier's read bytes and physical write bytes by the preset's energy per bit, averages over the simulated duration and the node's devices, and adds the preset's idle power.
The HBFSim preset uses 8 pJ/bit for reads, 150 pJ/bit for programs and 2 W of idle power per stack (the HBFSim preset in `presets.py`).

- The column is one average per run, with no peaks or time series.
  The power budget separately bounds each direction's bandwidth ([docs/hbf-plus.md](hbf-plus.md#devices-and-units)).
- The read bytes are the store's KV reads only.
  The E6 and E6B cells with weights in HBF report about 2.0 W per stack, while their weight reads alone average 3.0 to 8.7 W per stack on HBFSim stacks and 4.1 to 17.1 W on consensus stacks.
  These figures are our arithmetic from `hbf_weight_read_bytes_per_gpu` and `duration_s` in `summary.csv` at 8 pJ/bit.
- Reads for erase-unit copies, block erases and ECC decode carry no energy.
- Idle power dominates the KV-only figure: the E2 cells average 2.005 to 2.18 W per stack, of which 2 W is idle.
- The energies per bit come from the HBFSim preset, and no measured part backs them.

## Flash device model

### An erase can start before a batched write reaches the device

`_on_planes` in `TokenSim/mooncake/media_lanes.py` books a write's programs on its planes with `FlashPlanes.program`, passing `min(done - full - transfer, earliest)` as the time the write reached the device, where `full` is the direction's whole fixed latency and `earliest` the time its batch reached the device.
A write inside a batch pays no fixed latency of its own (`_service` gives it `fixed = 0` after the batch's first I/O), so `done - full - transfer` can fall before `earliest`.
`FlashPlanes.program` then lets the erase of a block the write opens start before the write's data arrived, which its docstring says it should not.
Only `media_rw: plane` runs book planes, which the experiments use on HBF systems (`experiments/systems.py`).
Correcting this changes the model's timing, so it is reported here and not fixed; how much it moves any committed row is not measured.
