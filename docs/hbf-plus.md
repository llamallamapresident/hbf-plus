# hbf-plus: swappable KV and expert policies for HBF studies

hbf-plus extends TokenSim's `hbf` branch with the mechanisms that studies of High-Bandwidth Flash (HBF) as a key/value (KV) cache and weight tier need, and makes each one a configuration option.
With every option at its default, the simulator reproduces upstream TokenSim exactly for dense models (see [Validation](#validation)).
Mixture-of-experts (MoE) models differ by the expert-count fix in `TokenSim/operator_data/workload.py`, which has no option (see [Fixes to upstream behavior](#fixes-to-upstream-behavior)).
The experiments ([experiments/README.md](../experiments/README.md)) compare GPU packages that hold High Bandwidth Memory (HBM) and HBF stacks against node pools of solid-state drives (SSDs).

## Where the code lives

| Path | Contents |
| --- | --- |
| `TokenSim/hbfplus/` | New modules: eviction orders, admission rules and the write budget, expert placement with DeepSeek's Expert Parallelism Load Balancer (EPLB, vendored verbatim), and weights held in HBF |
| `TokenSim/mooncake/ssd.py` | The offload tier's device model: media queues, queue depth, reads behind programs, batched I/O, erase-unit reclaim and read reclaim |
| `TokenSim/mooncake/config.py`, `TokenSim/mooncake/store.py` | Store options and their validation, the host-memory tier's eviction order and refused writes |
| `TokenSim/kv_transfer/connectors/block_store/core.py`, `plans.py` | Write-back, asynchronous saves, the access path and overlapped loads |
| `examples/storage/hbf/tokensim_hbf/` | Device presets, `stacks` and the bandwidth bound in the HBF storage plugin |
| `TokenSim/cli/arguments.py`, `configuration.py`, `run.py` | Command-line options for EPLB placement and Zipf routing |
| `data/devices/hbfplus/`, `data/models/qwen3-32b.yaml` | B200 packages with 8, 4 or 2 HBM3e stacks, and the dense model of the experiments |
| `tests/test_hbfplus.py`, `tests/test_hbfplus_device.py` | Known-answer tests |

Every other change to an existing TokenSim file carries an `hbf-plus` comment.
`git grep -n hbf-plus` lists them, and the docstring of `TokenSim/hbfplus/__init__.py` groups them by mechanism.

## What can be swapped

Options belong to the Mooncake store JSON (`kv_connector_extra_config`) unless the table says otherwise.
The eviction orders are least recently used (`lru`), first in first out (`fifo`), least frequently used (`lfu`), most recently used (`mru`), first in last out (`filo`), Adaptive Replacement Cache (`arc`) and S3-FIFO (`s3fifo`).

| Mechanism | Option | Values | Default (TokenSim) | Source |
|---|---|---|---|---|
| Flash-tier eviction | `offload_eviction_policy` | `lru`, `fifo`, `lfu`, `mru`, `filo`, `arc`, `s3fifo` | `lru` | SGLang `evict_policy.py`; ARC with the paper's ghost-hit rule and vLLM `kv_offload/.../arc.py`'s replacement test; S3-FIFO from `S3FIFO.c` in the sosp23-s3fifo snapshot of libCacheSim |
| Host-memory tier eviction | `eviction_policy` | the same, or `none` | `lru` | same |
| Flash-tier admission | `offload_admission_policy` | `always`, `second_hit` | `always` | SGLang HiCache `write_through_selective` |
| Offers before a write | `offload_admission_threshold` | offers of a block before `second_hit` writes it | 2 | SGLang HiCache `write_through_threshold` |
| Offer history | `offload_admission_history_factor` | offers remembered, as a multiple of the tier's capacity in blocks | 4.0 | a bounded ghost list |
| Write budget | `write_budget_dwpd`, `write_budget_burst_s` | drive writes per day (DWPD), seconds of burst | off, 60 | token bucket held to a DWPD rating |
| When KV is written | `write_policy` | `write_through` (at prefill), `write_back` (on GPU eviction) | `write_through` | SGLang HiCache `write_back`; demotion rule of arXiv 2609.39131 |
| Reuse gate for write-back | `write_back_min_hits` | GPU cache hits a block needs before it is written | 0 | this fork's gate, HiCache's selective threshold applied at eviction (char-HBF demotes without a gate) |
| Writes off the critical path | `save_async` | `true`, `false` | `false` | Mooncake's asynchronous SSD offload |
| Batched flash I/O | `batch_io` | `true`, `false` | `false` | a store call's blocks form one I/O, as deep NVMe queues and HBF's outstanding page commands allow |
| Device model | `offload_path`, `package_link_latency_us`, `overlap_loads`, `media_queue`, `media_channels`, `media_queue_depth`, `media_rw`, `gc_mode`, `gc_reserve`, `read_reclaim_threshold` | see [Device model](#device-model) | TokenSim's timing | HBFSim (MBZUAI and UCSC), Open Compute Project (OCP) HBF specification, IEEE Computer Architecture Letters (CAL) |
| Flash device | `offload.config.preset`, `stacks` | `hbfsim_mbzuai`, `consensus_1tbps`, `char_hbf`, `hbf_sucks`, `hbfsim_ecnu`, `sandisk_1p6`, `kioxia_cm7v`, `micron_9550`, `cxl_dram` | none | `examples/storage/hbf/tokensim_hbf/presets.py` |
| Bandwidth bound | `link_bandwidth_bytes_per_s`, `power_budget_w`, `thermal_cap` | per device | array rate only | min(array, link, power), HBF Sucks? Eq. 2 |
| Weights in HBF | cluster worker group `hbf_weights` | `fraction`, `read_bandwidth_bytes_per_s`, `read_latency_us`, `prefetch` | off | H3, FLINT, arXiv 2611.11036 |
| Expert placement | `--expert_placement_strategy`, `--eplb_redundant_experts` | `linear`, `round_robin`, `eplb` | `linear` | DeepSeek EPLB, vendored |
| Synthetic routing | `--moe_routing_distribution`, `--moe_zipf_s` | `uniform`, `hot`, `skew`, `burst`, `zipf` | `uniform` | Zipf fits of routing traces |

`second_hit` writes a block on its `offload_admission_threshold`-th offer and remembers offers in a least-recently-used history of `offload_admission_history_factor` times the tier's capacity.
The write budget refills at DWPD times the tier's capacity per day and refuses writes once the bucket is empty.
The vendored EPLB code runs on PyTorch, which the `eplb` extra installs (`pip install -e '.[eplb]'`).

## Device model

The device-model options make flash timing follow the device instead of TokenSim's per-block store transfer.
Each default keeps TokenSim's timing.
`experiments/systems.py` names pieces of the device model and maps them to these options (`device_options`), as the following table shows.
Its default systems turn every piece on, the paper's systems as printed turn none on, and the E1C and ABL experiments add pieces one at a time.

| Piece in `systems.py` | HBF tier | SSD tier |
| --- | --- | --- |
| `path` | `offload_path: package` | `offload_path: local` |
| `overlap` | `overlap_loads: true`, `media_queue_depth: 32` | the same |
| `rw` | `media_rw: read_priority` | `media_rw: split` |
| `gc` or `gc-copy` | `gc_mode: drop` or `copy` | none |
| `reclaim` | `read_reclaim_threshold: 1e6` | none |

Systems with a media queue also set `media_queue: shared`, systems with batched I/O set `batch_io: true`, and the default systems set both.

### Access path

`offload_path` selects how traffic between the GPU and the offload tier is priced (`_transfer_latency` and `_link_seconds` in `block_store/core.py`).

- `store` (default) prices every transfer as TokenSim's cross-node store transfer followed by the host link.
  The store transfer pays the protocol's fixed latency, 1.5 times across nodes, and its bytes at the smaller of the protocol's bandwidth over its parallel paths and the network link's bandwidth.
  The host link adds its latency and its byte time, and in the `embedded` store mode only the host link remains.
  The media time follows both.
  TokenSim and HBF Sucks? price SSD and HBF tiers this way.
- `local` is a node-local tier behind the host PCIe link, such as the node's SSDs.
  A load or save to the offload tier pays the host link's latency and then the longer of the media time and the host link's byte time, because the bytes stream through the link while the media serves them.
- `package` is HBF on the GPU package.
  Offload traffic pays only `package_link_latency_us` (default 0.1 µs), because the media model already bounds its bytes by the smallest of the array, link and power rates.

In both local paths, traffic to host memory pays the host link's latency and byte time.

### Overlapped loads and queue depth

With `overlap_loads: false` (default), a step's loads run in turn, each starting when the previous one ends, and its blocking saves do the same.
With `overlap_loads: true`, a step issues its loads together and waits for the slowest.
Its blocking saves and write-back writes also issue together.
The media queue still serializes the bytes on each medium.

`media_queue_depth` (default 1) is the number of I/Os a medium keeps in flight.
With a depth of 1, an I/O holds its lane for its fixed latency plus its transfer.
With a larger depth, an I/O's fixed latency runs from its issue time, overlapped with the other outstanding I/Os.
The I/O then completes at the later of its issue time plus its fixed latency and the time its lane frees, plus its transfer time.
Its lane stays busy until it completes, and for at least its fixed latency divided by the depth.
Queue depth takes effect only with a media queue.
The experiments use a depth of 32, which never binds, because a fixed latency divided by 32 is shorter than any block's transfer.
Queued I/Os therefore pay one fixed latency per busy period, close to the byte cursor of UCSC's HBFSim (`mqsim_online.cpp`), which allows depths of 64 to 256.
Neither model limits outstanding commands, which assumes the link grants enough command credits (HBF-EventLab's MOCS bound, about 1 MiB per stack at 1,024 credits).

### Media lanes

`media_queue` decides whether operations wait for a busy medium.

- `none` (default): operations never wait for each other, as in TokenSim.
- `shared`: the tier has one queue per lane, served in issue order.
- `per_rank`: each tensor-parallel rank (the connector's `kv_rank`) has its own queues.
  The backend then describes one rank's devices, and the tier pools `media_channels` of them.
  Because TokenSim simulates a tensor-parallel group through rank 0 (see [Tensor parallelism and tier sizing](#tensor-parallelism-and-tier-sizing)), `media_channels` above 1 gives that rank the capacity of every channel.

`media_rw` decides how reads and page programs (writes) share a medium.

- `split` (default): reads and programs use separate lanes, so a read never waits for a program.
  This is TokenSim's timing and an SSD with program suspend and a DRAM buffer.
- `shared`: one first-in, first-out lane serves reads and programs in issue order, as in the cost model of arXiv 2611.11036.
- `read_priority`: reads and programs use separate lanes, but a read cannot interrupt a program.
  A read waits for the program in service to finish.
  Programs run back to back on the program lane, so the wait is the remainder of one program's fixed latency.
  Only an I/O's leading command waits, so a batched read waits once.
  The non-preemptible program follows HBFSim MBZUAI (`hbf_controller.cpp`), HBF-Sim and HBF-EventLab, since the OCP specification does not mention program suspend.
  HBFSim goes further: a read on a plane waits behind every program and erase already booked there, so this model is the gentler of the two.
  With a queue depth above 1, the read's own fixed latency can overlap the wait by up to one read latency (4 us for the HBFSim stack), and erase time is not modeled.

### Space reclaim

`gc_mode` (default `none`) models erase-unit reclaim of the flash log, and with `none` the write amplification factor (WAF) is 1.
With `drop` or `copy`, the tier is a log of erase units (`_init_segments`, `_place` and `_collect` in `ssd.py`).

- An erase unit is one erase block on every plane of every device: planes times pages per block times page size times stacks (and `media_channels`).
  A preset without geometry gets 256 MiB per stack.
- Writes append to the open unit, and eviction only marks blocks invalid.
- The tier keeps `gc_reserve` (default 0.05) of its units, at least one, as slack, plus two working units.
  Its usable capacity is the rest, and it needs at least the reserve plus four units.
- These are this fork's choices, coarser than HBFSim MBZUAI's, which reclaims one block on one plane, keeps 2 blocks per plane (0.1%) in reserve and always copies live data through HBM.
  With 4 stacks the reserve leaves 94.9% of the tier usable, so a tier that fills (E2 coder, 8H+4F on traceB) evicts earlier than HBFSim would.
  Most such evictions remove blocks that were never read, and HBFSim measures a write amplification within 0.1% of 1 for KV, which supports `drop`.
- When fewer than two units are free, reclaim takes the closed unit with the fewest live blocks.
  `drop` evicts its live blocks.
  `copy` rewrites them to the open unit, and each copy occupies the program lane like a host write, so the copies measure write amplification.
- A unit full of live blocks is dropped in both modes, because copying it frees nothing.
- A block pinned by a read in flight or an unfinished write is copied instead of dropped when the log has room, also in `drop` mode.
- When a reclaim pass frees no space, the next pass drops every block of its victim.

Result fields `gc_copied_blocks`, `gc_dropped_blocks` and `gc_segments` count the copied and dropped blocks and the reclaimed units.

### Read reclaim

Read disturb forces a flash block to be rewritten after a number of page reads (Choi et al., IEEE CAL 2026, measure about 10^6).
With `read_reclaim_threshold` set, every byte read adds pages per block divided by the threshold bytes of expected rewrite.
The pages per block come from the preset, or 256 when it gives none.
`reclaim_write_bytes` counts these bytes for endurance, and the simulation does not time them.

### Batched I/O

With `batch_io: false` (default), every block pays the device's full fixed latency in turn, as in TokenSim.
With `batch_io: true`, a store call's blocks form one I/O per direction: one fixed latency plus the bytes at the batch size's effective bandwidth.
Each block pays its marginal cost within the batch.

## Devices and units

A preset describes one device.
`stacks` multiplies capacity and bandwidth, while latency and energy per bit do not scale.
With a preset, every explicit option is also per device.
Bandwidth per device is the smallest of the array rate, the package link and the power budget, and the run's offload profile records which bound binds (`binding_bounds`).

The experiments' default device is HBFSim's (MBZUAI) stack from `configs/systems/2hbm-6hbf.cfg` at commit `8ab183c` (preset `hbfsim_mbzuai`).
It has 512 GiB, 16 dies of 16 planes, 4 KiB pages, a 4 µs read wait and a 75 µs program time, so one stack reads at 262 GB/s and programs at 14 GB/s.
It has an OCP grade-2 link (1.536 TB/s), 8 and 150 pJ/bit for reads and programs, and a 20 W thermal budget.
HBFSim fixes no endurance, so the preset uses 100,000 program/erase (P/E) cycles, the single-level cell (SLC) value most HBF papers assume.
Without a preset, the plugin keeps the defaults of TokenSim's HBF snapshot: 128 GiB/s sequential read and write, random 4 KiB access at 80% of that, and 12 µs read and 120 µs write latency.

`data/devices/hbfplus/b200_sxm_{8,4,2}hbm.yaml` are B200 GPUs with 8, 4 or 2 HBM3e stacks at 24 GiB and 1.0 TB/s per stack, the per-stack values of TokenSim's HBF-2 B200 variant.
Package comparisons therefore change only the stack count.
Systems are named per GPU, HBM first.
`4H+4F` has 4 HBM stacks and 4 HBF stacks on each GPU, and `8H+SSD4` has 8 HBM stacks per GPU and 4 SSDs per node.

## Tensor parallelism and tier sizing

TokenSim simulates a tensor-parallel (TP) group through its rank 0 (`LLMEngine._is_schedulable_worker`).
Only that rank runs the scheduler and the KV connector, so the store holds rank 0's shard of each key/value (KV) block.
Size the offload tier as that rank's share: its GPU's own HBF stacks, or 1/TP of a node SSD pool.
Node-level write volume is TP times the rank's.
TokenSim's example configurations and those of HBF Sucks? give the one rank the whole node's tier, which overstates its capacity and bandwidth TP times.
`experiments/systems.py` builds both conventions.

## Example

The repository tracks the 4H+4F system of the experiments (E2, drop-in policy) as configuration files that `experiments/systems.py` generated.
`data/clusters/8_b200/tp8_4hbm.json` is one 8-GPU node with 4 HBM stacks per GPU at TP8.
`data/kv_transfer/mooncake_store_hbfplus_4h4f.json` is rank 0's share of the HBF tier, 4 HBFSim stacks with the full device model.

```json
{
    "kv_connector": "MooncakeStoreConnector",
    "kv_connector_extra_config": {
        "mode": "standalone-store",
        "protocol": "rdma",
        "global_segment_size_gb": 1,
        "local_buffer_size_gb": 1,
        "memory_capacity_blocks": 1,
        "replica_num": 1,
        "admission_policy": "always",
        "eviction_policy": "lru",
        "load_async": false,
        "transfer_overlap": false,
        "media_queue": "shared",
        "batch_io": true,
        "offload_path": "package",
        "overlap_loads": true,
        "media_queue_depth": 32,
        "media_rw": "read_priority",
        "gc_mode": "drop",
        "read_reclaim_threshold": 1000000.0,
        "offload": {
            "backend": "tokensim_hbf:HBFBackend",
            "name": "hbf",
            "config": {
                "preset": "hbfsim_mbzuai",
                "stacks": 4
            }
        }
    }
}
```

`memory_capacity_blocks: 1` leaves a one-block host-memory tier, as in the paper's configurations, so KV moves between the GPU and flash.
The following command replays the 400-request window of the SMOKE experiment through these files with the experiments' scheduler settings.
It needs the HBF plugin (`pip install -e examples/storage/hbf`) and `dataset/windows/smoke_w0.jsonl` from [experiments/README.md](../experiments/README.md#setup).

```bash
tokensim --model data/models/qwen3-32b.yaml \
  --cluster data/clusters/8_b200/tp8_4hbm.json \
  --kv_transfer_config data/kv_transfer/mooncake_store_hbfplus_4h4f.json \
  --dataset_path dataset/windows/smoke_w0.jsonl \
  --request_count 400 \
  --batching paged-attn \
  --block_size 16 \
  --max_num_seqs 256 \
  --max_num_batched_tokens 8192 \
  --latency_backend analytical \
  --workload_type qwen_jsonl \
  --verbose none \
  --results_path results/hbfplus-4h4f
```

To try a write policy, add its options to `kv_connector_extra_config`.
For example, the experiments' `writeback-reuse` policy adds `"save_async": true`, `"write_policy": "write_back"` and `"write_back_min_hits": 1`.
Every experiment cell keeps its exact command in `cmd.txt` next to its `cluster.json` and `kv_transfer.json` (see [experiments/README.md](../experiments/README.md#running)).
A cell's command also sets `--trace_timestamp_scale` to the inverse of its load and `--request_count` to the number of requests in its trace.

## New result fields

- `storage_metrics[<store>][<tier>]` adds `admission_rejected_blocks`, `budget_denied_blocks`, `evicted_blocks`, `evicted_unread_blocks`, `queue_wait_seconds`, `gc_copied_blocks`, `gc_dropped_blocks`, `gc_segments` and `reclaim_write_bytes`.
- `hbfplus_write_path` holds `write_back_offered_blocks`, `write_back_skipped_cold_blocks`, `write_back_written_blocks` and `save_seconds_off_critical_path`.
- `hbfplus_request_latencies` holds per-request end-to-end latency (`e2e_s`), time to first token (TTFT, `ttft_s`) and mean time between tokens (TBT, `tbt_s`).
  Service-level objective (SLO) checks use these lists after the run (`experiments/summarize.py`).
- Each entry of `mooncake_offload_profiles` adds an `hbfplus` block with the tier's settings: eviction and admission policies, write budget, media queue and channels, `batch_io`, queue depth, `media_rw`, `gc_mode`, `gc_reserve`, `logical_capacity_blocks`, `segment_blocks`, `read_reclaim_threshold`, `offload_path` and `overlap_loads`.
- The device profile in each offload profile (`profile`) records `binding_bounds`: for reads and writes, the bound that sets the rate (`array`, `link` or `power`) and each bound's rate in bytes per second.
- `latency_backends[...]["hbf_weights"]` records the bytes held in HBF per worker and the time they added.

## Fixes to upstream behavior

`TokenSim/operator_data/workload.py`: the analytical MoE operator counted every token-expert pair as a distinct expert when pricing weight reads.
It now uses the expected number of distinct experts, `E_local (1 - (1 - k/E)^T)`.
At 16 tokens and top-8 of 128 experts, this lowers decode weight bytes by 35%.
Under skewed routing (`hot`, `zipf`), the latency backend instead passes each rank's expected count from per-expert probabilities, `sum(1 - (1 - k s_e / c_e)^T)` over the rank's experts, where `s_e` is the expert's routing share and `c_e` its replica count (`TokenSim/hbfplus/moe.py`, `active_experts`).
It passes the count to the analytical estimate only, so measured tables keep their lookups.
Routing shares are capped at `1/k`, since a token picks an expert at most once (`feasible_shares`), which also sets EPLB's load estimate.
Dense models are unaffected.
This fix has no option, so MoE results differ from upstream TokenSim with every option at its default.

## Validation

- `tests/test_hbfplus.py` and `tests/test_hbfplus_device.py` hold known answers for every policy, preset, bound, batched I/O, media queue, device-model option, write-path option, weight placement and EPLB case.
  The EPLB test is skipped when PyTorch is missing.
- `experiments/validation/validate_regression.py` runs the same configuration through upstream TokenSim (`ca65c0c`) and through this fork.
- `experiments/validation/validate_policies.py` replays the same request streams through the eviction ports and through libCacheSim.

```bash
python -m pytest -q tests
python experiments/validation/validate_regression.py \
  --upstream <TokenSim@ca65c0c> \
  --upstream-python <python>
python experiments/validation/validate_policies.py make
python experiments/validation/validate_policies.py ours
python experiments/validation/validate_policies.py lcs       # Linux or WSL, needs `pip install libcachesim`
python experiments/validation/validate_policies.py compare
```

The policy steps keep their request streams and miss ratios in a scratch directory under the system's temporary directory.
Pass the same `--work <dir>` to every step when `lcs` runs on another system, such as Windows Subsystem for Linux (WSL).
`experiments/validation/` keeps the outputs.
The fork matches upstream TokenSim on all 108 compared result fields (`regression.txt`).
One difference remains with every option at its default: a write of several blocks under one key that is refused for lack of space still evicts the victims it gathered, where upstream evicts none.
TokenSim's stores write one block per key, so a serving run never takes this path.
The eviction ports match libCacheSim 0.3.5 (`policies.csv`): LRU, FIFO and LFU exactly, ARC within 1.0 point of miss ratio, and S3-FIFO within 0.35 points on average.
ARC is a hybrid that follows the ARC paper's ghost-hit rule and vLLM's replacement test, so it differs from vLLM's `arc.py` by up to 2 points.
libCacheSim 0.3.5 implements the December 2024 revision of S3-FIFO, which moves new objects to the main queue once the small queue fills before the first eviction.
That rule causes the whole S3-FIFO gap, and a transliteration of the SOSP'23 `S3FIFO.c` that the port follows matches it within 0.02 points.
