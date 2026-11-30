# hbf-plus: swappable KV and expert policies for HBF studies

hbf-plus extends TokenSim's `hbf` branch with the mechanisms HBF studies need
and makes each one a configuration switch. With every switch at its default,
the simulator reproduces upstream TokenSim exactly for dense models (see
"Validation"). MoE models differ by the expert-count fix in
`TokenSim/operator_data/workload.py`, which has no switch.
All new code lives in `TokenSim/hbfplus/`; the hooks in existing files are
marked `hbf-plus`.

## What can be swapped

| Mechanism | Option (Mooncake store JSON unless noted) | Values | Default (TokenSim) | Source |
|---|---|---|---|---|
| Flash-tier eviction | `offload_eviction_policy` | `lru`, `fifo`, `lfu`, `mru`, `filo`, `arc`, `s3fifo` | `lru` | SGLang `evict_policy.py`; ARC with the paper's ghost-hit rule and vLLM `kv_offload/.../arc.py`'s replacement test; libCacheSim `S3FIFO.c` |
| Host-memory tier eviction | `eviction_policy` | the same, or `none` | `lru` | same |
| Flash-tier admission | `offload_admission_policy` | `always`, `second_hit` | `always` | SGLang HiCache `write_through_selective` (threshold 2) |
| Write budget | `write_budget_dwpd`, `write_budget_burst_s` | drive writes per day, seconds of burst | off | token bucket held to a DWPD rating |
| When KV is written | `write_policy` | `write_through` (at prefill), `write_back` (on GPU eviction) | `write_through` | SGLang HiCache `write_back`; demotion rule of arXiv 2609.39131 |
| Reuse gate for write-back | `write_back_min_hits` | GPU hits a block needs before it is written | 0 | write a demoted block only if the GPU cache hit it, after char-HBF's demotion rule |
| Writes off the critical path | `save_async` | `true`, `false` | `false` | Mooncake's asynchronous SSD offload |
| Media contention | `media_queue`, `media_channels` | `none`, `shared`, `per_rank` | `none` | one FIFO server per direction per medium (one per GPU with `per_rank`); see `media_rw` for reads behind writes |
| Access path (device model) | `offload_path`, `package_link_latency_us` | `store`, `local`, `package` | `store` | `store`: cross-node RDMA plus host PCIe (TokenSim, HBF Sucks?); `local`: host PCIe only (node SSDs); `package`: on-package HBF pays only the link latency, bytes bounded by the media model (HBFSim MBZUAI, OCP spec) |
| Overlapped I/O (device model) | `overlap_loads`, `media_queue_depth` | `true`/`false`, commands in flight | `false`, 1 | a step's loads and blocking saves issue together; fixed latency overlaps across outstanding commands (UCSC HBFSim, OCP command credits) |
| Reads and programs (device model) | `media_rw` | `split`, `shared`, `read_priority` | `split` | `read_priority`: a read waits out the page program in service, flash without program suspend (HBFSim MBZUAI, OCP); `shared`: one FIFO (cost model 2611.11036) |
| Space reclaim (device model) | `gc_mode`, `gc_reserve` | `none`, `drop`, `copy`; reserve fraction | `none`, 0.05 | erase-unit log over every plane; reclaim the emptiest unit when fewer than two are free; `copy` measures write amplification (OCP host reclaim, HBFSim greedy GC) |
| Read reclaim (device model) | `read_reclaim_threshold` | page reads per erase block | off | rewrite bytes = read bytes x pages per block / threshold (Choi et al., IEEE CAL 2026) |
| Batched flash I/O | `batch_io` | `true`, `false` | `false` | a store call's blocks form one I/O, as deep NVMe queues and HBF's outstanding page commands allow |
| Flash device | `offload.config.preset`, `stacks` | `hbfsim_mbzuai`, `consensus_1tbps`, `char_hbf`, `hbf_sucks`, `hbfsim_ecnu`, `sandisk_1p6`, `kioxia_cm7v`, `micron_9550`, `cxl_dram` | none | `examples/storage/hbf/tokensim_hbf/presets.py` |
| Bandwidth bound | `link_bandwidth_bytes_per_s`, `power_budget_w`, `thermal_cap` | per device | array rate only | min(array, link, power), HBF Sucks? Eq. 2 |
| Weights in HBF | cluster worker group `hbf_weights` | `fraction`, `read_bandwidth_bytes_per_s`, `read_latency_us`, `prefetch` | off | H3, FLINT, arXiv 2611.11036 |
| Expert placement | `--expert_placement_strategy`, `--eplb_redundant_experts` | `linear`, `round_robin`, `eplb` | `linear` | DeepSeek EPLB (vendored) |
| Synthetic routing | `--moe_routing_distribution`, `--moe_zipf_s` | `uniform`, `hot`, `skew`, `burst`, `zipf` | `uniform` | Zipf fits of routing traces |

## Devices and units

A preset describes one device. `stacks` multiplies capacity and bandwidth;
latency and per-bit energy do not scale. With a preset, every explicit option
is also per device. Bandwidth per device is the smallest of the array rate,
the package link and the power budget, and the run's offload profile records
which bound binds. With `media_queue: per_rank` the backend is one GPU's
stacks and the tier pools `media_channels` of them.

The default device is HBFSim's (MBZUAI) stack from `configs/systems/2hbm-6hbf.cfg`
at commit `8ab183c`: 512 GiB, 16 dies of 16 planes, 4 KiB pages, 4 us read
wait, 75 us program time, so 262 GB/s array read and 14 GB/s program per stack,
an OCP grade-2 link (1.536 TB/s), 8 / 150 pJ/bit and a 20 W thermal budget.
HBFSim fixes no endurance; the preset uses 100,000 P/E (SLC), the value most
HBF papers assume.

`data/devices/hbfplus/b200_sxm_{8,4,2}hbm.yaml` are B200 GPUs with 8, 4 or 2
HBM3e stacks at 24 GiB and 1.0 TB/s per stack (the per-stack values of
TokenSim's HBF-2 B200 variant), so package comparisons change only the stack
count. Systems are named per GPU, HBM first: `4H+4F` is 4 HBM stacks and 4
HBF stacks on each GPU; `8H+SSD4` is 8 HBM stacks per GPU and 4 SSDs per node.

## Tensor parallelism and tier sizing

TokenSim simulates a tensor-parallel group through its rank 0
(`LLMEngine._is_schedulable_worker`). Only that rank runs the scheduler and
the KV connector, so the store holds rank 0's shard of each KV block. Size the
offload tier as that rank's share: its GPU's own HBF stacks, or 1/TP of a node
SSD pool. Node-level write volume is TP times the rank's. TokenSim's example
configurations, and those of HBF Sucks?, give the one rank the whole node's
tier, which overstates its capacity and bandwidth TP times.
`experiments/systems.py` builds both conventions.

## Example

```json
{
  "kv_connector": "MooncakeStoreConnector",
  "kv_connector_extra_config": {
    "mode": "standalone-store", "memory_capacity_blocks": 1,
    "write_policy": "write_back", "write_back_min_hits": 1, "save_async": true,
    "offload_eviction_policy": "s3fifo", "offload_admission_policy": "always",
    "media_queue": "per_rank", "media_channels": 8,
    "offload": {"backend": "tokensim_hbf:HBFBackend", "name": "hbf",
                "config": {"preset": "hbfsim_mbzuai", "stacks": 4}}
  }
}
```

## New result fields

* `storage_metrics[...]`: `admission_rejected_blocks`, `budget_denied_blocks`,
  `evicted_blocks`, `evicted_unread_blocks`, `queue_wait_seconds`.
* `hbfplus_write_path`: blocks offered, skipped and written by write-back, and
  save time moved off the critical path.
* `hbfplus_request_latencies`: per-request end-to-end, TTFT and mean TBT.
* `latency_backends[...]["hbf_weights"]`: bytes held in HBF and added time.

## Fixes to upstream behavior

* `TokenSim/operator_data/workload.py`: the analytical MoE operator counted
  every token-expert pair as a distinct expert when pricing weight reads. It
  now uses the expected number of distinct experts, `E_local (1 - (1 - k/E)^T)`.
  At 16 tokens, top-8 of 128 experts, this lowers decode weight bytes by 35%.
  Dense models are unaffected.

## Validation

* `tests/test_hbfplus.py`: known answers for every policy, preset, bound, batched I/O,
  queue, weight placement and EPLB case.
* `experiments/validate_regression.py`: with default options the fork's
  result equals upstream TokenSim (`ca65c0c`) field for field.
* `experiments/validate_policies.py`: the eviction ports against reference
  behavior on synthetic traces.
