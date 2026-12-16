# hbf-plus: swappable KV and expert policies for HBF studies

hbf-plus extends TokenSim's `hbf` branch with the mechanisms that studies of High-Bandwidth Flash (HBF) as a key/value (KV) cache and weight tier need, and makes each one a configuration option.
With every option at its default, the simulator reproduces upstream TokenSim exactly, for dense and mixture-of-experts (MoE) models alike (see [Validation](#validation)).
The experiments ([experiments/README.md](../experiments/README.md)) compare GPU packages that hold High Bandwidth Memory (HBM) and HBF stacks against node pools of solid-state drives (SSDs).

## Where the code lives

| Path | Contents |
| --- | --- |
| `TokenSim/hbfplus/` | New modules: eviction orders, admission rules and the write budget, expert placement with DeepSeek's Expert Parallelism Load Balancer (EPLB, vendored verbatim), the asynchronous write buffer, and weights held in HBF and the stacks they share |
| `TokenSim/mooncake/ssd.py`, `flash_planes.py`, `flash_log.py` | The offload tier's device model: media queues, queue depth, reads behind programs, plane and erase bookings, batched I/O, erase-unit reclaim and read reclaim |
| `TokenSim/mooncake/config.py`, `TokenSim/mooncake/store.py` | Store options and their validation, the host-memory tier's eviction order and refused writes |
| `TokenSim/kv_transfer/connectors/block_store/core.py`, `plans.py`, `saves.py` | Write-back, asynchronous saves and their write buffer, the access path and overlapped loads |
| `TokenSim/storage/config.py`, `TokenSim/storage/factory.py` | `offload.reserved_bytes`, device capacity held by other data such as weights |
| `examples/storage/hbf/tokensim_hbf/` | Device presets, `stacks` and the bandwidth bound in the HBF storage plugin |
| `TokenSim/cli/arguments.py`, `configuration.py`, `run.py` | Command-line options for EPLB placement and Zipf routing |
| `data/devices/hbfplus/`, `data/models/qwen3-32b.yaml` | B200 packages with 2 to 8 HBM3e stacks, and the dense model of the experiments |
| `TokenSim/hbfplus/step_cost.py`, `data/step_costs/` | Fixed per-step cost profiles of the analytical latency model ([step-cost.md](step-cost.md)) |
| `tests/test_hbfplus.py`, `tests/test_hbfplus_device.py`, `tests/test_hbfplus_flash.py`, `tests/test_hbfplus_writes.py` | Known-answer tests |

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
| Asynchronous write buffer | `async_write_buffer_bytes` | bytes per rank held by writes in flight | unbounded | vLLM `OffloadingConnector` store fences, Mooncake and HiCache staging (see [Write path](#write-path)) |
| Batched flash I/O | `batch_io` | `true`, `false` | `false` | a store call's blocks form one I/O, as deep NVMe queues and HBF's outstanding page commands allow |
| Device model | `offload_path`, `package_link_latency_us`, `overlap_loads`, `media_queue`, `media_channels`, `media_queue_depth`, `media_rw`, `media_erase`, `gc_mode`, `gc_unit`, `gc_reserve`, `gc_reserve_blocks`, `read_reclaim_threshold` | see [Device model](#device-model) | TokenSim's timing | HBFSim (MBZUAI and UCSC), Open Compute Project (OCP) HBF specification, IEEE Computer Architecture Letters (CAL) |
| Flash device | `offload.config.preset`, `stacks`, `erase_latency_us`, `ecc_decode_latency_us` | `hbfsim_mbzuai`, `consensus_1tbps`, `char_hbf`, `hbf_sucks`, `hbfsim_ecnu`, `sandisk_1p6`, `kioxia_cm7v`, `micron_9550`, `cxl_dram` | none | `examples/storage/hbf/tokensim_hbf/presets.py` |
| Bandwidth bound | `link_bandwidth_bytes_per_s`, `power_budget_w`, `thermal_cap`, `command_credits`, `command_bytes`, `channels` | per device | array rate only | min(array, link, power), HBF Sucks? Eq. 2, and the command-credit bound of HBF-EventLab (see [Command credits](#command-credits)) |
| Weights in HBF | cluster worker group `hbf_weights` | `fraction`, `read_bandwidth_bytes_per_s`, `read_latency_us`, `prefetch`, `derate`, `share_stacks` | off | H3, FLINT, arXiv 2611.11036 (see [Weights in HBF](#weights-in-hbf)) |
| Expert placement | `--expert_placement_strategy`, `--eplb_redundant_experts` | `linear`, `round_robin`, `eplb` | `linear` | DeepSeek EPLB, vendored |
| Synthetic routing | `--moe_routing_distribution`, `--moe_zipf_s`, `--moe_routing_seed` | `uniform`, `hot`, `skew`, `burst`, `zipf`, `empirical` | `uniform` | Zipf, or a measured profile (`data/moe_routing/README.md`) |
| Measured routing profile | `--moe_routing_profile` | JSON list of per-expert shares | none | Qwen3-30B-A3B router traces, CC BY 4.0 |
| Experts read per MoE step | `--moe_expert_count` | `pairs`, `expected` | `pairs` | see [MoE expert count](#moe-expert-count) |
| Fixed per-step cost | `--step_cost_profile` | `practice`, `sota`, `ragged` (control) | the device's launch costs and the topology's all-reduce | production engines on B200, and megakernel and barrier-free all-reduce papers (see [step-cost.md](step-cost.md)) |

`second_hit` writes a block on its `offload_admission_threshold`-th offer and remembers offers in a least-recently-used history of `offload_admission_history_factor` times the tier's capacity.
The write budget refills at DWPD times the tier's rated capacity per day and refuses writes once the bucket is empty.
The rated capacity is the device's `dwpd_capacity_bytes` when its preset records one (3.2 TB for each CM7-V drive, see [Devices and units](#devices-and-units)), and the modeled capacity otherwise.
The vendored EPLB code runs on PyTorch, which the `eplb` extra installs (`pip install -e '.[eplb]'`).

## Device model

The device-model options make flash timing follow the device instead of TokenSim's per-block store transfer.
Each default keeps TokenSim's timing.
`experiments/systems.py` names pieces of the device model and maps them to these options (`device_options` and `device_tier_options`), as the following table shows.
Its default systems turn every piece on, the paper's systems as printed turn none on, and the E1C and ABL experiments add pieces one at a time.

| Piece in `systems.py` | HBF tier | SSD tier |
| --- | --- | --- |
| `path` | `offload_path: package` | `offload_path: local` |
| `overlap` | `overlap_loads: true`, `media_queue_depth: 32` | the same |
| `rw` | `media_rw: plane` | `media_rw: split` |
| `gc` or `gc-copy` | `gc_mode: drop` or `copy`, `gc_unit: block`, `gc_reserve_blocks: 2` | none |
| `erase` | `media_erase: true` | none |
| `reclaim` | `read_reclaim_threshold: 1e6` | none |
| `credits` | `offload.config.command_credits: 1024` | none |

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
A read held behind a program (`media_rw: read_priority` or `plane`) starts its fixed latency when the program ends.
Its lane stays busy until it completes, and for at least its fixed latency divided by the depth.
Queue depth takes effect only with a media queue.
The experiments use a depth of 32, so an I/O holds its lane for at least its fixed latency divided by 32.
That floor binds when it exceeds the I/O's transfer.
For Qwen3-32B blocks (524,288 bytes per rank), it binds for single-block writes on the device-enabled paper tier (`paper-HBF2-rank-batch-device`, 120 µs ÷ 32 = 3.75 µs against a 3.495 µs transfer) and for single-block reads on four Sandisk stacks (`sandisk_1p6`, 3 µs ÷ 32 = 0.094 µs against 0.082 µs).
There it adds at most about 0.25 µs of lane time per I/O.
A batched I/O carries a request's blocks, so its longer transfer amortizes the fixed latency.
The aggregate effect on a full trace has not been measured.
Where the floor does not bind, queued I/Os pay one fixed latency per busy period, close to the byte cursor of UCSC's HBFSim (`mqsim_online.cpp`), which allows depths of 64 to 256.
The device bounds outstanding commands separately (see [Command credits](#command-credits)).

An I/O's fixed latency and transfer time come from the backend's `estimate_io` (`examples/storage/hbf/tokensim_hbf/backend.py`).
It charges one first-access latency and then streams the I/O's bytes at the device's bounded rate, so its time is a fixed startup plus a term proportional to the size (an affine model).
NAND flash programs one page per plane in each program time, so a large write proceeds in waves of pages across the planes.
The affine model approximates that wave timing and does not reproduce it exactly.
A save of 256 Qwen3-32B KV blocks (524,288 bytes each on one rank) to four HBFSim stacks (1,024 planes with 4 KiB pages) fills exactly 32 waves of 75 µs programs.
Streaming its bytes at the backend's 56 GB/s takes 2.397 ms, `estimate_io` adds one 75 µs startup for 2.472 ms, and ideal discrete page waves take 2.400 ms.
With the plane model and erases on (`media_rw: plane`, `media_erase: true`), the same save to fresh planes completes in 4.40 ms, because each plane erases a block for 2 ms before the 2.400 ms of program waves.
The SSD presets use the same formula with their own latencies and rates.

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
  A read waits for the program in service on the tier's program lane to finish.
  Programs run back to back on that lane, so the wait is the remainder of one program's fixed latency.
  Only an I/O's leading command waits, so a batched read waits once.
- `plane`: reads and programs use separate lanes, and every program and erase also holds the planes its pages occupy (see [Planes](#planes)).
  A read waits until every program and erase already booked on its planes has ended, and then pays its full fixed latency and its transfer.
  A read of other planes does not wait, and a waiting read does not hold up the read lane.

The non-preemptible program of `read_priority` and `plane` follows HBFSim MBZUAI (`hbf_controller.cpp`), HBF-Sim and HBF-EventLab, since the OCP specification does not mention program suspend.

### Planes

With `media_rw: plane` or `media_erase: true`, the tier books programs and erases on planes (`flash_planes.py`), as HBFSim MBZUAI does.
HBFSim holds a plane for each page program and each block erase as one non-preemptible window (`schedule_buffered_program_page` and `schedule_erase_block` in `src/host/hbf_controller.cpp`, lines 10400-10456 and 10523-10571).
A read's sense on that plane moves past every window already booked there (`schedule_read_page`, lines 10008-10057).
The flash channel carries a page's bytes for about 43 ns (lines 10135-10140), so the plane is the resource a read waits for.

- The tier has the preset's `planes` times `stacks` planes.
  A preset without `planes` gets the planes that sustain its program rate, the array write rate times the write latency divided by the page size.
- A key's pages take the next planes of a round-robin cursor, as HBFSim gives each data page the next plane of its stack (`choose_allocation_plane` and `stack_local_plane`, lines 8758-8765 and 6173-6183).
  With `gc_unit: block`, the planes form groups as wide as a key, and keys take the groups in turn.
- A write keeps the program lane's timing.
  Each of its pages programs its plane for the write latency, and the programs end when the lane model completes the write.
  A plane that is still busy starts its program later, and the write completes when its last page does.
- With `media_erase: true`, the first program of each erase block, every `pages_per_block` pages of a plane, waits for a block erase of the preset's `erase_latency_us` on that plane.
  The erase starts when the write reaches the device.
  HBFSim erases a block at its first page program (`prepare_program` in `src/physical/hbf/hbf_device.cpp`, lines 223-242), also after reclaim (`hbf_gc.cpp`, lines 859-860), and it starts with no pre-erased blocks.
  A preset without `erase_latency_us` books no erases.
- Reads do not book planes, so a program never waits for a read.
  HBFSim also books each read's sense, which can delay a program by one read latency.
- `media_rw: plane` and `media_erase` need `media_channels: 1`.

### Space reclaim

`gc_mode` (default `none`) models erase-unit reclaim of the flash log, and with `none` the write amplification factor (WAF) is 1.
With `drop` or `copy`, the tier is a log of erase units (`flash_log.py`).

- `gc_unit: stripe` (default) makes an erase unit one erase block on every plane of every device: planes times pages per block times page size times stacks (and `media_channels`).
  A preset without geometry gets 256 MiB per stack.
- `gc_unit: block` follows HBFSim MBZUAI, which reclaims one erase block on one plane (`src/host/hbf_gc.cpp`).
  A key's pages stripe over consecutive planes, so the blocks that hold one key's pages hold the same keys and die together.
  A unit is therefore one erase block on each plane of a group as wide as a key.
  For the 512 KiB key of one Qwen3-32B rank, a group has 128 planes and a unit holds 128 MiB, or 256 keys.
  The planes form as many groups as fit, and keys take the groups in turn, each group with its own open and free units.
  HBFSim rotates the first plane of each round of pages, which mixes keys across erase blocks, so its blocks die less uniformly than these units.
  A preset without geometry gets the planes of [Planes](#planes), 256 pages per block and 4 KiB pages.
- Writes append to their group's open unit, and eviction only marks blocks invalid.
- Each group keeps `gc_reserve` (default 0.05) of its units, at least one, as slack, plus two working units.
  `gc_reserve_blocks` replaces the fraction with a number of erase blocks per plane, at least one, which is that many units per group.
  HBFSim keeps 2 (`hbf-gc-reserved-free-blocks-per-plane`).
  The usable capacity is the rest, and each group needs at least the reserve plus four units.
- With 4 HBFSim stacks, 2 blocks per plane leave 99.80% of the tier usable, against 94.87% with the 5% reserve.
  HBFSim's own logical capacity excludes the same reserve and one open block per plane, 99.85% before its mapping pages (`logical_capacity_bytes` in `src/host/hbf_config.hpp`).
  Most evictions under `drop` remove blocks that were never read, and HBFSim measures a write amplification within 0.1% of 1 for KV, which supports `drop`.
- When fewer than two units of a group are free, reclaim takes the group's closed unit with the fewest live blocks.
  `drop` evicts its live blocks.
  `copy` reads each live block and then programs it into the group's open unit, as HBFSim copies every live page through HBM, a page read followed by a page program (`hbf_gc.cpp`, lines 710-743).
  The copies occupy the read and program lanes, and their planes, like host I/O, so they measure write amplification.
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

### Command credits

The OCP specification bounds the commands a stack's base die holds at once by its Maximum Outstanding Commands Selected (MOCS), from 1 to 16,384.
HBF-EventLab (arXiv 2611.19861) counts these credits per channel, and its experiments select 1,024 (Section 4.2).
The HBF plugin's `command_credits` applies that bound as a rate by Little's law.
Each direction runs at most at `stacks` times `channels` times `command_credits` times `command_bytes` bytes in flight, divided by the read latency with its error-correcting code (ECC) decode or by the write latency.
The bound joins the array, link and power bounds, and `binding_bounds` records it as `credits`.
It needs the preset's `channels`, 16 for every OCP stack, and it is off without `command_credits`.
`command_bytes` (default 4,096) is one page, the longest OCP burst and the page command of HBFSim.
At 1,024 credits of one page, a stack holds 64 MiB in flight, 15.8 TB/s of HBFSim reads and 895 GB/s of programs, so the bound binds no preset.
HBF-EventLab sends 64 B commands.
Its read path supports no longer burst (`src/architecture/execution_configuration.cpp`), and its writes default to 64 B fragments (`host.write_mode`).
With `command_bytes: 64` a stack holds 1 MiB in flight, which bounds HBFSim reads at 247 GB/s, below the 262 GB/s array rate, and the consensus and Sandisk stacks at about a quarter of theirs.

## Devices and units

A preset describes one device.
`stacks` multiplies capacity and bandwidth, while latency and energy per bit do not scale.
With a preset, every explicit option is also per device.
Bandwidth per device is the smallest of the array rate, the package link, the power budget and, with `command_credits`, the command credits, and the run's offload profile records which bound binds (`binding_bounds`).
The power bound applies to reads and programs separately, so each direction can use the whole power budget while the other runs.
The experiments' average HBF power is 2 to 2.5 W per stack against its 20 W budget, so a budget shared by the two directions would not bind.
That figure counts KV traffic only: in the E6 and E6B cells, weight reads would add 3.0 to 8.7 W per stack on HBFSim stacks and 4.1 to 17.1 W on consensus stacks ([limitations.md](limitations.md#hbf-power)).

The experiments' default device is HBFSim's (MBZUAI) stack from `configs/systems/2hbm-6hbf.cfg` at commit `8ab183c` (preset `hbfsim_mbzuai`).
It has 512 GiB, 16 dies of 16 planes, 4 KiB pages, a 4 µs read wait and a 75 µs program time, so one stack reads at 262 GB/s and programs at 14 GB/s.
It has an OCP grade-2 link (1.536 TB/s) of 16 channels, 8 and 150 pJ/bit for reads and programs, and a 20 W thermal budget.
Every read adds a 250 ns ECC decode (`ecc_decode_latency_us`, HBFSim's `hbf-ecc-decode-latency-ns`), and a block erase takes 2 ms (`erase_latency_us`).
HBFSim fixes no endurance, so the preset uses 100,000 program/erase (P/E) cycles, the single-level cell (SLC) value most HBF papers assume.
Without a preset, the plugin keeps the defaults of TokenSim's HBF snapshot: 128 GiB/s sequential read and write, random 4 KiB access at 80% of that, and 12 µs read and 120 µs write latency.

The SSD presets state endurance as a DWPD rating over five years (`dwpd_rating`).
`dwpd_capacity_bytes` records the capacity a rating is stated on when it differs from the modeled capacity, and it scales with `stacks` as the capacity does.
KIOXIA states the CM7-V's 3 DWPD on the whole 3,200 GB drive, and `kioxia_cm7v` models 3 TB of each drive as cache, as HBF Sucks? does.
`experiments/summarize.py` sets an SSD's write budget to the rating times the rated capacity over five years and reports it in `pe_cycles` as cycles of the modeled capacity.

`data/devices/hbfplus/b200_sxm_{8,7,6,5,4,3,2}hbm.yaml` are B200 GPUs with 2 to 8 HBM3e stacks at 24 GiB and 1.0 TB/s per stack, the per-stack values of TokenSim's HBF-2 B200 variant.
Package comparisons therefore change only the stack count.
Systems are named per GPU, HBM first.
`4H+4F` has 4 HBM stacks and 4 HBF stacks on each GPU, and `8H+SSD4` has 8 HBM stacks per GPU and 4 SSDs per node.

## Device scenarios

`experiments/scenarios.csv` holds the per-stack HBF parameters that the SCEN and TORNADO experiments vary, one row per parameter and one column per parameter set.
`base` is the default stack (preset `hbfsim_mbzuai`), and a test checks that every base value equals the preset.
`min` and `max` give each parameter's range in the sources, and `optimistic` and `pessimistic` are whole sets that favour or disfavour HBF.
`max` also runs as a whole set, a stress set of range ends that no single device states together (see below).
The `source` column says where each value comes from.
Capacity (512 GiB), page size (4 KiB), dies and erase time (2 ms) stay at the preset in every set, so the table leaves them out.

| Parameter | Unit | Base | Min | Max (stress) | Optimistic | Pessimistic |
|---|---|---:|---:|---:|---:|---:|
| `read_latency_us` | us | 4 | 1 | 30 | 3 | 20 |
| `write_latency_us` | us | 75 | 50 | 250 | 50 | 250 |
| `read_bandwidth` | GB/s | 262 | 112.5 | 1,600 | 1,600 | 112.5 |
| `write_bandwidth` | GB/s | 14 | 8 | 56 | 56 | 8 |
| `pe_cycles` | P/E cycles | 100,000 | 3,300 | 1,000,000 | 1,000,000 | 3,300 |
| `read_energy_pj_per_bit` | pJ/bit | 8 | 6.8 | 30 | 6.8 | 20 |
| `write_energy_pj_per_bit` | pJ/bit | 150 | 10 | 150 | 10 | 150 |
| `power_budget_w` | W | 20 | 10 | 104.4 | 104.4 | 20 |
| `link_bandwidth` | GB/s | 1,536 | 1,536 | 3,072 | 3,072 | 1,536 |

`experiments/scenarios.py` turns a column into the per-stack overrides that `systems.hbf` takes.
It converts GB/s to bytes per second and sets the sequential and random 4 KiB rates of a direction together.
It checks each row's unit, that every value is a positive number, and that every set lies between the row's min and max.
`systems.hbf` then gives the stack the planes its program rate and program time need (`_planes_for`).
Reads do not book planes (see [Planes](#planes)), so the read rate needs no plane count.

A stack delivers, in each direction, the smallest of its array rate, its link and the rate its power budget sustains (see [Devices and units](#devices-and-units)).
The power bound is the budget minus the 2 W idle power, divided by the energy per bit times 8 bits.
A whole set describes one device, so `whole_set` raises `ScenarioError` when a bound would cap one of its stated rates.
Base, Min, Optimistic and Pessimistic deliver every rate they state.
Pessimistic is the parameter atlas's slow corner, a device bounded by its power budget.
Its 20 W budget less the 2 W idle power sustains 18 W / (20 pJ/bit x 8 bits) = 112.5 GB/s of reads, which is the read rate it states.
Its other values deliver as stated: 8 GB/s of programs sit under the 15 GB/s that 18 W sustain at 150 pJ/bit, and both rates sit under the grade-2 link.
Min's read rate is 112.5 GB/s as well, so every set lies within its row's min and max.
Max keeps each row's largest value, the end of the range in the literature, and these ends do not describe one device.
`STRESS_SETS` in `experiments/scenarios.py` marks it as a stress set, which `whole_set` passes as written.
Its 104.4 W sustain 426.7 GB/s of reads at 30 pJ/bit against the 1,600 GB/s it states, so its cells run at the rate the power bound leaves, as the tornado's capped settings do.
Its 56 GB/s of programs stay under the 85.3 GB/s its power budget sustains at 150 pJ/bit.
Each cell's offload profile records the delivered rates and the binding bound (`binding_bounds`).
SCEN runs all five sets, and `HELD_SETS` in `experiments/matrix_scenarios.py` is empty.
It lists a device set whose stated rates a bound caps, until its values deliver them.

The tornado sets one parameter to its min or its max and keeps the others at base.
It skips the ends equal to base, the grade-2 link and 150 pJ/bit programs, which leaves 16 settings.
Power budget and energy per bit change the simulation only through the power bound, so a tornado setting may lower a delivered rate.
Four settings do, and every setting records what the stack delivers and which bound binds.

| Setting | Delivered per stack | Binding bound |
|---|---|---|
| `read_bandwidth` at 1,600 GB/s | 281.3 GB/s of reads | power, 18 W at 8 pJ/bit |
| `write_bandwidth` at 56 GB/s | 15.0 GB/s of programs | power, 18 W at 150 pJ/bit |
| `read_energy_pj_per_bit` at 30 | 75.0 GB/s of reads | power, 18 W at 30 pJ/bit |
| `power_budget_w` at 10 W | 125.0 GB/s of reads and 6.7 GB/s of programs | power, 8 W |

Six settings leave every delivered rate and latency at base: both endurance settings, read and program energy at their min, the 104.4 W budget and the grade-3 link.
Their simulations match base, and only the endurance and energy that `summarize.py` derives from them differ.
`python experiments/scenarios.py` prints the table and what each set and setting delivers.

To change a value, edit its cell and its `source` in `scenarios.csv`.
Then run `python experiments/scenarios.py` and `tests/test_experiments_scenarios.py`, which check the units, ranges, couplings and the order Optimistic, Base, Pessimistic.
A changed min or max moves the tornado with it.
To add a scenario, add a column before `source` with a value for every row, and add its name to `SCEN_SETS` in `experiments/matrix_scenarios.py`.
A set of range ends that no device delivers together also goes in `STRESS_SETS`, and its cells then record what it delivers.
A new value outside a row's min and max needs that range widened, so the tornado still spans every set.

## Tensor parallelism and tier sizing

TokenSim simulates a tensor-parallel (TP) group through its rank 0 (`LLMEngine._is_schedulable_worker`).
Only that rank runs the scheduler and the KV connector, so the store holds rank 0's shard of each key/value (KV) block.
Size the offload tier as that rank's share: its GPU's own HBF stacks, or 1/TP of a node SSD pool.
Node-level write volume is TP times the rank's.
TokenSim's example configurations and those of HBF Sucks? give the one rank the whole node's tier, which overstates its capacity and bandwidth TP times.
`experiments/systems.py` builds both conventions.

## Write path

`write_policy`, `write_back_min_hits` and `save_async` decide when KV is written and whether a step waits for the write (`block_store/saves.py`).

### Asynchronous write buffer

With `save_async: true`, a step does not wait for its flash writes, but each write's bytes stay in memory until the flash program completes.
`async_write_buffer_bytes` bounds those bytes for each rank (`TokenSim/hbfplus/write_buffer.py`).
Each block of a write holds its bytes from the write's issue until the store reports the block readable, and the write's last block until the whole write completes.
When a prompt save or a write-back demotion would raise the bytes in flight above the bound, the step waits until the earliest blocks complete and the rest fit.
A write larger than the bound therefore waits until all but the bound's bytes of it are written.
TokenSim saves a prompt as one write when its prefill ends, so a long prompt can exceed the bound on its own, while a vLLM store job covers only one step's blocks.

- Unset (default), the step never waits, as before the buffer existed.
- `0` makes every asynchronous write hold the step until it completes, the same wait as `save_async: false`.
- A bound in between makes only bursts wait.

The wait follows vLLM's `OffloadingConnector` (vllm-project/vllm at `6d779a4`).
vLLM stores blocks asynchronously and fences a store's source GPU blocks until the store finishes.
A step that reallocates a fenced block waits for that store before it runs (`offloading/scheduler.py` lines 1399-1411, `offloading/worker.py` lines 237-260).
TokenSim's write-back evicts a block to reuse it at once, so the fence alone would make every demotion block.
The buffer stands for memory that holds evicted KV while flash programs it.
SGLang HiCache copies a write-back block to its host pool and waits for that copy at eviction (`unified_radix_cache.py` lines 1089-1093 at sgl-project/sglang `aa1fb70`), and Mooncake keeps a write in its DRAM segment until it is persisted.

The experiments bound every policy with `save_async` by the store client's staging buffer, `local_buffer_size`, which is 1 GiB per rank (`kv_transfer_config` in `experiments/systems.py`).
1 GiB is Mooncake's default client buffer (`DEFAULT_LOCAL_BUFFER_SIZE` in `python/mooncake/mooncake_config.py`), and TokenSim already counts that buffer per rank against host memory.
Mooncake's SSD tier stages its direct I/O through a 1,280 MiB client buffer (`FileStorageConfig::local_buffer_size`), which vLLM's Mooncake connector mirrors (`DEFAULT_MOONCAKE_DISK_STAGING_BUFFER_BYTES`).

The 1 GiB bound does not bind on traceA at 1.5 times its rate: 8H+SSD4 peaks at 734 MiB in flight with `writeback-reuse` and at 999 MiB with `async`.
A 128 MiB bound, one eighth of a 1 GiB buffer shared by a node, adds waits there, and a bound of 0 matches blocking demotions.

`hbfplus_write_path` reports the time steps waited for the buffer (`write_buffer_wait_seconds`), the writes that waited (`write_buffer_waits`) and the most bytes held after any wait (`async_write_peak_bytes`).
Without a bound, `async_write_peak_bytes` is the smallest buffer that would never make a step wait.

## Weights in HBF

`hbf_weights` in a cluster worker group moves feed-forward weights (dense models) or routed experts (MoE models) from HBM to HBF (`TokenSim/hbfplus/weights.py`).
A roofline overlay on the latency backend adds the time of the slower reads to each step.
Two options, both off by default, make the weights share the HBF device with the KV tier.

- `derate: true` multiplies `read_bandwidth_bytes_per_s` by the GPU's `memory_efficiency` (0.8 for the B200 devices), which the overlay already applies to HBM.
  The same kernels read both memories, so both reach the same share of their peak rate.
- `share_stacks: true` places the weights in the stacks that hold the KV tier (`TokenSim/hbfplus/shared_stacks.py`).
  The store reserves the worker's HBF-resident weight bytes on the tier's device (`offload.reserved_bytes`), so the KV tier holds that much less.
  Each step's weight reads occupy the tier's read lane from the start of the step's compute, for their time at the overlay's HBF rate.
  A KV read issued while they stream waits behind them, and the weight reads wait for KV input/output (I/O) already in the lane, which lengthens the step.
  The lane follows `media_queue` and `media_rw`, so under `media_rw: read_priority` a weight read also waits out the page program in service.
  A tier that books programs per plane reads the weights as one read striped over every plane.
  `share_stacks` needs the store's offload tier.

TokenSim blocks a step on its KV loads before the step computes, and the weights stream only while it computes.
The two streams therefore meet only when one is still in flight as the other starts, and a step's loads keep the stacks' full read rate.
Lowering the KV tier's read bandwidth by the weights' average demand would charge the same stack time twice, so the model books the weights in the lane instead.
TokenSim simulates a tensor-parallel group through rank 0, whose tier is its own GPU's stacks, so the reservation is one worker's weight bytes.

`offload.reserved_bytes` is also a store option on its own: bytes of each device held by other data.
The tier's capacity drops by that amount, its timing does not change, and its offload profile records `reserved_bytes`.
The experiments' `cluster_config` sets `derate: true` for every weights arm and `share_stacks: true` when the system's tier is HBF.
[docs/limitations.md](limitations.md#expert-and-ffn-weights-read-from-hbf) times one decode step of Qwen3-235B-A22B with these options and lists what the overlay does not model.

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
        "media_rw": "plane",
        "gc_mode": "drop",
        "gc_unit": "block",
        "gc_reserve_blocks": 2,
        "media_erase": true,
        "read_reclaim_threshold": 1000000.0,
        "offload": {
            "backend": "tokensim_hbf:HBFBackend",
            "name": "hbf",
            "config": {
                "preset": "hbfsim_mbzuai",
                "stacks": 4,
                "command_credits": 1024
            }
        }
    }
}
```

`memory_capacity_blocks: 1` leaves a one-block host-memory tier, as in the paper's configurations, so KV moves between the GPU and flash.
The DRAM experiment replaces it with `global_segment_size_gb`, rank 0's share of a node's host-DRAM pool ([experiments/README.md](../experiments/README.md#coverage-experiments)).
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
- `hbfplus_write_path` holds `write_back_offered_blocks`, `write_back_skipped_cold_blocks`, `write_back_written_blocks`, `save_seconds_off_critical_path`, `write_buffer_wait_seconds`, `write_buffer_waits` and `async_write_peak_bytes`.
  `save_seconds_off_critical_path` counts the part of each asynchronous write that runs after its step continues.
- `hbfplus_request_latencies` holds per-request end-to-end latency (`e2e_s`), time to first token (TTFT, `ttft_s`) and mean time between tokens (TBT, `tbt_s`).
  Service-level objective (SLO) checks use these lists after the run (`experiments/summarize.py`).
- Each entry of `mooncake_offload_profiles` adds an `hbfplus` block with the tier's settings: eviction and admission policies, write budget, media queue and channels, `batch_io`, queue depth, `media_rw`, `gc_mode`, `gc_reserve`, `logical_capacity_blocks`, `segment_blocks`, `read_reclaim_threshold`, `offload_path`, `overlap_loads`, `media_erase`, `gc_unit`, `gc_reserve_blocks`, `erase_unit_groups` and `tier_planes`.
  With a write budget, the block also records `write_budget_capacity_bytes`, the capacity in bytes that the budget's refill rate is stated on.
- The device profile in each offload profile (`profile`) records `binding_bounds`: for reads and writes, the bound that sets the rate (`array`, `link`, `power` or `credits`) and each bound's rate in bytes per second.
- `latency_backends[...]["hbf_weights"]` records the bytes held in HBF per worker, the time they added, `effective_read_bandwidth_bytes_per_s`, `derate`, `share_stacks`, the bytes reserved on the KV tier (`kv_tier_reserved_bytes`) and the time weight reads waited for its read lane (`lane_wait_seconds`).

## MoE expert count

`TokenSim/operator_data/workload.py`: upstream's analytical MoE operator counts every token-expert pair as a distinct expert when pricing weight reads, `min(E_local, pairs)` (`--moe_expert_count pairs`, the default).
`--moe_expert_count expected` uses the expected number of distinct experts instead, `E_local (1 - (1 - k/E)^T)`.
At 16 tokens and top-8 of 128 experts, this lowers decode weight bytes by 35%.
Under skewed routing (`hot`, `zipf`, `empirical`), the latency backend instead passes each rank's expected count from per-expert probabilities, `sum(1 - (1 - k s_e / c_e)^T)` over the rank's experts, where `s_e` is the expert's routing share and `c_e` its replica count (`TokenSim/hbfplus/moe.py`, `active_experts`).
It passes the count to the analytical estimate only, so measured tables keep their lookups.
Routing shares are capped at `1/k`, since a token picks an expert at most once (`feasible_shares`), which also sets EPLB's load estimate.
Dense models are unaffected.
The experiments use `expected`.

## Validation

- `tests/test_hbfplus.py`, `tests/test_hbfplus_device.py`, `tests/test_hbfplus_flash.py` and `tests/test_hbfplus_writes.py` hold known answers for every policy, preset, bound, batched I/O, media queue, device-model option, write-path option, write buffer, weight placement and EPLB case.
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
The streams are two Zipf streams (alpha 0.8 and 1.0, 20,000 objects, 200,000 requests, seed 0) and the first 4,000 requests of Bailian traceA as KV block accesses (each prompt's 16-token block ids, prefix-chained as TokenSim keys), replayed into caches of unit-size objects.
Pass the same `--work <dir>` to every step when `lcs` runs on another system, such as Windows Subsystem for Linux (WSL).
`experiments/validation/` keeps the outputs.
The fork matches upstream TokenSim on all 108 compared result fields, for the dense model (`regression.txt`) and, with `--moe`, for Qwen3-235B-A22B with expert parallelism 8 (`regression_moe.txt`).
The B200 measured all-reduce ([operator-latency-model.md](operator-latency-model.md#b200-measured-all-reduce)) is opt-in: the regression's `hgx_b200_8x_xdr` topology and B200 device files keep upstream's values, so the defaults still reproduce upstream.
The experiments opt in through the `hgx_b200_8x_xdr_measured` topology.
One difference remains with every option at its default: a write of several blocks under one key that is refused for lack of space still evicts the victims it gathered, where upstream evicts none.
TokenSim's stores write one block per key, so a serving run never takes this path.
The eviction ports match libCacheSim 0.3.5 (`policies.csv`): LRU, FIFO and LFU exactly, ARC within 1.0 point of miss ratio, and S3-FIFO within 0.35 points on average.
ARC is a hybrid that follows the ARC paper's ghost-hit rule and vLLM's replacement test, so it differs from vLLM's `arc.py` by up to 2 points.
libCacheSim 0.3.5 implements the December 2024 revision of S3-FIFO, which moves new objects to the main queue once the small queue fills before the first eviction.
That rule causes the whole S3-FIFO gap, and a transliteration of the SOSP'23 `S3FIFO.c` that the port follows matches it within 0.02 points.
