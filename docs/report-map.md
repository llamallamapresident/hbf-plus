# Where the paper's changes live

The paper describes what hbf-plus changes in TokenSim and what the experiments found.
This page maps each change the paper names to the option that turns it on, the code that implements it, the tests that check it and the experiments that use it.
The last column links to the page that explains the change in full.

Every option defaults to upstream TokenSim's behavior, and `experiments/validation/validate_regression.py` checks that a dense and an MoE run with every option off match upstream on 105 of the 108 result fields; it skips wall-clock time and two fields holding checkout paths.
Changes inside existing TokenSim files carry an `hbf-plus` comment, which `git grep -n hbf-plus` lists.

## Flash device model

The paper's table of mechanisms lists these under the offload tier.

| Change | Option | Code | Tests | Details |
|---|---|---|---|---|
| Access path: HBF pays its package link, node SSDs sit behind the host's PCIe link | `offload_path`, `package_link_latency_us` | `TokenSim/mooncake/config.py` (options), `kv_transfer/connectors/block_store/paths.py` | `test_hbfplus_device.py` | [Access path](hbf-plus.md#access-path) |
| Overlapped I/O with up to 32 commands in flight | `overlap_loads`, `media_queue_depth` | `kv_transfer/connectors/block_store/core.py`, `saves.py` (overlapped loads), `TokenSim/mooncake/media_lanes.py` (`_book_lane`) | `test_hbfplus_device.py` | [Overlapped loads](hbf-plus.md#overlapped-loads-and-queue-depth) |
| Reads wait behind programs on their planes | `media_rw: plane` | `TokenSim/mooncake/media_lanes.py` (`_on_planes`), `flash_planes.py` | `test_hbfplus_flash.py` | [Planes](hbf-plus.md#planes) |
| Reclaim by erase unit and the 2 ms erase | `gc_mode`, `gc_unit`, `gc_reserve_blocks`, `media_erase` | `TokenSim/mooncake/flash_log.py`, `ssd.py` | `test_hbfplus_flash.py` | [Space reclaim](hbf-plus.md#space-reclaim) |
| Read reclaim after about 10^6 reads | `read_reclaim_threshold` | `TokenSim/mooncake/ssd.py` | `test_hbfplus_device.py` | [Read reclaim](hbf-plus.md#read-reclaim) |
| Command credits | `offload.config.command_credits` | `examples/storage/hbf/tokensim_hbf/backend.py` | `test_hbfplus_flash.py` | [Command credits](hbf-plus.md#command-credits) |
| Device presets, including HBFSim's default stack | `offload.config.preset`, `stacks` | `examples/storage/hbf/tokensim_hbf/presets.py` | `test_hbfplus.py` | [Devices and units](hbf-plus.md#devices-and-units) |

## KV store and write path

| Change | Option | Code | Tests | Details |
|---|---|---|---|---|
| Eviction orders LRU, FIFO, LFU, ARC and S3-FIFO | `offload_eviction_policy`, `eviction_policy` | `TokenSim/hbfplus/eviction.py` | `test_hbfplus.py` | [What can be swapped](hbf-plus.md#what-can-be-swapped) |
| Second-hit admission | `offload_admission_policy`, `offload_admission_threshold` | `TokenSim/hbfplus/admission.py` | `test_hbfplus.py` | [What can be swapped](hbf-plus.md#what-can-be-swapped) |
| What is written: at prefill, on GPU eviction, after reuse | `write_policy`, `write_back_min_hits` | `kv_transfer/connectors/block_store/core.py`, `block/kv_cache_manager.py` | `test_hbfplus_writes.py` | [Write path](hbf-plus.md#write-path) |
| Background writes and their 1 GiB buffer | `save_async`, `async_write_buffer_bytes` | `TokenSim/hbfplus/write_buffer.py`, `block_store/saves.py` | `test_hbfplus_writes.py` | [Asynchronous write buffer](hbf-plus.md#asynchronous-write-buffer) |
| Five-year SSD write budget | `write_budget_dwpd` | `TokenSim/hbfplus/admission.py` | `test_hbfplus.py` | [What can be swapped](hbf-plus.md#what-can-be-swapped) |
| Host DRAM and CXL tiers | `global_segment_size_gb`, preset `cxl_dram` | `experiments/systems.py` (`dram`, `cxl`) | `test_experiments_coverage.py` | [experiments/README.md](../experiments/README.md) |

## Corrections to TokenSim-HBF

| Correction | Option | Code | Tests | Details |
|---|---|---|---|---|
| Each rank gets its share of the flash tier, and write volumes scale back to the node | tier sizing | `experiments/systems.py` | `test_hbfplus.py` | [Tensor parallelism and tier sizing](hbf-plus.md#tensor-parallelism-and-tier-sizing) |
| A request's blocks form one I/O | `batch_io` | `TokenSim/mooncake/media_lanes.py` (`batch`, `_service`) | `test_hbfplus_device.py` | [Batched I/O](hbf-plus.md#batched-io) |
| Each tier travels its own link | `offload_path` | as the access path above | `test_hbfplus_device.py` | [Access path](hbf-plus.md#access-path) |

## Latency model

| Change | Option | Code | Tests | Details |
|---|---|---|---|---|
| All-reduce priced from vLLM's measured B200 kernel | topology `hgx_b200_8x_xdr_measured` | `TokenSim/comm/collectives.py`, `data/topologies/` | `test_measured_b200.py` | [B200 measured all-reduce](operator-latency-model.md#b200-measured-all-reduce) |
| Fixed step cost of production engines and of the best published techniques, and the attention-launch control | `--step_cost_profile practice`, `sota` or `ragged` | `TokenSim/hbfplus/step_cost.py`, `data/step_costs/` | `test_step_cost.py` | [Fixed per-step cost](step-cost.md) |
| One attention launch per phase, and one per prefix-hit chunk whatever its prefix | `ragged_attention: 1` in a step-cost profile | `TokenSim/hbfplus/step_cost.py` (`ragged_attention_saving_us`, `prefix_attention_launch_us`), `latency/operator_table/backend.py`, `queries.py` | `test_step_cost.py` | [Fixed per-step cost](step-cost.md#how-a-profile-changes-the-simulator) |
| Decode step broken into its parts, and the kernel optimization ladder | none, a script | `experiments/step_breakdown.py`, `kernel_ladder.py` | `test_step_breakdown.py`, `test_kernel_ladder.py` | [Fixed per-step cost](step-cost.md) |
| MoE weights held in HBF, with prefetch and a shared read lane | cluster worker group `hbf_weights` | `TokenSim/hbfplus/weights.py`, `shared_stacks.py` | `test_hbfplus.py`, `test_hbfplus_writes.py` | [Weights in HBF](hbf-plus.md#weights-in-hbf), [limitations](limitations.md) |
| Expert placement with EPLB, and measured or Zipf routing | `--expert_placement_strategy`, `--moe_routing_distribution` | `TokenSim/hbfplus/moe.py`, `deepseek_eplb.py`, `moe/routing.py` | `test_hbfplus.py` | [What can be swapped](hbf-plus.md#what-can-be-swapped) |
| Experts read per step counted as the distinct experts touched | `--moe_expert_count expected` | `TokenSim/operator_data/workload.py` | `test_hbfplus_moe.py` | [MoE expert count](hbf-plus.md#moe-expert-count) |

## Metrics and cost

| Change | Code | Tests | Details |
|---|---|---|---|
| SLO capacity, interpolated between simulated loads | `experiments/analysis/common.py` (`slo_capacity`) | `test_experiments_dram_cost.py` | [limitations](limitations.md) |
| Flash life on the drive's rated capacity | `experiments/summarize.py` | `test_experiments_endurance.py` | [Devices and units](hbf-plus.md#devices-and-units) |
| Cost per token and the HBF break-even price | `experiments/analysis/cost.py`, `prices.py` | `test_experiments_robust.py` | docstring of `prices.py` |
| Host DRAM priced in the server or bought at $40.89/GB | `experiments/analysis/cost.py` (`table_dram_cost`), `prices.py` | `test_experiments_dram_cost.py` | docstring of `prices.py` |
| Capacity under each step-cost profile | `experiments/analysis/step_cost.py` | `test_experiments_dram_cost.py` | [Fixed per-step cost](step-cost.md#request-level-runs) |
| The simulator against a real vLLM server on one L40S | `experiments/calibration/` | `test_calibration_*.py` | [calibration README](../experiments/calibration/README.md) |

## Experiments

`experiments/README.md` lists every experiment, its cells and its control.
The paper's results come from `experiments/results/summary.csv` through `experiments/analyze.py`, which writes the tables, Figure 1 and `experiments/tables/numbers.tex`.

### Where each paper number comes from

`experiments/tables/numbers.tex` holds every number the analysis computes, one `\newcommand` per macro.
Most numbers in the paper are those macros.
The paper typed the following numbers by hand; each comes from a table the analysis writes, so a change to `summary.csv` does not update them:

| Paper section | Typed number | Table and cells |
| --- | --- | --- |
| 1 (second finding), 3.3, 5 | halving HBM costs "14 to 16%" | `t_capacity.csv`: geometric mean over the four traces of 4H+4F over 8H+4F (14%) and 4H+SSD4 over 8H+SSD4 (16%, also `\PKGLOSS`) |
| 3.2 | SSD12 sustains "1.14 to 1.21 times" HBF-2's capacity | `t_paper_fix.csv`, `as printed` rows: the inverse of the SLO capacity ratio on traceA, coder and thinking (0.88, 0.86, 0.83) |
| 3.4 | WEKA's "46K-token prompts, against 0.9K to 5.7K for Bailian", "91% of their blocks repeat" | `t_trace_stats.csv`, columns `Input (K)` and `Repeated` |
| 3.4 | "4H+4F only 0.57" of the baseline's agent sessions | `t_closed_loop_compact.csv`, the 4H+4F row |
| 3.6 | a 3.5 GB/s program rate matters "4% on traceA" | `t_sensitivity.csv`, `wr3.5` against `base` under drop-in on traceA (13.33 and 12.80 s) |
| 3.7 | cost per token "−11.8%", "−9.1%", "+1.4%", "+58.7%" | `t_cost.csv`, column `Cost per token` |

The run counts and core-hours in Section 3.1 come from the paper's experiment list, not from a table; see [WALKTHROUGH.md](../WALKTHROUGH.md#paper-statements-this-repository-does-not-reproduce).
[WALKTHROUGH.md](../WALKTHROUGH.md) follows one number through these steps.
