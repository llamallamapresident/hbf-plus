# Fixed per-step cost

A decode step reads the model's weights and the batch's KV cache from high-bandwidth memory (HBM), and that part of the step scales with HBM bandwidth.
The rest of the step is fixed.
It holds the launch, ramp and drain of every kernel, the synchronization between dependent operators, and the tensor-parallel all-reduces.
The fixed part decides how much halving HBM bandwidth slows a step, which is the change HBF Sucks?'s HBF-2 package makes.
With no fixed part a step at half bandwidth takes twice as long, and a large fixed part hides most of the difference.

This page describes the three latency models the paper compares, how hbf-plus implements them, where each value comes from, and how they were checked.
`python experiments/step_breakdown.py --profiles` prints the step times in the tables below, and `--ladder` prints the kernel fits and the kernel counts of the first two models.

## The latency models

| Model | Kernels | All-reduce | Batch-1 step, full HBM | Fixed part | Half-HBM step |
|---|---|---|---|---|---|
| TokenSim formula | 3 µs each, 834 per step | TokenSim's formula, 39 µs at 10 KB | 8.4 ms | 7.2 ms | 1.15 times |
| Our runs | 3 µs each, 834 per step | vLLM's measured custom all-reduce, 8.1 µs | 4.4 ms | 3.2 ms | 1.28 times |
| `practice` | measured production kernels, 577 per step | SGLang's measured custom all-reduce, 5.4 µs | 3.8 ms | 2.6 ms | 1.32 times |
| `sota` | one megakernel, about 2.6 µs per dependent stage | barrier-free all-reduce, 2.4 µs | 2.3 ms | 1.1 ms | 1.51 times |

The step is one Qwen3-32B decode step on one GPU of an 8-GPU B200 node with tensor parallelism across all eight (TP8), at batch 1 with 1,024 cached tokens.
The full package has 8 HBM stacks at 8 TB/s and the half package has 4 stacks at 4 TB/s.
The kernel count includes the 128 all-reduces, two per layer over 64 layers.
`practice`'s 577 are the 834 less the 257 norm and residual kernels that its fusion removes, four per layer and the final norm.
At batch 64 the half-HBM step takes 1.28 times as long under our runs, 1.29 times under `practice` and 1.39 times under `sota`.

"TokenSim formula" is upstream TokenSim on topology `hgx_b200_8x_xdr`, which our paper's comparison with the HBF Sucks? snapshot uses.
"Our runs" is the model of every analytical cell in `experiments/results/summary.csv`: topology `hgx_b200_8x_xdr_measured` with the device's AIConfigurator calibration.
`practice` and `sota` are step-cost profiles in `data/step_costs/`.

## How a profile changes the simulator

A profile is a YAML file in `data/step_costs/` with an `analytical` block, an optional `allreduce` block and the sources of its values.
`TokenSim/hbfplus/step_cost.py` loads and validates the files, and `HardwareContext.load` (`TokenSim/hardware/context.py`) keeps them by id.

A run selects a profile with `--step_cost_profile <id>` (`TokenSim/cli/hbfplus_arguments.py`).
The option sets `SimulationConfig.step_cost_profile` (`TokenSim/config/simulation.py`), which requires the analytical model, `--latency_backend analytical` or the fallback `analytical_only`, because measured tables already contain an engine's own kernels.
Only the GPU roofline model reads the profile's keys, so a device of another family, such as a Groq chip, refuses a profile.
`HardwareContext` reads the profile files the first time a run asks for one, so a broken profile cannot stop a run that uses none.
The run's `latency_backends` description in its result file names the profile.
Each worker then applies the profile before it builds its latency backend (`TokenSim/llm/engine/worker.py`).

* `StepCostProfile.apply_device` merges the `analytical` block into the device's analytical parameters.
* `StepCostProfile.apply_placement` replaces the topology's all-reduce pricing with the profile's `allreduce` block, which has the fields of a topology's `allreduce` block.

The GPU roofline model (`TokenSim/operator_data/analytical/gpu.py`) reads these profile keys, and falls back to `kernel_launch_us` and `memory_efficiency` when a key is absent.

| Key | Meaning |
|---|---|
| `gemm_launch_us` | Fixed time of one GEMM kernel |
| `attention_launch_us` | Fixed time of one attention kernel, prefill or decode |
| `elementwise_launch_us` | Fixed time of one elementwise kernel |
| `<operator>_launch_us` | Fixed time of one elementwise operator, such as `rmsnorm_launch_us`; 0 when fusion removes its kernel, whose bytes still count |
| `attention_memory_efficiency` | HBM efficiency of attention kernels |

The step composition (`StepComposition.tp_allreduce_seconds` in `TokenSim/latency/operator_table/composition.py`) reads three more keys for the tensor-parallel all-reduces of dense and MoE layers and of MTP draft steps.
It passes the adjustment to `ParallelCommunicator.estimate_tp_collective` (`TokenSim/parallel.py`), so the run's collective statistics record the time the step pays.

| Key | Meaning |
|---|---|
| `allreduce_saving_us` | Time each all-reduce saves, for kernels without barriers |
| `allreduce_floor_us` | Shortest time an all-reduce can take after the saving |
| `allreduce_exposed_fraction` | Share of each all-reduce that no computation hides |

The operator backend (`TokenSim/latency/operator_table/backend.py`) reads one more key.
TokenSim prices attention once for each prefill shape and once for each 128-token decode context bucket, and every one of these calls pays a kernel's fixed time.
A ragged decode batch spread over 40 buckets therefore pays 40 attention launches per layer.
With `ragged_attention: 1`, each phase pays one launch per layer, as one variable-length FlashInfer or FlashAttention kernel does, and every bucket still pays for its bytes.

The same key changes how a prefill chunk on a cached prefix pays its launch.
`TokenSim/latency/operator_table/queries.py` prices such a chunk as the attention latency without the prefix times the ratio of the two chunks' work, and that latency includes the launch.
A 512-token chunk on a 30,000-token prefix has a ratio of about 116, so it paid the launch about 116 times per layer.
With `ragged_attention: 1` the chunk pays the launch once and only the rest scales (`prefix_attention_launch_us` in `step_cost.py`).
Under `practice` that chunk's step drops from 100 to 15 ms, and the main runs' model charges it 37 ms.

Both profiles set the key, and the main runs do not, so the main runs charge more fixed time per step than either profile at high load and on long cached prefixes.
The `ragged` profile (`data/step_costs/ragged.yaml`) sets only this key on the main runs' model, so it measures what the accounting alone changes.

A run without a profile reads none of these keys, so the profiles change no other run's results.
`tests/test_step_cost.py` checks the loader, the fallbacks and every profile value by hand, and `experiments/rerun_sample.py` reruns committed cells, FIXED's profile cells among them, and compares their rows ([Rerunning a sample](../experiments/README.md#rerunning-a-sample)).

## `practice`: what production engines run today

`practice` describes the fastest production engine on a stock B200, vLLM, SGLang or TensorRT-LLM, with CUDA graphs and the fusions each enables by default.
Its kernel times come from the B200 operator tables in `data/operator_data/b200_sxm/`, which AIConfigurator measured with each engine under CUDA graphs.
A measured kernel therefore includes the launch, ramp and drain that remain once CUDA graphs remove the CPU's launch work.

| Value | Source |
|---|---|
| GEMM, 3.61 µs fixed and 0.8361 HBM efficiency | Least-squares fit of time = fixed + bytes / (7.7 TB/s × efficiency) over 6,210 fastest-engine GEMM rows of at least 8 MB (`experiments/ladder_tables.py`, printed by `step_breakdown.py --ladder`) |
| Attention, 11.60 µs fixed and 0.9709 HBM efficiency | The same fit over 85 decode-attention rows |
| RMSNorm and residual add, no kernel | vLLM fuses the all-reduce, the residual add and the RMSNorm into one FlashInfer or TensorRT-LLM kernel by default on Hopper and Blackwell with TP above 1 ([vLLM fusion passes](https://docs.vllm.ai/en/latest/design/fusions/)); TensorRT-LLM applies the same fusion in its minimum-latency configuration for Llama 4 ([NVIDIA, May 2025](https://developer.nvidia.com/blog/blackwell-breaks-the-1000-tps-user-barrier-with-metas-llama-4-maverick)) |
| RoPE and SwiGLU, one kernel each at 1.7077 µs | vLLM leaves QK-norm with RoPE off by default and SiLU-and-mul unfused; 1.7077 µs is the shortest kernel measured on the B200 |
| All-reduce, SGLang's measured custom all-reduce | 5.31 µs at 8 KiB and 5.62 µs at 16 KiB against vLLM's 8.07 and 8.22 µs; the fastest of the three engines' tables from 256 B to 16 KiB, and within 10% of the fastest from 256 B to 2 MiB |
| One attention kernel per phase | FlashInfer runs a ragged batch in one persistent kernel that CUDA graphs capture ([arXiv 2501.01005](https://arxiv.org/abs/2501.01005)), and vLLM's FlashAttention backend runs one variable-length kernel |

`practice` comes within 2% of the measured-kernel rung of the kernel ladder (`step_breakdown.py --ladder`, rung 5) at batch 1, 3.78 against 3.84 ms.
The rung keeps the two norm kernels that the all-reduce fusion removes.

The ladder (`experiments/kernel_ladder.py`) adds one production optimization per rung and prices the decode step on the full-HBM (8 TB/s) and half-HBM (4 TB/s) packages: 0 as upstream (`hgx_b200_8x_xdr`, analytical model); 1 the measured all-reduce (`hgx_b200_8x_xdr_measured`); 2 CUDA graphs (the 3 µs per-kernel launch becomes the shortest measured kernel); 3 production fusion (the kernels TensorRT-LLM launches per layer, each charged one floor); 4 the fastest of the measured vLLM, SGLang and TensorRT-LLM tables for GEMMs, attention and all-reduce; 5 rung 4 with the HBM efficiency the tables imply; 6 speed of light (bytes / peak HBM bandwidth, no fixed cost).
Rungs 0 and 1 are the backend's own step; the others reuse its operators and bytes.
A measured kernel's time on the stock B200 (7.7 TB/s) splits into its HBM time, bytes / (7.7 TB/s × e), and a fixed rest; on a package of bandwidth B it takes the same fixed rest plus bytes / (B × e).
Rung 4 uses the analytical model's e (0.8), rung 5 the fitted one; the elementwise kernels have no measured tables and keep the analytical bytes at their 0.7 efficiency.

Assumptions a reader should check:

- Fusion (rung 3) changes the kernel count only; every rung moves the bytes of the analytical model's operators, so fused kernels keep their inputs' and outputs' traffic.
- A measured attention row times both kernels TensorRT-LLM launches for it (the KV-cache write and the decode kernel); if it times only the decode kernel, rungs 4 and 5 miss one floor per layer.
- The half-HBM package exists in no table: rungs 4 and 5 scale only the HBM part of each measured kernel.

Two outside measurements bear on `practice`.
KernelSight-LM ([arXiv 2606.28565](https://arxiv.org/abs/2606.28565)) finds that AIConfigurator, calibrated on device with measured GEMM and attention tables, predicts vLLM's decode time per output token on GB200 within a 5% median error at TP up to 4.
The same paper finds the closed form that our runs apply to every kernel, bytes / (0.8 × bandwidth) + 3 µs, 29 to 64% off for single elementwise kernels.
flash-comm ([arXiv 2611.06634](https://arxiv.org/abs/2611.06634)) measures SGLang's custom all-reduce at 3.5 to 3.8 µs for 1 to 8 KB on 8 B300 GPUs, below the 5.3 µs of the B200 table.
If the B200 matched it, `practice` would pay about 0.2 ms less per batch-1 step.

## `sota`: the best published techniques combined

`sota` combines a megakernel, which runs the whole forward pass as one persistent kernel, with an all-reduce that needs no barriers.
No system has shown both together at TP8, so `sota` is an optimistic bound.

| Value | Source |
|---|---|
| Elementwise operators, no kernel | Megakernels fuse RMSNorm, RoPE, SiLU and the residual add into their matrix-vector instructions ([Hazy Research, May 2025](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)) |
| GEMM 1.805 µs and attention 5.80 µs fixed, half of `practice` | Against CUDA-graphed SGLang, a megakernel cuts the time above the weight-streaming floor by about half on a B200 (Hazy Research, Llama-3.2-1B at batch 1, about 1,495 against 975 forward passes per second, read from their Figure 1, over a floor of about 0.31 ms). On an H100, ForgeMegakernel raises the share of peak bandwidth used from SGLang's 36.5 to 78.9% to 50.5 to 85.9% ([arXiv 2609.12379](https://arxiv.org/abs/2609.12379)), which cuts the time above the floor by 29 to 61% per configuration. On an A100, MPK takes Qwen3-8B from 14.5 to 12.5 ms per token against a 10 ms floor, 44% less time above it ([arXiv 2512.22219](https://arxiv.org/abs/2512.22219)) |
| HBM efficiency 0.8361 and 0.9709 | Kept from `practice`, so the two profiles differ only in fixed costs |
| All-reduce saving 3.0 µs | Barrier-free one-shot all-reduces take 2.2 to 2.9 µs at 8 to 16 KB on 8 GB200 GPUs in two NVL72 trays, the fastest 2.2 to 2.3 µs ([arXiv 2607.16100](https://arxiv.org/abs/2607.16100), Figure 11); SiFAR measures 2.44 µs at TP8 and 8 KB and finds barriers take 3.15 of the 5.11 µs of the best production kernel ([arXiv 2607.08973](https://arxiv.org/abs/2607.08973)) |
| All-reduce floor 1.404 µs | The speed-of-light all-reduce on GB200 that arXiv 2607.16100 measures: two L2 round trips and one remote store |
| All-reduce exposed fraction 1 | Overlap hides little at small decode batches: TokenWeave turns it off below 1,000 tokens ([arXiv 2505.11329](https://arxiv.org/abs/2505.11329)), Flux shows no decode speedup on H800 ([arXiv 2406.06858](https://arxiv.org/abs/2406.06858)), and MonoMoE finds the tensor-parallel all-reduce stays on the critical path ([arXiv 2609.04244](https://arxiv.org/abs/2609.04244)). MPK's in-kernel overlap shortens a Qwen3-1.7B step at TP4 on H100 about 1.1 times, which this profile leaves out |

Per layer, `sota` charges 13.0 µs of kernel fixed time against 29.5 µs for `practice`, 56% less, close to the B200 megakernel's cut.
The remainder stands for the hand-off between dependent stages.
Hazy Research measures 250 µs of activation hand-offs in a B200 forward pass of about 100 dependent instructions, which we read as about 2.5 µs per instruction.
The 3.0 µs saving takes a batch-1 all-reduce from 5.41 to 2.41 µs and leaves an 84 MB prefill all-reduce almost unchanged.

Ladder Residual ([arXiv 2501.06589](https://arxiv.org/abs/2501.06589)) changes the model so that each layer reads a residual one step old, and its all-reduce can then overlap the next layer's computation.
At batch 1 and TP8 on a 70B model, it recovers 72 to 79% of the decode-latency gain that removing all communication would give (its Table 2), but it requires retraining, so neither profile includes it.

## Checks against measured engines

Event Tensor ([arXiv 2604.13327](https://arxiv.org/abs/2604.13327), Figure 14) measures the time per output token of Qwen3-32B at batch 1 on a stock B200, with 512 prompt tokens.
The table sets those measurements, read from the figure, beside `step_breakdown.py --profiles --tp 1` and `--tp 4` at 512 cached tokens.

| Tensor parallelism | SGLang | vLLM | Event Tensor megakernel | `practice` | `sota` |
|---|---|---|---|---|---|
| TP1 | 12.9 ms | 14.3 ms | 12.4 ms | 11.5 ms | 10.4 ms |
| TP4 | 6.5 ms | 7.3 ms | 6.85 ms | 4.9 ms | 3.5 ms |

The measured times include CPU work outside the GPU step, and the stock B200 reads at 7.7 TB/s instead of 8 TB/s.
At TP1, SGLang takes 9% longer than `practice` once `practice` reads at 7.7 TB/s (11.85 ms).
With one GPU there is no all-reduce to fuse the norms into, so `practice` undercharges TP1 by about 0.2 ms, and the gap is closer to 7%.
At TP4 the engines take 1.3 to 1.5 times `practice`'s step.
Event Tensor attributes that gap to exposed CPU scheduling and communication overhead, which is fixed time a step pays whatever its HBM bandwidth.
Production engines therefore pay at least the fixed cost `practice` charges, and `practice` likely overstates how much halving HBM slows today's engines.
At TP4 and batch 1 the megakernel runs 6% faster than vLLM (0.99 to 1.06 times across batch sizes) and trails SGLang, far from `sota`, so most of `sota` has not been shown on this model.

## Request-level runs

`experiments/matrix_fixed.py` defines the FIXED experiment.
It reruns the package controls (`8H+SSD4`, `4H+SSD4`, `4H+4F`, `8H+4F`) and host DRAM in place of the SSDs (`8H+DRAM1T`) under `practice`, `sota` and the `ragged` control, with drop-in and asynchronous saves on traceA and traceB.
It also reruns HBF Sucks?'s HBF-2 and SSD12 on traceA at the three loads both sustain in E1 (0.5, 1.0 and 1.25, `PAPER_LOADS`).
A cell's `label` in `summary.csv` names its profile.

```bash
python experiments/run.py FIXED --workers 8
python experiments/summarize.py --only FIXED
python experiments/analyze.py
```

A cell holds about 2.5 GB of memory, so a 32 GB machine runs at most 8 workers.
The 758 cells ran on four AWS instances instead (`launch.py up FIXED --machines 4 --workers 44`).
Each profile's loads sit 0.25 apart and reach past the capacity its steps should give, so one pass brackets every 95% SLO crossing.
`summarize.py --only FIXED` replaces only FIXED's rows and keeps every other row of `summary.csv` as it is, so a checkout that holds only some cell folders can add the experiment.
`experiments/analysis/step_cost.py` writes `t_step_cost` and the `STEP*`, `FIXED*`, `HALF*`, `CAPVSOURS*` and `*AB*` macros of `numbers.tex`.

### Results

Capacity changes are against `8H+SSD4` under the same model and drop-in writes, as a geometric mean over traceA and traceB.
HBF-2 / SSD12 is HBF-2's mean latency over SSD12's on traceA at loads that both sustain.
The last column is `8H+SSD4`'s own drop-in capacity over the main runs'.

| Model | `4H+SSD4` | `4H+4F` | `8H+4F` | `8H+DRAM1T` | HBF-2 / SSD12 | `8H+SSD4` capacity |
|---|---|---|---|---|---|---|
| Main runs | -13% | +4% | +19% | +20% | 1.22 | 1.00 |
| `ragged` | -18% | +3% | +32% | +26% | 1.24 | 1.62 |
| `practice` | -16% | +7% | +34% | +27% | 1.32 | 1.59 |
| `sota` | -17% | +6% | +34% | +26% | 1.50 | 1.71 |

* The fixed step cost moves the low-load latency ratio from 1.24 under `ragged` to 1.32 and 1.50, and all three stay below HBF Sucks?'s twofold slowdown.
* The fixed step cost barely moves capacity, because large batches near capacity spread it over many tokens.
  The loss from halving HBM is 16 to 18% under `ragged`, `practice` and `sota`.
* The attention launch count moves capacity.
  The main runs charge more launches, so `ragged` sustains about 1.6 times their load.
  It explains the whole rise in the loss from halving HBM, and the smaller fixed costs of `practice` and `sota` trim that loss by 1 to 2 points.
  The drop-in gains of `8H+4F` and host DRAM grow with it.
* With asynchronous writes, `8H+4F` stays within 2% of `8H+SSD4` under every model, and host DRAM falls 4 to 5% behind it under `ragged`, `practice` and `sota`.

## What the profiles leave out

* A fused all-reduce kernel's extra time for the norm is charged as the norm's bytes at elementwise efficiency, with no launch.
* Programmatic dependent launch, which lets a kernel start while the previous one drains, has no value of its own; `sota`'s megakernel covers the same gaps.
* CPU scheduling between steps is not charged in any model (`step_overhead_us` is 0). Production engines overlap much of it with the GPU step, but Event Tensor finds it exposed at TP4, so every model may undercharge the fixed time.
* The `sota` all-reduce saving comes from GB200 and H200 measurements and is assumed to carry over to B200.
* Only the analytical model changes; the measured-kernel arms of MEAS and MEASA keep their tables.
