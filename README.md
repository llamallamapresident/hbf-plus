# hbf-plus: TokenSim for High-Bandwidth Flash studies

hbf-plus is a fork of [TokenSim](https://github.com/pku-lemonade/TokenSim)'s `hbf` branch for studying High-Bandwidth Flash (HBF) as a key/value (KV) cache and weight tier in large language model (LLM) serving.
It revisits "HBF Sucks?" (arXiv 2608.11668) with swappable cache policies, a device model drawn from the published HBF simulators, and public traces.
Each addition cites the code or paper it follows.
Every addition is an option whose default reproduces upstream TokenSim, for dense and mixture-of-experts (MoE) models alike ([docs/hbf-plus.md](docs/hbf-plus.md#validation)).

## Findings

The study replays the four Bailian traces of "HBF Sucks?" and four public traces on one 8-GPU B200 node.
System names count memory stacks per GPU, starting with high-bandwidth memory (HBM).
`4H+4F` has 4 HBM stacks and 4 HBF stacks on each GPU, and `8H+SSD4` has 8 HBM stacks per GPU and 4 solid-state drives (SSDs) per node.
A load is sustained when 95% of requests meet the service-level objective (SLO), and SLO capacity is the largest sustained load.

- Within the SLO, the paper's own HBF-2 system, which trades half of the HBM for HBF, has 1.22 times the mean latency of its SSD baseline on traceA.
  The paper reports about twice SSD12's latency even at its lowest loads.
  Its TokenSim snapshot gives 1.93 times on the same input because its whole-model roofline charges no fixed per-step cost.
  Adding a fixed 7.8 ms per step, close to the 7.2 ms of all-reduces and launches that `experiments/step_breakdown.py` gives for our fork, lowers the snapshot to 1.18 times, and removing that fixed part from our fork raises ours to 1.95 times.
  This snapshot comparison prices the all-reduce with upstream's formula.
  Every simulation in `summary.csv` prices it from the measured B200 all-reduce (`hgx_b200_8x_xdr_measured`), which cuts the fixed cost to about 3.2 ms per step at batch 1 and 4.5 ms at batch 64.
  With that price, halving HBM lengthens one decode step 1.28 to 1.38 times instead of 1.15 to 1.27 times (`experiments/step_breakdown.py`).
- The fixed step cost sets the HBF-2 penalty, so two step-cost profiles bracket it ([docs/step-cost.md](docs/step-cost.md)).
  With the kernels of today's fastest engine on a B200 (`practice`), halving HBM lengthens a batch-1 decode step 1.32 times.
  With a megakernel and a barrier-free all-reduce from recent research (`sota`), it lengthens the step 1.51 times.
  Measured engines take 1.3 to 1.5 times `practice`'s step on four GPUs, so `practice` likely overstates today's penalty, and no system has yet shown `sota` across GPUs.
  In the FIXED runs, HBF-2's mean latency on traceA becomes 1.32 and 1.50 times SSD12's, against 1.22 in the main runs, still below the paper's twofold slowdown.
  Under `practice` and `sota`, halving HBM costs 16% and 17% of capacity over traceA and traceB, against 13% in the main runs.
  The attention launch count below causes this rise.
- TokenSim charges an attention launch for each 128-token decode context bucket and scales a prefix-hit chunk's launch with its prefix, where engines launch one ragged kernel per layer.
  Both profiles count one launch, and the `ragged` control applies only that count to the main runs' model.
  It raises `8H+SSD4`'s capacity 1.62 times over traceA and traceB, and halving HBM then costs 18%, so the main runs' absolute capacities are conservative.
- The loss comes from the HBM that HBF displaces.
  Halving HBM with the same SSDs costs 16% of SLO capacity.
  Under the paper's blocking writes, HBF added beside full HBM (`8H+4F`) gains 13%, more than the 11% that 16 SSDs gain, because it absorbs the writes faster.
  A node with no offload tier (`NOTIER`) gains 13% too, so the gain is the SSD write wait that HBF removes.
  Holding the SSDs' writes to their five-year rating removes most of those write stalls, and `8H+4F` then leads `8H+SSD4` by 1%.
  With asynchronous writes, bounded by a 1 GiB buffer per GPU, `8H+4F` and `8H+SSD4` sustain the same load.
- Host DRAM in place of the SSDs (`8H+DRAM1T`) matches `8H+4F` under either write timing.
  Taken from the 2 TB a DGX B200 already holds, it cuts cost per token by 16% under blocking writes, against 12% for `8H+4F` at $1.55/GB.
  Bought at December 2026's $40.89/GB, it cuts cost per token by 9% and breaks even up to $102/GB.
  HBF's advantage is size and price per GB, which matter only once reused KV outgrows host memory.
- When agent sessions are replayed in closed loop, their KV outgrows the GPU cache and flash serves many reads.
  There `8H+4F` sustains 1.11 times the sessions of `8H+SSD4` with blocking writes and with asynchronous writes.
- Once flash input/output (I/O) is batched, media speed and the device model move latency by a few percent at most.
  Across the five HBF parameter sets of `experiments/scenarios.csv`, SLO capacity moves by 0.5% or less.
  Measured vLLM kernel latencies cut the full-HBM systems' capacity by 50 to 60% but keep their order.
- Second-hit admission and write-back with reuse cut flash writes by 54 to 98%.
  Single-level-cell (SLC) HBF then outlasts the SSD pool by an order of magnitude, while triple-level-cell (TLC) HBF lasts about a year on the median trace with every block written.
- On Mooncake's public traces, long prompts written through to SSDs block the step, and `4H+4F` sustains 23% more load than `8H+SSD4` on the conversation trace.
- Moving MoE experts to HBF pays off only with stacks as fast as HBM. With HBFSim stacks, moving all experts costs 11% of capacity.

![SLO capacity of each package relative to 8H+SSD4 on the four Bailian traces, drop-in policy](experiments/figures/f2_capacity.png)

![Flash writes of each write policy on 4H+4F relative to drop-in, at the low load](experiments/figures/f4_policies.png)

`python experiments/analyze.py` regenerates both figures and the numbers above from `experiments/results/summary.csv`, except the snapshot comparison in the first item, which comes from separate runs of the paper's TokenSim snapshot (`0b8d751`).
[experiments/README.md](experiments/README.md#figures-and-tables) lists the experiment behind each figure and table.

## Repository map

| Path | What is there |
|---|---|
| [`overleaf-short/main.pdf`](overleaf-short/main.pdf), [`overleaf/main.pdf`](overleaf/main.pdf) | The six-page report and the full report, compiled from the LaTeX sources beside them |
| [`docs/hbf-plus.md`](docs/hbf-plus.md) | Every option hbf-plus adds, its values, default and source, the device model and a runnable example |
| [`docs/limitations.md`](docs/limitations.md) | How a step waits for weights read from HBF, with a worked example, and what each reported metric can and cannot show |
| [`docs/step-cost.md`](docs/step-cost.md) | The fixed per-step cost: the `practice` and `sota` profiles, the `ragged` control, where each value comes from, and checks against measured engines |
| [`docs/report-map.md`](docs/report-map.md) | Each change the reports name, with its option, code, tests and experiments |
| [`data/step_costs/`](data/step_costs/) | The step-cost profiles and their sources |
| [`TokenSim/hbfplus/`](TokenSim/hbfplus/) | Eviction, admission, expert placement and weights-in-HBF modules, and the list of hooks in other TokenSim files |
| [`TokenSim/mooncake/ssd.py`](TokenSim/mooncake/ssd.py) | The flash tier: queues, reads behind programs, erase-unit reclaim, read reclaim |
| [`TokenSim/kv_transfer/connectors/block_store/`](TokenSim/kv_transfer/connectors/block_store/) | The KV write path: write-back, asynchronous saves and overlapped loads (`core.py`), access-path latency (`paths.py`) and transfer plans (`plans.py`) |
| [`examples/storage/hbf/tokensim_hbf/`](examples/storage/hbf/tokensim_hbf/) | HBF and SSD device presets and the bandwidth bound ([README](examples/storage/hbf/README.md)) |
| [`experiments/`](experiments/) | Systems, experiment matrix, runner, AWS launcher, analysis, figures and tables ([README](experiments/README.md)) |
| [`experiments/traces/`](experiments/traces/) | Bailian windows and converters for the public traces |
| [`experiments/validation/`](experiments/validation/) | Checks against upstream TokenSim and libCacheSim, and their outputs |
| [`tests/test_hbfplus.py`](tests/test_hbfplus.py), [`tests/test_hbfplus_device.py`](tests/test_hbfplus_device.py) | Known-answer tests for the hbf-plus mechanisms |
| [`references/`](references/) | Sources for every mechanism, parameter and dataset ([README](references/README.md)) |

## Quick start

```bash
python3.12 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
python -m pip install \
  -e '.[dev,eplb,experiments]' \
  -e examples/storage/hbf \
  --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest tests -q           # 287 tests, 24 skip without orjson, torch or matplotlib
```

The `eplb` extra installs PyTorch for the vendored DeepSeek EPLB placement, and the extra index supplies its CPU build.
Without it, the EPLB test is skipped and MoE cells with `--expert_placement_strategy eplb` fail.
The `experiments` extra adds plotting and the public-trace converters' dependencies.

The smoke test runs six cells, one per feature, on 400 requests of the Bailian traceA.
Download the traces and cut the windows as in [experiments/README.md](experiments/README.md#setup), then run it.

```bash
python experiments/run.py SMOKE
```

The Bailian traces are Git Large File Storage (LFS) objects, so the setup downloads them with curl instead of through the `dataset/qwen-bailian-usagetraces-anon` submodule, which pins the same commit.
To reproduce the study, run the experiments locally or on AWS spot instances, then run `python experiments/summarize.py` and `python experiments/analyze.py`.
[docs/hbf-plus.md](docs/hbf-plus.md#example) shows one system run directly with `tokensim`.

## Upstream TokenSim

The rest of this file is TokenSim's own documentation.

TokenSim is a deterministic discrete-event simulator for large language model (LLM) serving.
It estimates request latency and throughput using model dimensions, hardware descriptions and operator measurements.
The simulation includes batching, parallel execution, attention key/value (KV) caching and storage transfers.
It runs on a CPU without requiring the simulated accelerators or model weights.

The project paper is [TokenSim: Enabling Hardware and Software Exploration for Large Language Model Inference Systems](https://arxiv.org/abs/2503.08415).

### Features

- TokenSim supports static, dynamic and paged-attention batching.
  The paged scheduler follows vLLM V1 and shares a per-step token limit between prompt processing (prefill) and output token generation (decode).
  It can process prompts in chunks, pause requests when memory is insufficient and recompute their context when they resume.
- Requests can reuse cached prompt prefixes identified by recorded block hashes, including models with multiple cache groups and sliding-window layers.
- Tensor parallelism divides work within layers, pipeline parallelism divides layers into stages, data parallelism handles separate request batches, and expert parallelism distributes expert networks across workers.
  Workers can perform both prefill and decode or belong to separate pools, with synchronized data-parallel steps and routing that keeps conversations on a replica.
- Operator latency estimates use measured kernel tables, interpolation between measurements and bounded extrapolation beyond the measured range.
  The default fallback uses formulas for queries that tables cannot answer.
  Measured vLLM, TensorRT-LLM and SGLang tables ship for A100, H100, H200, L40S, RTX PRO 6000, B200, B300, GB200 and GB300, and vLLM tables for the Intel Arc Pro B60.
- Model configurations can select complete measured modules for compressed sparse attention, mixing residual streams through hyper-connections and fused mixture-of-experts (MoE) operations.
- Multi-token prediction proposes draft tokens for the model to verify, with a configured average number of accepted tokens per step.
- For MoE models, TokenSim models expert placement, token routing, communication between expert workers and the work assigned to each expert.
- KV data can move directly between workers, be offloaded to CPU memory or use a Mooncake store with memory, SSD and optional storage backend plugins.
  A separately installable high-bandwidth flash (HBF) plugin provides a storage example.
  Experimental HBF1/HBF2 GPU memory variants are independent device examples.
- Communication time follows the cluster's hierarchy of interconnects and combines fixed transfer latency with message size divided by effective bandwidth.
- Workloads include generated request lengths, JSON and JSONL traces, and AgentX coding-agent traces whose requests follow their recorded dependencies.

### Installation

Python 3.12 is recommended.
The following commands install upstream TokenSim from its own repository.
To install hbf-plus from this checkout, use the [quick start](#quick-start) above.

```bash
git clone https://github.com/pku-lemonade/TokenSim.git
cd TokenSim
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

### Quick start

The following command simulates 100 generated requests for Llama-7B on one A100 using formula-based latency estimates.

```bash
tokensim --latency_backend analytical \
  --request_count 100 \
  --results_path results/example
```

The following command runs Llama-3-70B on eight H100 GPUs with measured operator tables, paged attention and prompt processing in chunks.

```bash
tokensim --model data/models/llama-3-70b.yaml \
  --cluster data/clusters/8_h100/tp8.json \
  --batching paged-attn \
  --block_size 16 \
  --max_num_seqs 64 \
  --max_num_batched_tokens 8192 \
  --request_count 64 \
  --qps 4 \
  --verbose none \
  --results_path results/llama-3-70b
```

The following command replays requests with recorded lengths and hashes identifying their prompt prefixes.

```bash
tokensim --model data/models/llama-7b.yaml \
  --cluster data/clusters/1_a100/h1.json \
  --batching paged-attn \
  --block_size 16 \
  --workload_type qwen_jsonl \
  --dataset_path dataset/qwen_example.jsonl \
  --qps 50 \
  --verbose none \
  --results_path results/trace
```

`python benchmark.py` runs the same command line from a checkout.
Run `tokensim --help` for every option.

### Configuration

| Input | Location | Contents |
| --- | --- | --- |
| Model | `data/models/*.yaml`, `--model` | Layer geometry, dtypes, MoE and attention components, operator-module bindings |
| Devices | `data/devices/*.yaml` | Compute, memory and interconnect capabilities with source grades |
| Topologies | `data/topologies/*.yaml` | Link classes and chip/node/rack/cluster hierarchies |
| Cluster | `data/clusters/**/*.json`, `--cluster` | Worker roles, hardware, parallel layout, storage |
| Operator data | `data/operator_data/<device>/<backend>/` | Measured or analytical operator tables |
| KV transfer | `data/kv_transfer/*.json`, `--kv_transfer_config` | Connector and storage settings |
| Workload | CLI options or `--workload_config` | Arrival rate and distribution, lengths, SLO targets |

#### Workload

Request generation and latency targets are independent of the model.
A workload file can set them as shown below, and explicit CLI values take precedence.
Latency targets are also called service-level objectives (SLOs).

```json
{
  "qps": 10,
  "prefill_mean_len": 256,
  "decode_mean_len": 64,
  "first_token_latency": {
    "max": 10
  },
  "decode_token_latency": {
    "p99": 0.1
  }
}
```

Targets are optional and in seconds.
`first_token_latency` applies to the time to first token and `decode_token_latency` to each request's mean inter-token latency.
A `max` target sets a limit for every request.
`p50` sets a limit for the median latency, and `p99` sets a limit for the 99th percentile.

AgentX replays recorded coding-agent traces using their request lengths, prompt-prefix hashes and dependencies between the main agent and its subagents.
Set `--workload_type agentx_weka` to select AgentX replay.
Provide a trace file or directory with `--dataset_path`.
The `agentx` extra adds the tools for downloading and parsing AgentX traces.
Install the extra with `python -m pip install -e '.[agentx,dev]'`.
See the [AgentX guide](docs/agentx.md) for trace downloads, warmup and replay options.

Model, hardware and operator data are loaded from the checkout or installed package.
Select another data directory with `--data_root` or `TOKENSIM_DATA_ROOT`.

### Results

Results are written to `--results_path`, which defaults to `results/<model>/<cluster directory>/<cluster>`.

- `result_<qps>.json`, or `agentx_c<concurrency>.json` for AgentX, summarizes latency, throughput, paused requests, recomputation, prefix reuse, KV transfers, parallel communication and MoE loads.
  It records whether latency estimates come from measurements, interpolation, extrapolation or formulas.
  With latency targets, `slo` reports which targets were met and goodput for requests meeting every `max` target.
- `missing_shapes_<qps>.json` groups operator dimensions that tables could not answer, identifying what to measure in another profiling run.
- `failure.json` records diagnostics for runs stopped before normal completion or with an error, alongside saved partial results.
  `failed.txt` records the error message when the run fails.

### Documentation

The [`docs/`](docs/) directory contains detailed feature descriptions, configuration examples and explanations of result metrics.

| Guide | Features covered |
| --- | --- |
| [Operator latency model](docs/operator-latency-model.md) | Operator tables, interpolation and extrapolation, formula-based fallback, communication timing, calibration and result provenance |
| [Parallelism](docs/parallelism.md) | Worker roles, tensor/pipeline/data/expert parallelism, conversation routing, synchronized data-parallel steps and communication topology |
| [Mixture-of-experts](docs/moe.md) | Expert placement, token routing distributions and trace histograms, load imbalance, dispatch/combine communication and fused expert modules |
| [Prefix caching](docs/prefix-cache.md) | Prefix matching conditions, cache isolation, reuse of generated output and cache-hit metrics |
| [Mooncake storage](docs/mooncake.md) | Connectors, direct transfers, shared storage, uniform/grouped cache layouts, memory/disk tiers and transfer timing |
| [Storage backend plugins](docs/storage-backends.md) | Backend contracts, configuration, lazy loading, ownership and per-instance metrics |
| [HBF examples](docs/hbf.md) | Optional flash storage, independent GPU memory variants, byte units and migration from the HBF snapshot |
| [AgentX workloads](docs/agentx.md) | Trace downloads, request dependencies, warmup, concurrency, stopping and cancellation, replay logs and comparison with InferenceX measurements |
| [AIConfigurator data](docs/aiconfigurator.md) | Importing measured tables, rebuilding data packages, selecting operator-module scopes, data sources and latency units |
| [Data collection checklist](docs/data-collection-checklist.md) | Required measurements for each operator table, shape manifests, recording metadata and validation data |

The [collection scripts](scripts/collect/README.md) provide commands for measuring hardware.
The [hardware catalog](data/devices/README.md) and [source grades guide](TokenSim/hardware/README.md) describe device specifications and their evidence sources.

### Testing

```bash
python -m unittest discover \
  -s tests \
  -t .
```

Tests use small deterministic cases to check scheduling order, transfer and cache allocation accounting, request dependency timing, time limits, saved results and configuration validation.
See [CONTRIBUTING.md](CONTRIBUTING.md).

### Citation

If you use TokenSim in your research, cite the following paper.

```bibtex
@misc{wu2025tokensimenablinghardwaresoftware,
  title={TokenSim: Enabling Hardware and Software Exploration for Large Language Model Inference Systems},
  author={Feiyang Wu and Zhuohang Bian and Guoyang Duan and Tianle Xu and Junchi Wu and Teng Ma and Yongqiang Yao and Ruihao Gong and Youwei Zhuo},
  year={2025},
  eprint={2503.08415},
  archivePrefix={arXiv},
  primaryClass={cs.DC},
  url={https://arxiv.org/abs/2503.08415}
}
```

### License and acknowledgments

TokenSim is licensed under [Apache-2.0](LICENSE).
It builds on SimPy.
Measured kernel tables are imported from NVIDIA AIConfigurator, the AgentX trace parser adapts NVIDIA AIPerf, and the scheduler and KV-cache designs follow vLLM.
Attribution and retained licenses are in [NOTICE](NOTICE), `third_party/licenses` and the [operator-data notices](data/operator_data/LICENSES.md).
