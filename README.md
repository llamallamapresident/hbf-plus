# hbf-plus: TokenSim for High-Bandwidth Flash studies

hbf-plus is a fork of [TokenSim](https://github.com/pku-lemonade/TokenSim)'s `hbf` branch for studying High-Bandwidth Flash (HBF) as a key/value (KV) cache and weight tier in large language model (LLM) serving.
It revisits "HBF Sucks?" (arXiv 2608.11668) with swappable cache policies, a device model drawn from the published HBF simulators, and public traces.
Each addition cites the code or paper it follows.
Every addition is an option whose default reproduces upstream TokenSim, for dense and mixture-of-experts (MoE) models alike ([docs/hbf-plus.md](docs/hbf-plus.md#validation)).
The paper is "HBF Might Not Suck" ([paper/hbf-might-not-suck.pdf](paper/hbf-might-not-suck.pdf), as submitted); [WALKTHROUGH.md](WALKTHROUGH.md) explains how the simulator works and how each of its numbers is made.

## Repository layout

| Path | What is there |
|---|---|
| [`TokenSim/`](TokenSim/) | The simulator. hbf-plus's changes are in [`TokenSim/hbfplus/`](TokenSim/hbfplus/) (eviction, admission, expert placement, weights in HBF, step-cost profiles), [`TokenSim/mooncake/ssd.py`](TokenSim/mooncake/ssd.py) (the flash tier) and [`TokenSim/kv_transfer/connectors/block_store/`](TokenSim/kv_transfer/connectors/block_store/) (the KV write path) |
| [`examples/storage/hbf/`](examples/storage/hbf/) | The HBF storage plugin: HBF and SSD device presets and the bandwidth bound ([README](examples/storage/hbf/README.md)) |
| [`data/`](data/) | Models, devices, topologies, clusters, operator tables, KV-transfer configs and the step-cost profiles ([`data/step_costs/`](data/step_costs/)) |
| [`experiments/`](experiments/) | The experiment pipeline: systems, experiment matrix, runner, summary and analysis ([README](experiments/README.md)) |
| [`experiments/results/summary.csv`](experiments/results/summary.csv) | One row per simulated cell, the input of every table, figure and macro |
| [`experiments/tables/`](experiments/tables/), [`experiments/figures/`](experiments/figures/) | The analysis outputs, including `numbers.tex`, which holds every number the analysis computes as a macro |
| [`experiments/snapshot/`](experiments/snapshot/README.md) | HBF Sucks?'s own TokenSim snapshot rerun beside our fork |
| [`experiments/calibration/`](experiments/calibration/README.md) | The comparison of simulated with measured vLLM latency on L40S GPUs |
| [`experiments/validation/`](experiments/validation/) | Checks against upstream TokenSim and libCacheSim, and their outputs |
| [`docs/`](docs/) | [hbf-plus.md](docs/hbf-plus.md) (every option hbf-plus adds), [step-cost.md](docs/step-cost.md), [limitations.md](docs/limitations.md), [report-map.md](docs/report-map.md) and TokenSim's own guides |
| [`tests/`](tests/) | Known-answer tests; `test_hbfplus*.py` for the simulator changes and `test_experiments_*.py` for the pipeline |
| [`references/`](references/) | Sources for every mechanism, parameter and dataset ([README](references/README.md)) |

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
python -m pip install \
  -e '.[dev,eplb,experiments]' \
  -e examples/storage/hbf \
  --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest tests -q
```

The `eplb` extra installs PyTorch for the vendored DeepSeek EPLB placement, and the extra index supplies its CPU build.
Without it, the EPLB test is skipped and MoE cells with `--expert_placement_strategy eplb` fail.
The `experiments` extra adds plotting and the public-trace converters' dependencies.
Download the Bailian traces and cut the windows as in [experiments/README.md](experiments/README.md#setup); the public traces are converted as in [Public traces](experiments/README.md#public-traces).
[docs/hbf-plus.md](docs/hbf-plus.md#example) shows one system run directly with `tokensim`.

## Reproducing the results

The pipeline runs in three steps.
`experiments/run.py` simulates each cell (one system, write policy, model, trace and load) into its own folder under `experiments/results/`.
`experiments/summarize.py` turns every cell folder into a row of `summary.csv`.
`experiments/analyze.py` reads `summary.csv` and writes the tables, Figure 1 and `numbers.tex`.

```bash
python experiments/run.py --list                    # every experiment and its cell count
python experiments/run.py E2 E3C --workers 12       # simulate (skips finished cells)
python experiments/summarize.py                     # or --only E2 E3C to replace just those rows
python experiments/analyze.py                       # tables, Figure 1, numbers.tex
python experiments/rerun_sample.py --experiments WINDOWS E2 --n 1 --seed 2430   # rerun one cell and compare
python experiments/demo.py                          # about a minute: drop-in vs background writes live, checked by hand and against summary.csv
python experiments/demo.py --load 1.3               # the same at a load nobody stored; lands between the stored 1.0 and 1.5 rows
```

`analyze.py` alone rebuilds every table and macro from the committed `summary.csv` in a few seconds.
The committed cells took about 980 core-hours by their recorded wall times (`sim_wall_s`), so [experiments/README.md](experiments/README.md#running) describes sharding them on AWS spot instances.
The analysis groups the results by category, one module of `experiments/analysis/` each.

| Category | Experiments | Module | Outputs |
|---|---|---|---|
| Reproducing HBF Sucks? | E1, E1C, E1M | `reproduction.py` | `t_paper_fix`, `t_media_sweep` |
| Package comparison and SLO capacity | E2, E2B, E3C, E2S, E3CS, NOTIER, WINDOWS, EXTRA | `package.py` | `t_capacity`, `t_capacity_policies`, `t_splits`, Figure 1 (`f_ranges_capacity`) |
| Write policies and endurance | E3, E4, BUDGET | `writes.py` | `t_policies`, `t_endurance`, `t_endurance_compact`, `t_eviction`, `t_budget` |
| Host DRAM and cost per token | DRAM, with E2, E2B and E3C | `cost.py`, `prices.py` | `t_dram`, `t_cost`, `t_dram_cost` |
| Fixed per-step cost | FIXED | `step_cost.py` | `t_step_cost` (the paper's Table 3) |
| Robustness | E5, SCEN, MEAS, MEASA | `robustness.py` | `t_sensitivity`, `t_scenarios`, `t_measured`, `t_ranges` |
| Agents and public traces | AGX, CALX, X1 | `agents.py` | `t_closed_loop_long`, `t_closed_loop_compact`, `t_traces`, `t_trace_stats` |
| MoE weights in HBF | E6, E6B, E6F | `moe.py` | `t_moe`, `t_moe_long` |

Three results come from outside `summary.csv`.
The snapshot comparison reruns HBF Sucks?'s TokenSim snapshot (`0b8d751`) and our fork on the same input ([experiments/snapshot/](experiments/snapshot/README.md)).
The vLLM calibration replays a Bailian window against real vLLM servers and simulates the same requests ([experiments/calibration/](experiments/calibration/README.md)).
`t_step_cost`'s decode-step times come from `experiments/step_breakdown.py`, which `analyze.py` calls and which prints them on its own.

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
To install hbf-plus from this checkout, use the [setup](#setup) above.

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
