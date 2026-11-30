# Experiments

Everything here regenerates the study's numbers from the fork. Results go to
`experiments/results/` (ignored by git except `summary.csv`), figures to
`experiments/figures/` and tables to `experiments/tables/`.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[dev]' -e examples/storage/hbf matplotlib pandas psutil
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu   # EPLB only
mkdir -p dataset/bailian && for t in traceA traceB coder thinking; do
  curl -sSL -o dataset/bailian/qwen_${t}_blksz_16.jsonl \
    https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/5f7439c51ec248a0c585f7d90a41a6f57773b912/qwen_${t}_blksz_16.jsonl
done
python experiments/prepare_windows.py        # five 20-minute windows per trace
```

Trace checksums (sha256):

| file | sha256 |
|---|---|
| qwen_traceA_blksz_16.jsonl | 07cedc9ed8aff301994ac68ed4aede8123b7603673575eeba9dd677de663db17 |
| qwen_traceB_blksz_16.jsonl | 68e3f98e2d601d60d0abf4b89bc8a3654372abab7b1cde6373a13d0054379d59 |
| qwen_coder_blksz_16.jsonl | 3d74974cebb7bccb69b1ca6ea210a44d9a3033443c0271ed015327284dea1aff |
| qwen_thinking_blksz_16.jsonl | 41ac36d9d1b54d084eeb6b05e9d142ba9d02f8bf79cfc9fff418d8ab7cdee906 |

## Running

```bash
python experiments/run.py --list                  # experiments and how many cells are done
python experiments/run.py E2 --workers 12         # run locally (finished cells are skipped)
python experiments/aws/launch.py data            # upload converted public traces once
python experiments/aws/launch.py up E1 E2 E3 E4 E5 E6 --machines 4   # or on AWS spot instances
python experiments/aws/launch.py status
python experiments/aws/launch.py pull
python experiments/summarize.py && python experiments/analyze.py
```

`experiments/aws/setup.json` holds the account-specific ids (bucket, key pair,
security group, instance profile, AMI); copy `setup.example.json`. Each cell
took 2 to 40 minutes of one core; the full matrix is about 150 core-hours.

## The experiments

Results live under `experiments/results/` (v2, the device model). The v1 runs,
made before the device model existed, are summarized in
`experiments/results/summary_v1.csv`; every system then used TokenSim's
cross-node store path.

| name | question | cells |
|---|---|---|
| E1 | the paper's own HBF-2 vs SSD12 comparison as printed, and its media-latency sweep (unchanged from v1) | 72 |
| E1C | the same two systems with each correction in turn: rank share, batched I/O, access path, device model | 240 |
| E1M | the media-latency sweep on the corrected paper tier and on 4H+4F | 24 |
| E2 | package organization with the HBFSim (MBZUAI) device | 150 |
| E2B | the same against a 16-drive SSD pool | 60 |
| E3 | KV write policies (async, second-hit, write-back, write-back with reuse) | 96 |
| E4 | flash eviction and admission when KV gets only part of the flash, live blocks dropped or copied on erase-unit reclaim | 80 |
| E5 | device sensitivity (read and write bandwidth, latency) and whole stacks from other sources | 60 |
| E6 | MoE: EPLB placement and expert weights held in HBF | 48 |
| E6B | MoE weights in HBF with the 1 TB/s consensus stack | 18 |
| WINDOWS | the package comparison on five 20-minute windows, for intervals | 50 |
| EXTRA | coder loads above 0.8x for full-HBM and paper SSD systems | 24 |
| ABL | the device model added one piece at a time | 72 |
| BLOCK | traceA paged and shared in 128- and 512-token blocks (`traces/coarsen.py`) | 36 |
| CALX | where each public trace saturates | 40 |
| X1 | package organization on the public traces | 201 |
| X2 | write policies on the public traces | 96 |

`CAL`, `CALMOE` and `SUPP` are v1 calibration and supplement sets kept for
reference. Cells killed for memory at the end of a launch were rerun with
16 workers per machine.

Conventions held in every cell: TokenSim's analytical latency model (the only
one that sees HBM bandwidth change), paged attention with 16-token blocks
unless BLOCK says otherwise, at most 256 running sequences and 8,192 batched
tokens per step, open-loop arrivals at the trace's timestamps divided by the
load, TP8 on one 8-GPU B200 node (EP8 for the MoE model). Every system except
the as-printed paper systems runs the full device model (`systems.py`). A
request meets the SLO when TTFT <= 2 s and mean TBT <= 0.2 s; the public traces
use MLPerf's long-context limits, TTFT <= 6 s and TBT <= 0.175 s, and their
capacity is the largest load with 90% of requests in SLO, because their
attainment levels off below 95%. Elsewhere a load is sustained when 95% of
requests meet the SLO.

## Public traces

`experiments/traces/` converts public traces to TokenSim's JSONL with 16-token
hash ids under `dataset/external/` (git-ignored); each script's docstring gives
the source, revision, license and conversion rule. `cap_context.py` drops
requests above 128K tokens and `coarsen.py` builds the BLOCK traces.
`launch.py data` uploads the files the matrix uses.

```bash
python -I experiments/traces/mooncake.py                 # conversation, toolagent
python -I experiments/traces/freeinference_agentic.py    # busiest two hours
python -I experiments/traces/weka.py weka_062126         # busiest two hours
python experiments/traces/cap_context.py   dataset/external/freeinference_agentic/freeinference_agentic_20260706T10_2h_blksz_16.jsonl 131072
python experiments/traces/coarsen.py dataset/bailian/qwen_traceA_blksz_16.jsonl 128
python experiments/traces/coarsen.py dataset/bailian/qwen_traceA_blksz_16.jsonl 512
```

| trace | source | license |
|---|---|---|
| conversation, toolagent | Mooncake FAST'25 traces, github.com/kvcache-ai/Mooncake | Apache-2.0 |
| freeinference | FreeInference agentic trace, huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace | CC BY 4.0 |
| weka | SemiAnalysis cc-traces-weka-062126 | Apache-2.0 |

## Validation

```bash
python -m pytest -q tests                              # 78 tests, including tests/test_hbfplus.py
python experiments/validate_regression.py --upstream <TokenSim@ca65c0c> --upstream-python <python>
python experiments/validate_policies.py make && python experiments/validate_policies.py ours
python experiments/validate_policies.py lcs            # on Linux (WSL), needs `pip install libcachesim`
python experiments/validate_policies.py compare
```

`experiments/validation/` keeps the outputs: the fork matches upstream TokenSim
on all 108 result fields, and the eviction ports match libCacheSim 0.3.5 (LRU,
FIFO and LFU exactly, ARC within 1.0 point of miss ratio, S3-FIFO within 0.35
points on average).
