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
python experiments/aws/launch.py up E1 E2 E3 E4 E5 E6 --machines 4   # or on AWS spot instances
python experiments/aws/launch.py status
python experiments/aws/launch.py pull
python experiments/summarize.py && python experiments/analyze.py
```

`experiments/aws/setup.json` holds the account-specific ids (bucket, key pair,
security group, instance profile, AMI); copy `setup.example.json`. Each cell
took 2 to 40 minutes of one core; the full matrix is about 150 core-hours.

## The experiments

| name | question | cells |
|---|---|---|
| CAL, CALMOE | where each trace saturates (20-minute windows) | 56 |
| E1 | the paper's own HBF-2 vs SSD12 comparison, and its media-latency sweep | 56 |
| E2 | package organization with the HBFSim (MBZUAI) device | 120 |
| E2B | the same against a 16-drive SSD pool | 48 |
| E3 | KV write policies (async, second-hit, write-back, write-back with reuse) | 96 |
| E4 | flash eviction and admission when KV gets only part of the flash | 40 |
| E5 | device sensitivity (read and write bandwidth, latency) | 40 |
| E6 | MoE: EPLB placement and expert weights held in HBF | 48 |
| WINDOWS | the package comparison on five 20-minute windows, for intervals | 50 |

Conventions held in every cell: TokenSim's analytical latency model (the only
one that sees HBM bandwidth change), paged attention with 16-token blocks, at
most 256 running sequences and 8,192 batched tokens per step, open-loop
arrivals at the trace's timestamps divided by the load, TP8 on one 8-GPU B200
node (EP8 for the MoE model). A request meets the SLO when TTFT <= 2 s and mean
TBT <= 0.2 s; a load is sustained when 95% of requests meet it.

## Validation

```bash
python -m pytest -q tests                              # 77 tests, including tests/test_hbfplus.py
python experiments/validate_regression.py --upstream <TokenSim@ca65c0c> --upstream-python <python>
python experiments/validate_policies.py make && python experiments/validate_policies.py ours
python experiments/validate_policies.py lcs            # on Linux (WSL), needs `pip install libcachesim`
python experiments/validate_policies.py compare
```

`experiments/validation/` keeps the outputs: the fork matches upstream TokenSim
on all 108 result fields, and the eviction ports match libCacheSim 0.3.5 (LRU,
FIFO and LFU exactly, ARC within 1.0 point of miss ratio, S3-FIFO within 0.35
points on average).
