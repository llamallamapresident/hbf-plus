# The snapshot comparison

These scripts rerun the comparison in the report's Section 3.2: HBF-2 against SSD12 in the HBF Sucks? paper's own
TokenSim snapshot (commit `0b8d751`, in this repository's history) and in our fork, each with and without a fixed
per-step cost. Every cell replays the first 1,200 requests of traceA at 1 request a second. That is 20 minutes of
traffic. The report's runs used a 20-minute window of traceA that was not archived, so the ratios below differ from the
printed ones by 0.01 to 0.04.

## Run

Download traceA as in [experiments/README.md](../README.md#setup), install hbf-plus as in the quick start, then:

```bash
experiments/snapshot/setup.sh                        # extracts 0b8d751 and makes its Python 3.11 venv
python3 experiments/snapshot/run.py hbf2             # each cell about 15 s
python3 experiments/snapshot/run.py ssd12
python3 experiments/snapshot/run.py hbf2 --fixed_ms 7.8
python3 experiments/snapshot/run.py ssd12 --fixed_ms 7.8
python experiments/snapshot/fork.py                  # our fork, 4 cells, about 25 s
```

`run.py` writes `runs/<kv>_fixed<X>/timing.json` with the mean request latency. `--fixed_ms` adds that many
milliseconds to every decode step of the snapshot. `fork.py` runs `paper-HBF2` and `paper-SSD12` from
`experiments/systems.py` with the default latency model and with the `nofixed` step-cost profile
(`data/step_costs/nofixed.yaml`: no launch time and no all-reduce time), and prints each ratio.

## Results (Apple M4 Pro, Dec 16, 2026)

| Simulator | Fixed per-step cost | HBF-2 mean (s) | SSD12 mean (s) | HBF-2 / SSD12 | Report |
|---|---|---|---|---|---|
| Snapshot `0b8d751` | none (its roofline) | 1.3604 | 0.7167 | 1.898 | 1.93 |
| Snapshot `0b8d751` | 7.8 ms per decode step | 4.2864 | 3.6615 | 1.171 | 1.18 |
| hbf-plus | default (measured all-reduce, launches) | 2.4148 | 1.8898 | 1.278 | |
| hbf-plus | `nofixed` | 0.9719 | 0.5014 | 1.938 | 1.95 |

The simulators are deterministic, so a rerun prints the same digits. The spread comes from the workload instead:
`experiments/snapshot/windows.sh` reruns every cell on the first 1,200 requests of each of traceA's five 20-minute
windows (`experiments/traces/prepare_windows.py`), about 4 minutes.

| HBF-2 / SSD12 | w0 | w1 | w2 | w3 | w4 | Report |
|---|---|---|---|---|---|---|
| Snapshot, no fixed cost | 1.898 | 1.882 | 1.886 | 1.873 | 1.867 | 1.93 |
| Snapshot, 7.8 ms per decode step | 1.171 | 1.164 | 1.167 | 1.163 | 1.161 | 1.18 |
| hbf-plus, default | 1.278 | 1.275 | 1.276 | 1.277 | 1.272 | |
| hbf-plus, `nofixed` | 1.938 | 1.923 | 1.927 | 1.921 | 1.911 | 1.95 |

No window gives the report's numbers exactly; each is 0.01 to 0.06 lower, so the report's runs differed in some
input that was not recorded.
