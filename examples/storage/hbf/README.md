# Optional HBF storage backend

This independently installable package implements high-bandwidth flash (HBF) media estimates through the public `TokenSim.storage` contracts.
Its parameter validation, default values and bandwidth curve are contained in `tokensim_hbf/`.
The TokenSim core has no dependency on this package.

Install the package from the repository root after installing TokenSim.

```bash
python -m pip install -e examples/storage/hbf
```

Select `tokensim_hbf:HBFBackend` in the connector's `offload.backend` field.
See the [HBF configuration guide](../../../docs/hbf.md) for runnable examples and the [storage plugin contract](../../../docs/storage-backends.md) for implementing another backend.

Capacity uses bytes, bandwidth uses bytes per second and fixed media latency uses microseconds.
Random 4 KiB bandwidth defaults to 80% of sequential bandwidth.
For automatic access patterns, effective bandwidth interpolates logarithmically between 4 KiB and 10 MiB and stays at the endpoint values outside that interval.
The default fixed read/write latencies are 12/120 microseconds.
These are simulation assumptions carried from the public HBF snapshot.

## Presets, stacks and the bandwidth bound

hbf-plus adds named devices to this plugin, and a configuration without them behaves as described above.

- `preset` selects one device from `tokensim_hbf/presets.py`, such as the HBFSim (MBZUAI) stack `hbfsim_mbzuai` or the Kioxia CM7-V SSD `kioxia_cm7v`.
  Each preset records its source.
- `stacks` sets the device count.
  Capacity and bandwidth scale with it, while latency and energy per bit do not.
  With a preset, every explicit option describes one device and overrides the preset's value.
- Each direction's bandwidth is the smallest of the array rate, the package link (`link_bandwidth_bytes_per_s`) and the rate the power budget sustains (`power_budget_w`, `thermal_cap`).
  The bound follows Eq. 2 of "HBF Sucks?" (arXiv 2608.11668).
  The run's offload profile records which bound binds as `binding_bounds`.

The [hbf-plus guide](../../../docs/hbf-plus.md) lists the presets and the store options that model the device.
