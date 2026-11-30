"""Named hardware systems for the experiments (one 8-GPU B200 node, TP8).

Naming rule, always HBM first and always per GPU:

    "<h>H+<f>F"      h HBM3e stacks and f HBF stacks on each GPU's package
    "<h>H+SSD<d>"    h HBM3e stacks per GPU and d SSDs shared by the node

A B200 package has 8 memory sites. "4H+4F" gives half of them to HBF;
"8H+4F" keeps all 8 HBM stacks and adds 4 HBF stacks on sites beyond the
B200's 8 (a hypothetical larger package), which isolates the flash tier from
the loss of HBM.

Units are explicit: capacities in bytes, bandwidths in bytes per second.
Per-stack values live in the presets (examples/storage/hbf/tokensim_hbf/
presets.py) and in data/devices/hbfplus/*.yaml (24 GiB, 1.0 TB/s per HBM3e
stack). This module only multiplies device counts.

One rank stands for the TP group. TokenSim simulates a tensor-parallel group
through its rank 0 (``LLMEngine._is_schedulable_worker``): only rank 0 runs
the scheduler and the KV connector, and the store holds rank 0's 1/8 shard
of each KV block. So the tier the simulated rank sees must be its own share:
its GPU's HBF stacks, or 1/8 of a node SSD pool. Node-level write volumes are
8x the simulated rank's (experiments/summarize.py). The paper's
configurations give rank 0 the whole node tier; ``as_printed`` keeps that
for the reproduction, and the ``-rank`` variants correct it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace

GPUS = 8  # one HGX B200 node, TP8
HBM_DEVICE = {8: "b200_sxm_8hbm", 4: "b200_sxm_4hbm", 2: "b200_sxm_2hbm"}

# The device model (docs/hbf-plus.md, "Device model"), as named pieces:
#   path     HBF over its package link, SSDs over the node's PCIe (not the
#            cross-node store path TokenSim and HBF Sucks? use for both)
#   overlap  a step's loads issue together; 32 outstanding I/Os per medium
#   rw       HBF reads wait out the page program in service (no suspend);
#            SSD reads use their own lane (program suspend, DRAM buffer)
#   gc       HBF space is reclaimed by erase unit, dropping live blocks
#   gc-copy  the same, copying live blocks instead (measured WAF)
#   reclaim  HBF read-disturb rewrites every 1e6 page reads of a block
DEVICE_MODEL = frozenset({"path", "overlap", "rw", "gc", "reclaim"})
NO_DEVICE_MODEL = frozenset()


@dataclass(frozen=True)
class System:
    name: str
    hbm_stacks: int  # per GPU
    tier: str  # "hbf", "ssd" or "none"
    preset: str | None = None
    devices: float = 0  # per GPU, or per node when shared_pool
    shared_pool: bool = (
        False  # one pool for the node's GPUs (SSDs, the paper's HBF tier)
    )
    queue: bool = True  # media contention among the rank's overlapping I/O
    batch_io: bool = True  # a request's blocks form one I/O (deep-queue device)
    as_printed: bool = False  # the paper's convention: rank 0 gets the whole node tier
    device_id: str | None = None  # override the GPU device (paper reproduction)
    tier_overrides: dict = field(default_factory=dict)  # per-device values
    device: frozenset = DEVICE_MODEL  # which device-model pieces are on

    @property
    def gpu_device(self) -> str:
        return self.device_id or HBM_DEVICE[self.hbm_stacks]

    @property
    def rank_devices(self) -> float:
        """Devices whose capacity and bandwidth the simulated rank sees."""
        if self.shared_pool and not self.as_printed:
            return self.devices / GPUS
        return self.devices


def _name(hbm: int, tier: str, devices: float) -> str:
    if tier == "hbf":
        return f"{hbm}H+{devices:g}F"
    if tier == "ssd":
        return f"{hbm}H+SSD{devices:g}"
    return f"{hbm}H"


def hbf(hbm: int, stacks_per_gpu: float, preset="hbfsim_mbzuai", **overrides) -> System:
    return System(
        name=_name(hbm, "hbf", stacks_per_gpu),
        hbm_stacks=hbm,
        tier="hbf",
        preset=preset,
        devices=stacks_per_gpu,
        tier_overrides=overrides,
    )


def ssd(hbm: int, drives_per_node: int, preset="kioxia_cm7v", **overrides) -> System:
    return System(
        name=_name(hbm, "ssd", drives_per_node),
        hbm_stacks=hbm,
        tier="ssd",
        preset=preset,
        devices=drives_per_node,
        shared_pool=True,
        tier_overrides=overrides,
    )


# The systems the default experiments use (HBFSim MBZUAI stacks, CM7-V SSDs).
DEFAULT = {
    s.name: s
    for s in (
        ssd(8, 4),  # baseline: full HBM, node SSD pool (the paper's SSD12)
        ssd(4, 4),  # control: half the HBM, same SSD pool (package change only)
        hbf(4, 4),  # HBF-2 organization: half the sites become HBF
        hbf(8, 4),  # media change only: full HBM plus HBF on extra sites
        hbf(2, 6),  # HBFSim's own 2hbm-6hbf organization
    )
}

# Stronger SSD pools (16 drives per node, the paper's largest SSD48 tier) to
# check that an HBF win is not just a win over too few SSDs.
STRONG_SSD = {s.name: s for s in (ssd(8, 16), ssd(4, 16))}

# The paper's own configurations (HBF Sucks? Table 3(c)) as printed: HBF-2 on
# B200 is 96 GB HBM3e at 4.0 TB/s per GPU with a 24 TB, 1.2 TB/s HBF tier
# shared by the node, against 4 CM7-V SSDs (12 TB). Rank 0 sees the whole
# tier, every block pays its own I/O latency, and there is no media queue.
PAPER = {
    "paper-SSD12": System(
        name="paper-SSD12",
        hbm_stacks=8,
        tier="ssd",
        preset="kioxia_cm7v",
        devices=4,
        shared_pool=True,
        queue=False,
        batch_io=False,
        as_printed=True,
        device=NO_DEVICE_MODEL,
    ),
    "paper-HBF2": System(
        name="paper-HBF2",
        hbm_stacks=4,
        tier="hbf",
        preset="hbf_sucks",
        devices=48,  # 48 stacks of 0.5 TB = 24 TB, 48 x 25 GB/s = 1.2 TB/s
        shared_pool=True,
        queue=False,
        batch_io=False,
        as_printed=True,
        device_id="b200_sxm_hbf2",  # 96 GiB at 4.0 TB/s, as b200_sxm_4hbm
        device=NO_DEVICE_MODEL,
    ),
}

# The same two systems with each fix applied in turn, one change per step:
# rank 0 sees its 1/8 share of the tier ("-rank"), a request's blocks form one
# I/O ("-batch"), each tier sits on its real access path ("-path"), and the
# rest of the device model is on ("-device", which also turns on the media
# queue).
PAPER_FIXED = {}
for _base in PAPER.values():
    _rank = replace(_base, name=f"{_base.name}-rank", as_printed=False)
    _batch = replace(_rank, name=f"{_base.name}-rank-batch", batch_io=True)
    _path = replace(
        _batch, name=f"{_base.name}-rank-batch-path", device=frozenset({"path"})
    )
    _device = replace(
        _path, name=f"{_base.name}-rank-batch-device", queue=True, device=DEVICE_MODEL
    )
    for _system in (_rank, _batch, _path, _device):
        PAPER_FIXED[_system.name] = _system


def device_options(system: System) -> dict:
    """Store options for the system's device-model pieces."""
    on = system.device
    flash = system.tier == "hbf"
    options = {}
    if "path" in on:
        options["offload_path"] = "package" if flash else "local"
    if "overlap" in on:
        options["overlap_loads"] = True
        options["media_queue_depth"] = 32
    if "rw" in on:
        options["media_rw"] = "read_priority" if flash else "split"
    if flash and ("gc" in on or "gc-copy" in on):
        options["gc_mode"] = "copy" if "gc-copy" in on else "drop"
    if flash and "reclaim" in on:
        options["read_reclaim_threshold"] = 1e6
    return options


def kv_transfer_config(system: System, policy: dict) -> dict:
    """The Mooncake store JSON for a system and a policy dictionary."""
    extra = {
        "mode": "standalone-store",
        "protocol": "rdma",
        "global_segment_size_gb": 1,
        "local_buffer_size_gb": 1,
        # As in the paper's configurations: no host-DRAM tier, GPU then flash.
        "memory_capacity_blocks": 1,
        "replica_num": 1,
        "admission_policy": "always",
        "eviction_policy": "lru",
        "load_async": False,
        "transfer_overlap": False,
    }
    if system.tier != "none":
        options = {"preset": system.preset, "stacks": system.rank_devices}
        options.update(copy.deepcopy(system.tier_overrides))
        extra["media_queue"] = "shared" if system.queue else "none"
        extra["batch_io"] = system.batch_io
        extra.update(device_options(system))
        extra["offload"] = {
            "backend": "tokensim_hbf:HBFBackend",
            "name": system.tier,
            "config": options,
        }
    extra.update(policy)
    return {
        "kv_connector": "MooncakeStoreConnector",
        "kv_connector_extra_config": extra,
    }


def cluster_config(
    system: System, *, model_is_moe: bool, hbf_weights: dict | None = None
) -> dict:
    group = {
        "role": "hybrid",
        "hardware": system.gpu_device,
        "num_workers": GPUS,
        "network": "netw1",
    }
    if hbf_weights:
        group["hbf_weights"] = hbf_weights
    parallel = {
        "tensor_parallel_size": GPUS,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
    }
    if model_is_moe:
        parallel.update({"enable_expert_parallel": True, "expert_parallel_size": GPUS})
    return {
        "num_workers": GPUS,
        "topology": "hgx_b200_8x_xdr",
        "networks": {"netw1": "ethernet800Gb"},
        "parallel_config": parallel,
        "worker_groups": [group],
    }


def hbf_read_bandwidth_per_gpu(system: System) -> float:
    """Per-GPU HBF read rate in bytes/s: stacks x min(array, link, power)."""
    from tokensim_hbf.backend import HBFBackend

    config = HBFBackend(
        {"preset": system.preset, "stacks": system.devices, **system.tier_overrides}
    ).config
    return config.seq_read_bandwidth_bytes_per_s


# Policies: what the store does with KV. "dropin" is TokenSim's (and the
# paper's) behavior; the others change one or two knobs each.
POLICIES = {
    "dropin": {},
    "async": {"save_async": True},
    "selective": {"save_async": True, "offload_admission_policy": "second_hit"},
    "writeback": {"save_async": True, "write_policy": "write_back"},
    "writeback-reuse": {
        "save_async": True,
        "write_policy": "write_back",
        "write_back_min_hits": 1,
    },
}
