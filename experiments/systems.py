"""Named hardware systems for the experiments (one 8-GPU B200 node, TP8).

Naming rule, always HBM first and always per GPU:

    "<h>H+<f>F"      h HBM3e stacks and f HBF stacks on each GPU's package
    "<h>H+SSD<d>"    h HBM3e stacks per GPU and d SSDs shared by the node

A B200 package has 8 memory sites. "4H+4F" gives half of them to HBF;
"8H+4F" keeps all 8 HBM stacks and adds 4 HBF stacks (HBF-3-style extra
sites), which isolates the flash tier from the loss of HBM.

Units are explicit: capacities in bytes, bandwidths in bytes per second.
Per-stack values live in the presets (examples/storage/hbf/tokensim_hbf/
presets.py) and in data/devices/hbfplus/*.yaml (24 GiB, 1.0 TB/s per HBM3e
stack). This module only multiplies stack counts, so nothing here is a fixed
per-GPU constant.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

GPUS = 8  # one HGX B200 node, TP8
HBM_DEVICE = {8: "b200_sxm_8hbm", 4: "b200_sxm_4hbm", 2: "b200_sxm_2hbm"}
TIB = 1 << 40


@dataclass(frozen=True)
class System:
    name: str
    hbm_stacks: int  # per GPU
    tier: str  # "hbf", "ssd" or "none"
    preset: str | None = None
    devices: float = 0  # HBF stacks per GPU, or SSDs per node
    per_gpu_media: bool = False  # HBF: each GPU queues on its own stacks
    queue: bool = (
        True  # model media contention (False reproduces TokenSim/paper timing)
    )
    device_id: str | None = None  # override the GPU device (paper reproduction)
    tier_overrides: dict = field(default_factory=dict)  # explicit per-device values

    @property
    def gpu_device(self) -> str:
        return self.device_id or HBM_DEVICE[self.hbm_stacks]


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
        per_gpu_media=True,
        tier_overrides=overrides,
    )


def ssd(hbm: int, drives_per_node: int, preset="kioxia_cm7v", **overrides) -> System:
    return System(
        name=_name(hbm, "ssd", drives_per_node),
        hbm_stacks=hbm,
        tier="ssd",
        preset=preset,
        devices=drives_per_node,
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

# The paper's own configurations (HBF Sucks? Table 3(c)), reproduced as
# printed: HBF-2/B200 is 96 GB HBM3e at 4.0 TB/s per GPU with a 24 TB, 1.2
# TB/s HBF tier shared by the node; each TP rank sees the tier's full
# bandwidth and no media queue, as in the paper's TokenSim configuration.
PAPER = {
    "paper-SSD12": System(
        name="paper-SSD12",
        hbm_stacks=8,
        tier="ssd",
        preset="kioxia_cm7v",
        devices=4,
        queue=False,
    ),
    "paper-HBF2": System(
        name="paper-HBF2",
        hbm_stacks=4,
        tier="hbf",
        preset="hbf_sucks",
        devices=48,  # 48 stacks of 0.5 TB = 24 TB, 48 x 25 GB/s = 1.2 TB/s
        queue=False,
        device_id="b200_sxm_hbf2",  # 96 GiB at 4.0 TB/s, as b200_sxm_4hbm
    ),
}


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
        options = {"preset": system.preset, "stacks": system.devices}
        options.update(copy.deepcopy(system.tier_overrides))
        if system.tier == "hbf" and system.per_gpu_media:
            # The backend is one GPU's stacks; the tier pools all GPUs' stacks.
            extra["media_queue"] = "per_rank" if system.queue else "none"
            if system.queue:
                extra["media_channels"] = GPUS
            else:
                options["stacks"] = system.devices * GPUS
        else:
            extra["media_queue"] = "shared" if system.queue else "none"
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
