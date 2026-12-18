"""Named hardware systems (one 8-GPU B200 node, TP8) and the TokenSim configs each cell gets.
Names put HBM first, per GPU: <h>H+<f>F (HBF on the package), <h>H+SSD<d>, <h>H+CXL<d> and <h>H+DRAM<t>T
(per node). 8H+4F adds 4 HBF stacks beyond the B200's 8 memory sites, isolating the tier from the loss of HBM.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace

# TokenSim simulates the TP group through rank 0, which holds 1/8 of each KV block: its tier is its own share
# (its GPU's HBF stacks, or 1/8 of a node SSD pool), and node write volume is 8x its own (summarize.py).
GPUS = 8  # one HGX B200 node, TP8
# Analytical cells price the all-reduce from the stock B200's measured vLLM custom all-reduce
# (docs/operator-latency-model.md); cells that read the measured tables keep upstream's node.
TOPOLOGY = "hgx_b200_8x_xdr_measured"
UPSTREAM_TOPOLOGY = "hgx_b200_8x_xdr"
HBM_DEVICE = {h: f"b200_sxm_{h}hbm" for h in (8, 7, 6, 5, 4, 3, 2)}

# The device model (docs/hbf-plus.md, "Device model"), as named pieces:
#   path     HBF over its package link, SSDs over the node's PCIe (not the
#            cross-node store path TokenSim and HBF Sucks? use for both)
#   overlap  a step's loads issue together; 32 outstanding I/Os per medium
#   rw       HBF pages stripe over planes and a read waits for every program
#            and erase booked on its planes (HBFSim, no program suspend);
#            SSD reads use their own lane (program suspend, DRAM buffer)
#   gc       HBF space is reclaimed one erase block per plane with HBFSim's
#            2-block-per-plane reserve, dropping live blocks
#   gc-copy  the same, copying live blocks instead (measured WAF)
#   erase    each HBF block is erased (2 ms) on its plane before its first
#            program, as HBFSim's page-zero auto-erase
#   reclaim  HBF read-disturb rewrites every 1e6 page reads of a block
#   credits  HBF commands in flight capped at 1,024 per channel (OCP MOCS,
#            HBF-EventLab), one 4 KiB page each
DEVICE_MODEL = frozenset({"path", "overlap", "rw", "gc", "erase", "reclaim", "credits"})
NO_DEVICE_MODEL = frozenset()


# hardware and storage assumptions for an experiment cell
@dataclass(frozen=True)
class System:
    name: str
    hbm_stacks: int  # per GPU
    tier: str  # "hbf", "ssd", "cxl" or "none"
    preset: str | None = None
    devices: float = 0  # per GPU, or per node when shared_pool
    shared_pool: bool = (
        False  # one pool for the node's GPUs (SSDs, HBF Sucks?'s HBF tier)
    )
    queue: bool = True  # media contention among the rank's overlapping I/O
    batch_io: bool = True  # a request's blocks form one I/O (deep-queue device)
    as_printed: bool = False  # HBF Sucks?'s convention: rank 0 gets the whole node tier
    device_id: str | None = None  # override the GPU device (HBF Sucks? reproduction)
    tier_overrides: dict = field(default_factory=dict)  # per-device values
    device: frozenset = DEVICE_MODEL  # which device-model pieces are on
    # Mooncake's host-memory tier in bytes per node; 0 keeps HBF Sucks?'s
    # one-block tier (kv_transfer_config).
    host_dram_bytes: int = 0

    @property
    def gpu_device(self) -> str:
        """The device file of the GPU: an explicit one or the B200 with this many HBM stacks."""
        return self.device_id or HBM_DEVICE[self.hbm_stacks]

    # apportion shared capacity and bandwidth across gpus
    @property
    def rank_devices(self) -> float:
        """Devices whose capacity and bandwidth the simulated rank sees."""
        if self.shared_pool and not self.as_printed:
            return self.devices / GPUS  # rank share of the node's capacity and rate
        # package stacks are rank-local and the reproduction uses the whole pool
        return self.devices


def _name(hbm: int, tier: str, devices: float) -> str:
    """The system name for ``hbm`` stacks and ``devices`` of a tier."""
    if tier == "hbf":
        return f"{hbm}H+{devices:g}F"
    if tier == "ssd":
        return f"{hbm}H+SSD{devices:g}"
    if tier == "cxl":
        return f"{hbm}H+CXL{devices:g}"
    return f"{hbm}H"


def _planes_for(preset: str, overrides: dict) -> dict:
    """Raise a preset's plane count so a sensitivity override changes only its knob.
    Planes sustain the program rate (planes x page / tPROG); faster arrays or slower programs need more of them.
    """
    from tokensim_hbf.presets import PRESETS

    base = PRESETS.get(preset, {})
    if not base.get("planes") or "planes" in overrides:
        return overrides
    rate = overrides.get(
        "seq_write_bandwidth_bytes_per_s", base["seq_write_bandwidth_bytes_per_s"]
    )
    tprog = overrides.get("write_latency_us", base["write_latency_us"]) * 1e-6
    needed = rate * tprog / (base.get("page_bytes") or 4096)
    if needed > 1.01 * base["planes"]:
        return {**overrides, "planes": int(-(-needed // 1))}
    return overrides


def hbf(hbm: int, stacks_per_gpu: float, preset="hbfsim_mbzuai", **overrides) -> System:
    """A system with ``stacks_per_gpu`` HBF stacks of ``preset`` beside ``hbm`` HBM stacks on each package."""
    overrides = _planes_for(preset, overrides)
    return System(
        name=_name(hbm, "hbf", stacks_per_gpu),
        hbm_stacks=hbm,
        tier="hbf",
        preset=preset,
        devices=stacks_per_gpu,
        tier_overrides=overrides,
    )


def ssd(hbm: int, drives_per_node: int, preset="kioxia_cm7v", **overrides) -> System:
    """A system with ``drives_per_node`` SSDs of ``preset`` shared by the node beside ``hbm`` HBM stacks per GPU."""
    return System(
        name=_name(hbm, "ssd", drives_per_node),
        hbm_stacks=hbm,
        tier="ssd",
        preset=preset,
        devices=drives_per_node,
        shared_pool=True,
        tier_overrides=overrides,
    )


def cxl(hbm: int, expanders_per_node: int, preset="cxl_dram") -> System:
    """CXL memory expanders shared by the node, reached over its PCIe as SSDs are."""
    return System(
        name=_name(hbm, "cxl", expanders_per_node),
        hbm_stacks=hbm,
        tier="cxl",
        preset=preset,
        devices=expanders_per_node,
        shared_pool=True,
    )


def dram(hbm: int, tib_per_node: float, below: System | None = None) -> System:
    """A host-DRAM tier of ``tib_per_node`` TiB per node, above ``below`` if given.
    Rank 0 holds its 1/GPUS share of the pool; without a flash tier the pool is the only store tier.
    """
    base = below or System(name="", hbm_stacks=hbm, tier="none")
    if base.hbm_stacks != hbm:
        raise ValueError(f"{below.name} has {base.hbm_stacks} HBM stacks, not {hbm}")
    suffix = "+" + below.name.split("+", 1)[1] if below else ""
    return replace(
        base,
        name=f"{hbm}H+DRAM{tib_per_node:g}T{suffix}",
        host_dram_bytes=int(tib_per_node * (1 << 40)),
    )


# The systems the default experiments use (HBFSim MBZUAI stacks, CM7-V SSDs).
DEFAULT = {
    s.name: s
    for s in (
        ssd(8, 4),  # baseline: full HBM, node SSD pool (HBF Sucks?'s SSD12)
        ssd(4, 4),  # control: half the HBM, same SSD pool (package change only)
        hbf(4, 4),  # HBF-2 organization: half the sites become HBF
        hbf(8, 4),  # media change only: full HBM plus HBF on extra sites
        hbf(2, 6),  # HBFSim's own 2hbm-6hbf organization
    )
}

# The other splits of the package's 8 memory sites between HBM and HBF, around
# HBF-2's 4H+4F and HBFSim's 2H+6F: how much HBM can a package give up for HBF
# and still beat the SSD baseline?
SPLITS = {s.name: s for s in (hbf(7, 1), hbf(6, 2), hbf(5, 3), hbf(3, 5))}

# Stronger SSD pools (16 drives per node, HBF Sucks?'s largest SSD48 tier) to
# check that an HBF win is not just a win over too few SSDs.
STRONG_SSD = {s.name: s for s in (ssd(8, 16), ssd(4, 16))}

# HBF Sucks? Table 3(c) as printed: HBF-2 (HBM3e at 4.0 TB/s, printed "96 GB", 96 GiB in its snapshot 0b8d751)
# with a node-shared 24 TB, 1.2 TB/s HBF tier, against SSD12 (4 CM7-V, 12 TB). Rank 0 sees the whole tier,
# every block pays its own I/O latency, and there is no media queue.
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

# The same two systems with each fix applied in turn: rank 0 sees its 1/8 share ("-rank"), a request's blocks
# form one I/O ("-batch"), each tier sits on its real access path ("-path"), the full device model and media
# queue ("-device").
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
        # DRAM serves reads and writes on the same channels, so a CXL
        # expander's reads queue behind its writes.
        options["media_rw"] = {"hbf": "plane", "cxl": "shared"}.get(
            system.tier, "split"
        )
    if flash and ("gc" in on or "gc-copy" in on):
        options["gc_mode"] = "copy" if "gc-copy" in on else "drop"
        options["gc_unit"] = "block"
        options["gc_reserve_blocks"] = 2  # hbf-gc-reserved-free-blocks-per-plane
    if flash and "erase" in on:
        options["media_erase"] = True
    if flash and "reclaim" in on:
        options["read_reclaim_threshold"] = 1e6
    return options


def device_tier_options(system: System) -> dict:
    """Flash-device options for the system's device-model pieces."""
    if system.tier == "hbf" and "credits" in system.device:
        # MOCS 1,024 per channel: HBF-EventLab, arXiv 2611.19861, Section 4.2.
        return {"command_credits": 1024}
    return {}


def kv_transfer_config(system: System, policy: dict) -> dict:
    """The Mooncake store JSON for a system and a policy dictionary."""
    extra = {
        "mode": "standalone-store",
        "protocol": "rdma",
        "global_segment_size_gb": 1,
        "local_buffer_size_gb": 1,
        # As in HBF Sucks?'s configurations: no host-DRAM tier, GPU then flash.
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
        options.update(device_tier_options(system))
        extra["media_queue"] = "shared" if system.queue else "none"
        extra["batch_io"] = system.batch_io
        extra.update(device_options(system))
        extra["offload"] = {
            "backend": "tokensim_hbf:HBFBackend",
            "name": system.tier,
            "config": options,
        }
    elif system.host_dram_bytes:
        # Host DRAM alone: a node-local pool behind the host link.
        extra.update(device_options(system))
    if system.host_dram_bytes:
        # The store's host-memory tier holds rank 0's share of the node pool
        # (MooncakeStore: global_segment_size in standalone-store mode).
        del extra["memory_capacity_blocks"]
        extra["global_segment_size_gb"] = system.host_dram_bytes / GPUS / (1 << 30)
    extra.update(policy)
    # hbf-plus: an asynchronous write holds its bytes until the media write
    # completes, in the store client's staging buffer (local_buffer_size, 1
    # GiB per rank as in Mooncake's defaults). TokenSim/hbfplus/write_buffer.py.
    if extra.get("save_async"):
        extra.setdefault(
            "async_write_buffer_bytes", int(extra["local_buffer_size_gb"] * (1 << 30))
        )
    return {
        "kv_connector": "MooncakeStoreConnector",
        "kv_connector_extra_config": extra,
    }


def topology_for(extra_args: list[str]) -> str:
    """The node topology of a cell: the measured all-reduce for the analytical backend, upstream's otherwise.
    ``extra_args`` may switch backend (``--latency_backend X`` or ``=X``; the last one counts).
    """
    backend = "analytical"
    for index, arg in enumerate(extra_args):
        if arg == "--latency_backend" and index + 1 < len(extra_args):
            backend = extra_args[index + 1]
        elif arg.startswith("--latency_backend="):
            backend = arg.split("=", 1)[1]
    return TOPOLOGY if backend == "analytical" else UPSTREAM_TOPOLOGY


# map the package to simulator workers and topology
def cluster_config(
    system: System,
    *,
    model_is_moe: bool,
    hbf_weights: dict | None = None,
    topology: str = TOPOLOGY,
) -> dict:
    """TokenSim's cluster.json for ``system``: one TP8 group of GPUs on the chosen topology, weights in HBF if given."""
    group = {
        "role": "hybrid",
        "hardware": system.gpu_device,
        "num_workers": GPUS,
        "network": "netw1",
    }
    if hbf_weights:
        # hbf-plus: weights read at the derated rate, as HBM's, and share the
        # KV tier's stacks (TokenSim/hbfplus/shared_stacks.py).
        group["hbf_weights"] = {
            "derate": True,
            "share_stacks": system.tier == "hbf",
            **hbf_weights,
        }
    parallel = {
        "tensor_parallel_size": GPUS,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
    }
    if model_is_moe:
        parallel.update({"enable_expert_parallel": True, "expert_parallel_size": GPUS})
    return {
        "num_workers": GPUS,
        "topology": topology,
        "networks": {"netw1": "ethernet800Gb"},
        "parallel_config": parallel,
        "worker_groups": [group],
    }


def hbf_read_bandwidth_per_gpu(system: System) -> float:
    """Per-GPU HBF read rate in bytes/s: stacks x min(array, link, power)."""
    from tokensim_hbf.backend import HBFBackend

    config = HBFBackend(
        {
            "preset": system.preset,
            "stacks": system.devices,
            **system.tier_overrides,
            **device_tier_options(system),
        }
    ).config
    return config.seq_read_bandwidth_bytes_per_s


# Policies: what the store does with KV. "dropin" is TokenSim's (and the
# HBF Sucks?'s) behavior; the others change one or two knobs each.
POLICIES = {
    "dropin": {},  # step waits for prompt saves
    "async": {"save_async": True},  # background writes with bounded staging
    # require two flash offers before a block qualifies for a write
    "selective": {"save_async": True, "offload_admission_policy": "second_hit"},
    # defer the write until the GPU prefix cache evicts the block
    "writeback": {"save_async": True, "write_policy": "write_back"},
    "writeback-reuse": {
        "save_async": True,
        "write_policy": "write_back",
        "write_back_min_hits": 1,  # require a GPU cache hit before demotion
    },
    "off": {"admission_policy": "never"},  # no block saved or loaded (NOTIER)
}
