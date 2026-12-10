"""Named per-device media presets for the storage plugin (hbf-plus).

Each preset describes ONE device (one HBF stack, one SSD, one CXL expander).
A configuration picks a preset and a device count (``stacks``); capacity and
bandwidth scale with the count, latency and per-bit energy do not. Explicit
keys in the configuration override preset values.

Units: bytes, bytes per second, microseconds, picojoules per bit, watts.
GB = 1e9 bytes and GiB = 2**30 bytes; capacities follow each source's unit.

Bandwidth per device is the smallest of three bounds, as HBF studies define
it (HBF Sucks? Eq. 2, the OCP spec's link grades, HBFSim's thermal model):
the NAND array rate (``seq_*_bandwidth_bytes_per_s`` here), the package link
(``link_bandwidth_bytes_per_s``) and the power budget (``power_budget_w``
with the per-bit energies). The backend takes the minimum; a run's offload
profile records which bound binds. ``channels`` is a stack's OCP channel
count (16 at speed grades 2 and 3, OCP v0.7.0 Tables 2 and 4), which the
optional command-credit bound needs.
"""

OCP_GRADE2_LINK = 1.536e12  # bytes/s per stack, OCP HBF v0.7.0 speed grade 2

GIB = 1 << 30
GB = 10**9
TB = 10**12

PRESETS = {
    # The experiments' default device (experiments/systems.py). HBFSim (MBZUAI)
    # "2hbm-6hbf" system, OCP HBF v0.7.0 grade 2.
    # https://github.com/FlashLabAE/HBFSim/blob/8ab183c/configs/systems/2hbm-6hbf.cfg
    # (arXiv 2610.23503). Per stack: 16 channels x 1 die x 16 planes x 2048
    # blocks x 256 pages x 4 KiB = 512 GiB; tR 4 us, tPROG 75 us.
    # Array rates: 256 planes x 4 KiB / 4 us = 262 GB/s read (HBFSim simulates
    # 261.6 GB/s), 256 x 4 KiB / 75 us = 14.0 GB/s program (HBFSim 14.0 GB/s).
    # Thermal: (85 C throttle - 45 C ambient) / 2.0 C/W = 20 W per stack;
    # 2 W static, 8 pJ/bit read, 150 pJ/bit program. Every read adds a 250 ns
    # ECC decode (hbf-ecc-decode-latency-ns) and a block erase takes 2 ms
    # (hbf-erase-ns). HBFSim fixes no P/E
    # rating; 100K (SLC) is the value most HBF papers assume (char-hbf
    # arXiv 2609.39131, FLINT arXiv 2608.25062, and others).
    "hbfsim_mbzuai": {
        "kind": "hbf",
        "capacity_bytes": 512 * GIB,
        "seq_read_bandwidth_bytes_per_s": 262 * GB,
        "seq_write_bandwidth_bytes_per_s": 14 * GB,
        "random_4k_read_bandwidth_bytes_per_s": 262 * GB,
        "random_4k_write_bandwidth_bytes_per_s": 14 * GB,
        "link_bandwidth_bytes_per_s": OCP_GRADE2_LINK,
        "read_latency_us": 4.0,
        "write_latency_us": 75.0,
        "pe_cycles": 100_000,
        "read_energy_pj_per_bit": 8.0,
        "write_energy_pj_per_bit": 150.0,
        "idle_power_w": 2.0,
        "power_budget_w": 20.0,
        "planes": 256,
        "pages_per_block": 256,
        "erase_latency_us": 2000.0,
        "channels": 16,
        "ecc_decode_latency_us": 0.25,
        "source": "HBFSim (MBZUAI) 2hbm-6hbf, github.com/FlashLabAE/HBFSim@8ab183c, arXiv 2610.23503",
    },
    # The field's consensus stack: the same geometry with 64 planes per die so
    # 4 us reads deliver about 1 TB/s, the per-stack rate H3, FLINT, SPLASH
    # and char-hbf assume (often set equal to an HBM3e stack). Programs use
    # the same 1,024 planes: 1024 x 4 KiB / 75 us = 55.9 GB/s, in line with
    # Kyung et al.'s write = read x tR / tPROG (IEEE CAL 25(1)). 80 W envelope.
    "consensus_1tbps": {
        "kind": "hbf",
        "capacity_bytes": 512 * GIB,
        "seq_read_bandwidth_bytes_per_s": 1 * TB,
        "seq_write_bandwidth_bytes_per_s": 55.9 * GB,
        "random_4k_read_bandwidth_bytes_per_s": 1 * TB,
        "random_4k_write_bandwidth_bytes_per_s": 55.9 * GB,
        "link_bandwidth_bytes_per_s": OCP_GRADE2_LINK,
        "read_latency_us": 4.0,
        "write_latency_us": 75.0,
        "pe_cycles": 100_000,
        "read_energy_pj_per_bit": 8.0,
        "write_energy_pj_per_bit": 150.0,
        "idle_power_w": 2.0,
        "power_budget_w": 80.0,
        "planes": 1024,
        "pages_per_block": 256,
        "erase_latency_us": 2000.0,
        "channels": 16,
        "source": "consensus of HBF papers: 1 TB/s per stack (H3, FLINT 2608.25062, SPLASH 2609.23816, char-hbf 2609.39131)",
    },
    # "Characterizing High Bandwidth Flash for LLM Serving", arXiv 2609.39131,
    # Table 1: 375 GB per stack, 1,000 GB/s read with 20 us startup, 8 GB/s
    # write with 250 us startup (SSD-derived), 6.8 / 10 pJ/bit read / program,
    # SLC 100K P/E. The paper gives no idle power.
    "char_hbf": {
        "kind": "hbf",
        "capacity_bytes": 375 * GB,
        "seq_read_bandwidth_bytes_per_s": 1000 * GB,
        "seq_write_bandwidth_bytes_per_s": 8 * GB,
        "random_4k_read_bandwidth_bytes_per_s": 1000 * GB,
        "random_4k_write_bandwidth_bytes_per_s": 8 * GB,
        "read_latency_us": 20.0,
        "write_latency_us": 250.0,
        "pe_cycles": 100_000,
        "read_energy_pj_per_bit": 6.8,
        "write_energy_pj_per_bit": 10.0,
        "idle_power_w": None,
        "power_budget_w": None,
        "erase_latency_us": 2000.0,  # HBFSim tBERS; the source gives none
        "source": "char-hbf, arXiv 2609.39131 Table 1",
    },
    # "HBF Sucks?", arXiv 2608.11668, Table 3(c) and Section 4: the HBF-2/B200
    # tier is 24 TB at 1.2 TB/s for 8 GPUs (48 stacks of 0.5 TB, so 25 GB/s
    # per stack, read = write), 12 us / 120 us media latency, TLC with a
    # five-year budget of 21.7 TB/day on 12 TB (about 3,300 P/E), and a
    # 3D-ICE thermal limit of 202.27 GB/s at 53.72 W per stack (33.2 pJ/bit).
    "hbf_sucks": {
        "kind": "hbf",
        "capacity_bytes": 512 * GIB,
        "seq_read_bandwidth_bytes_per_s": 25 * GB,
        "seq_write_bandwidth_bytes_per_s": 25 * GB,
        "random_4k_read_bandwidth_bytes_per_s": 25 * GB,
        "random_4k_write_bandwidth_bytes_per_s": 25 * GB,
        "read_latency_us": 12.0,
        "write_latency_us": 120.0,
        "pe_cycles": 3_300,
        "read_energy_pj_per_bit": 33.2,
        "write_energy_pj_per_bit": 33.2,
        "idle_power_w": 0.0,
        "power_budget_w": 53.72,
        "erase_latency_us": 2000.0,  # HBFSim tBERS; the source gives none
        "source": "HBF Sucks?, arXiv 2608.11668 Table 3(c), Sections 4.4 and 8",
    },
    # A slow stack: HBF-Sim (ECNU, arXiv 2609.29246), an Accel-Sim extension.
    # tR 15 us, tPROG 200 us, tBERS 2 ms; its simulated array delivers 139.3
    # GB/s of reads. Programs follow write = read x tR / tPROG (10.4 GB/s).
    # Capacity is the OCP cube size; energy and power as the HBFSim stack.
    "hbfsim_ecnu": {
        "kind": "hbf",
        "capacity_bytes": 512 * GIB,
        "seq_read_bandwidth_bytes_per_s": 139.3 * GB,
        "seq_write_bandwidth_bytes_per_s": 10.4 * GB,
        "random_4k_read_bandwidth_bytes_per_s": 139.3 * GB,
        "random_4k_write_bandwidth_bytes_per_s": 10.4 * GB,
        "link_bandwidth_bytes_per_s": OCP_GRADE2_LINK,
        "read_latency_us": 15.0,
        "write_latency_us": 200.0,
        "pe_cycles": 100_000,
        "read_energy_pj_per_bit": 8.0,
        "write_energy_pj_per_bit": 150.0,
        "idle_power_w": 2.0,
        "power_budget_w": 20.0,
        "erase_latency_us": 2000.0,
        "channels": 16,  # OCP speed grade 2
        "source": "HBF-Sim (ECNU), arXiv 2609.29246 Table 2 and Section 5",
    },
    # A fast stack: Sandisk's HBF fact sheet as used by Choi et al. (IEEE CAL
    # 25(2), read reclaim): 512 GB and 1.6 TB/s per stack, 3 us reads, writes
    # 30 times slower than reads. 1.6 TB/s exceeds OCP grade 2, so grade 3.
    # The source states no power, so the budget is the 104.4 W that the
    # stated read rate draws at 8 pJ/bit plus 2 W idle: the stack is never
    # power-bound below its datasheet rates. Write latency (75 us) is
    # HBFSim's tPROG, since the source gives only write = read / 30.
    "sandisk_1p6": {
        "kind": "hbf",
        "capacity_bytes": 512 * GB,
        "seq_read_bandwidth_bytes_per_s": 1600 * GB,
        "seq_write_bandwidth_bytes_per_s": 53.3 * GB,
        "random_4k_read_bandwidth_bytes_per_s": 1600 * GB,
        "random_4k_write_bandwidth_bytes_per_s": 53.3 * GB,
        "link_bandwidth_bytes_per_s": 2 * OCP_GRADE2_LINK,
        "read_latency_us": 3.0,
        "write_latency_us": 75.0,
        "pe_cycles": 100_000,
        "read_energy_pj_per_bit": 8.0,
        "write_energy_pj_per_bit": 150.0,
        "idle_power_w": 2.0,
        "power_budget_w": 104.4,
        "erase_latency_us": 2000.0,  # HBFSim tBERS; the source gives none
        "channels": 16,  # OCP speed grade 3
        "source": "Sandisk HBF fact sheet via Choi et al., IEEE CAL 2026 (doi 10.1109/LCA.2026.3742410)",
    },
    # KIOXIA CM7-V 3.2 TB (the SSD HBF Sucks? names): 14.0 / 6.75 GB/s
    # sequential, 3 DWPD; 3 TB modeled usable per drive as in the paper.
    # KIOXIA states the 3 DWPD over 5 years on the whole 3,200 GB drive
    # (decimal GB), and dwpd_capacity_bytes records that capacity for the
    # write budget (kioxia.com/en-jp/business/ssd/enterprise-ssd/cm7-v.html).
    # Latency: TokenSim's SSD defaults (100 us read, 200 us write).
    "kioxia_cm7v": {
        "kind": "ssd",
        "capacity_bytes": 3 * TB,
        "seq_read_bandwidth_bytes_per_s": 14 * GB,
        "seq_write_bandwidth_bytes_per_s": 6.75 * GB,
        "read_latency_us": 100.0,
        "write_latency_us": 200.0,
        "random_4k_read_bandwidth_bytes_per_s": 11 * GB,
        "random_4k_write_bandwidth_bytes_per_s": 2.4 * GB,
        "dwpd_rating": 3.0,
        "dwpd_capacity_bytes": 3.2 * TB,
        "read_energy_pj_per_bit": None,
        "write_energy_pj_per_bit": None,
        "idle_power_w": None,
        "power_budget_w": None,
        "source": "KIOXIA CM7-V datasheet (2024), as cited by HBF Sucks? Section 4.2",
    },
    # Micron 9550 MAX: 14 / 10 GB/s, 60 / 15 us typical, 3 DWPD (StorageReview).
    "micron_9550": {
        "kind": "ssd",
        "capacity_bytes": 6.4 * TB,
        "seq_read_bandwidth_bytes_per_s": 14 * GB,
        "seq_write_bandwidth_bytes_per_s": 10 * GB,
        "read_latency_us": 60.0,
        "write_latency_us": 15.0,
        "dwpd_rating": 3.0,
        "read_energy_pj_per_bit": None,
        "write_energy_pj_per_bit": None,
        "idle_power_w": None,
        "power_budget_w": None,
        "source": "Micron 9550 MAX product brief and StorageReview review",
    },
    # A DDR5 CXL memory expander, Liu et al. arXiv 2409.14317 Table 1:
    # 239 ns idle latency, 52 GB/s. DRAM has no practical wear limit.
    "cxl_dram": {
        "kind": "cxl",
        "capacity_bytes": 256 * GIB,
        "seq_read_bandwidth_bytes_per_s": 52 * GB,
        "seq_write_bandwidth_bytes_per_s": 52 * GB,
        "read_latency_us": 0.239,
        "write_latency_us": 0.239,
        "read_energy_pj_per_bit": None,
        "write_energy_pj_per_bit": None,
        "idle_power_w": None,
        "power_budget_w": None,
        "source": "Dissecting CXL Memory Performance at Scale, arXiv 2409.14317 Table 1",
    },
}

# Keys that scale with the device count.
SCALED_KEYS = (
    "capacity_bytes",
    "dwpd_capacity_bytes",
    "link_bandwidth_bytes_per_s",
    "seq_read_bandwidth_bytes_per_s",
    "seq_write_bandwidth_bytes_per_s",
    "random_4k_read_bandwidth_bytes_per_s",
    "random_4k_write_bandwidth_bytes_per_s",
)


def expand_preset(name: str, stacks: float) -> dict:
    """Return the preset's values for ``stacks`` devices."""
    if name not in PRESETS:
        raise ValueError(
            f"unknown media preset {name!r}; expected one of {sorted(PRESETS)}"
        )
    values = dict(PRESETS[name])
    for key in SCALED_KEYS:
        if values.get(key) is not None:
            values[key] = values[key] * stacks
    return values
