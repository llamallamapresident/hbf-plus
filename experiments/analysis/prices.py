"""Price model: what one 8-GPU node costs per hour, and the HBF or DRAM price that breaks even.

Used by cost.py and package.py; every price is an ownership cost, amortized over five years or the flash's life.
"""

from __future__ import annotations

# SemiAnalysis AI Cloud TCO model, B200 at hyperscaler volume, 8 HBM3e stacks included
# (inferencex.semianalysis.com/chips/b200, accessed 2026-11-30).
GPU_HOUR_USD = 1.73
# AWS p6-b200.48xlarge on demand, us-east-1, effective 2026-11-01, per GPU. Renter's view only:
# against a rental rate, flash at component cost looks cheaper than it may be.
GPU_RENTAL_HOUR_USD = 113.9328 / 8
HBM3E_USD_PER_GB = 12.40  # Capital & Compute from DigiTimes contract prices, July 2026
SSD_USD_PER_GB = 22_600 / 30_000  # 30 TB enterprise TLC drive, VDURA index via StorageReview, Aug 2026
HBF_CENTRAL_USD_PER_GB = HBM3E_USD_PER_GB / 8  # our estimate: Sandisk's one eighth of HBM per bit
HBF_PRICE_SWEEP = (0.25, 0.5, 1.0, 1.55, 2.0, 3.0, 5.0)
DRAM_USD_PER_GB = 40.89  # Capital & Compute median new DDR5 RDIMM, December 11, 2026
DGX_HOST_DRAM_GB = 2e3  # a DGX B200's standard host memory (NVIDIA datasheet)
AMORTIZE_YEARS = 5.0
HOURS_PER_YEAR = 8_760.0
GPUS = 8
HBM_STACK_GB = 24 * 2**30 / 1e9  # 24 GiB per HBM3e stack
HBF_STACK_GB = 512 * 2**30 / 1e9  # 512 GiB per HBF stack (HBFSim MBZUAI)
SSD_DRIVE_GB = 3.2e3  # KIOXIA CM7-V 3.2 TB


def node_usd_per_hour(
    hbm_stacks: int,
    hbf_stacks_per_gpu: float,
    ssd_drives: int,
    hbf_usd_per_gb: float,
    flash_life_years: float = float("inf"),
    gpu_hour_usd: float = GPU_HOUR_USD,
    ssd_usd_per_gb: float = SSD_USD_PER_GB,
    hbm_usd_per_gb: float = HBM3E_USD_PER_GB,
) -> float:
    """Hourly cost of one node: GPU time, less the HBM a package gives up, plus its flash.

    Flash is amortized over five years or ``flash_life_years``, whichever is shorter.
    """
    life = min(AMORTIZE_YEARS, flash_life_years) * HOURS_PER_YEAR
    removed_hbm = (8 - hbm_stacks) * HBM_STACK_GB * hbm_usd_per_gb
    hbf = hbf_stacks_per_gpu * HBF_STACK_GB * hbf_usd_per_gb
    per_gpu = (
        gpu_hour_usd - removed_hbm / (AMORTIZE_YEARS * HOURS_PER_YEAR) + hbf / life
    )
    ssd = ssd_drives * SSD_DRIVE_GB * ssd_usd_per_gb / life
    return GPUS * per_gpu + ssd


def break_even_hbf_price(
    capacity_ratio: float,
    hbm_stacks: int,
    hbf_stacks_per_gpu: float,
    baseline_ssd_drives: int = 4,
    baseline_flash_life_years: float = float("inf"),
    flash_life_years: float = float("inf"),
    gpu_hour_usd: float = GPU_HOUR_USD,
    ssd_usd_per_gb: float = SSD_USD_PER_GB,
    hbm_usd_per_gb: float = HBM3E_USD_PER_GB,
) -> float:
    """HBF $/GB at which an HBF node costs the same per token as 8H+SSD baseline.

    In: the HBF node's capacity over the baseline's. Negative means no price breaks even.
    Both sides are ownership costs, as in the HBF cost study (arXiv 2611.11036, Eq. 1).
    """
    prices = {
        "gpu_hour_usd": gpu_hour_usd,
        "ssd_usd_per_gb": ssd_usd_per_gb,
        "hbm_usd_per_gb": hbm_usd_per_gb,
    }
    baseline = node_usd_per_hour(
        8,
        0,
        baseline_ssd_drives,
        0.0,
        flash_life_years=baseline_flash_life_years,
        **prices,
    )
    target = baseline * capacity_ratio  # the HBF node may cost this much per hour
    fixed = node_usd_per_hour(hbm_stacks, hbf_stacks_per_gpu, 0, 0.0, **prices)
    life = min(AMORTIZE_YEARS, flash_life_years) * HOURS_PER_YEAR
    per_dollar = GPUS * hbf_stacks_per_gpu * HBF_STACK_GB / life
    return (target - fixed) / per_dollar if per_dollar else float("nan")


def dram_node_usd_per_hour(dram_gb: float, dram_usd_per_gb: float) -> float:
    """Hourly cost of a full-HBM node with ``dram_gb`` of host DRAM as its KV tier.

    0 $/GB prices DRAM the server already holds; DRAM is amortized over five years.
    """
    dram = dram_gb * dram_usd_per_gb / (AMORTIZE_YEARS * HOURS_PER_YEAR)
    return node_usd_per_hour(8, 0, 0, 0.0) + dram


def break_even_dram_price(
    capacity_ratio: float, dram_gb: float, baseline_flash_life_years: float
) -> float:
    """DRAM $/GB at which the DRAM node costs the same per token as 8H+SSD4; negative means none."""
    baseline = node_usd_per_hour(
        8, 0, 4, 0.0, flash_life_years=baseline_flash_life_years
    )
    spare = baseline * capacity_ratio - dram_node_usd_per_hour(dram_gb, 0.0)
    return spare * AMORTIZE_YEARS * HOURS_PER_YEAR / dram_gb
