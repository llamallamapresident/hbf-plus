"""Cost per token at a sustained load, and the HBF price that breaks even.

Every price carries its source and date. Memory and flash are amortized over
five years, or over the flash's wear-out life when that is shorter.

* GPU time: the all-in cost of owning a B200 at large hyperscaler volume,
  $1.73 per GPU-hour, from the SemiAnalysis AI Cloud TCO model (server capex,
  power, colocation and cost of capital) as its InferenceX B200 page quotes
  it (https://inferencex.semianalysis.com/chips/b200, accessed 2026-11-30).
  It includes the GPU's 8 HBM3e stacks. Every other price here is a
  component price, so both sides of the break-even are ownership costs, as
  in "When Is HBF Cost-Effective?" (arXiv 2611.11036, Eq. 1), which counts
  the break-even price in GPU-equivalents of purchase cost. The same page
  quotes $3.70 per GPU-hour at retail, which the sensitivity table uses.
* GPU rental, for the renter's view only: AWS p6-b200.48xlarge (8 x B200) on
  demand in us-east-1, $113.9328 per hour, AWS Pricing API, effective
  2026-11-01, so $14.2416 per GPU-hour. Pricing flash at component cost
  against a rental rate overstates what flash may cost.
* HBM3e: $12.40 per GB, the middle of $12.00-12.80 per GB that Capital &
  Compute derives from DigiTimes contract prices (July 2026).
* Enterprise TLC SSD: $22,600 for a 30 TB drive, so $0.753 per GB (VDURA Flash
  Volatility Index, August 2026, via StorageReview).
* HBF: no part is on sale and no price is published. The central value,
  $1.55 per GB, is this project's own estimate: the HBM3e price above
  divided by 8, after the ratio in Sandisk's HBF announcement (about
  one-eighth of HBM's cost per bit). The sweep runs $0.25-5.00 per GB.
* Server DRAM: $40.89 per GB, Capital & Compute's median retail price of new
  DDR5 registered ECC modules in stock (December 11, 2026). No contract price
  is published. A DGX B200 ships with 2 TB of host memory (NVIDIA DGX B200
  datasheet), which the GPU-hour cost already pays for, so a 1 TiB DRAM tier
  can also be priced at nothing extra. DRAM does not wear out, so it is
  amortized over five years.
"""

from __future__ import annotations

GPU_HOUR_USD = 1.73
GPU_RETAIL_HOUR_USD = 3.70
GPU_RENTAL_HOUR_USD = 113.9328 / 8
HBM3E_USD_PER_GB = 12.40
SSD_USD_PER_GB = 22_600 / 30_000
HBF_CENTRAL_USD_PER_GB = HBM3E_USD_PER_GB / 8  # this project's estimate
HBF_PRICE_SWEEP = (0.25, 0.5, 1.0, 1.55, 2.0, 3.0, 5.0)
DRAM_USD_PER_GB = 40.89
DGX_HOST_DRAM_GB = 2e3  # the DGX B200's standard 2 TB of host memory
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
    """Hourly cost of one 8-GPU node.

    Starts from the GPU's hourly cost (8 HBM stacks included), credits the
    HBM stacks a package gives up, and adds the flash tier's purchase price
    spread over its useful life. The price arguments default to the sourced
    values above, and the sensitivity table varies them.
    """
    life = min(AMORTIZE_YEARS, flash_life_years) * HOURS_PER_YEAR
    removed_hbm = (8 - hbm_stacks) * HBM_STACK_GB * hbm_usd_per_gb
    hbf = hbf_stacks_per_gpu * HBF_STACK_GB * hbf_usd_per_gb
    per_gpu = (
        gpu_hour_usd - removed_hbm / (AMORTIZE_YEARS * HOURS_PER_YEAR) + hbf / life
    )
    ssd = ssd_drives * SSD_DRIVE_GB * ssd_usd_per_gb / life
    return GPUS * per_gpu + ssd


def usd_per_million_tokens(
    node_usd_per_hour_value: float, tokens_per_s: float
) -> float:
    return node_usd_per_hour_value / (tokens_per_s * 3600) * 1e6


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
    """HBF price per GB at which an HBF node costs the same per token as the
    8H+SSD baseline, given the HBF node's sustained throughput over the
    baseline's (``capacity_ratio``). Both tiers are amortized as in
    ``node_usd_per_hour``. Negative means no price breaks even."""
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
    """Hourly cost of a full-HBM node whose KV tier is ``dram_gb`` of host DRAM
    in place of SSDs; 0 $/GB prices DRAM the server already holds."""
    dram = dram_gb * dram_usd_per_gb / (AMORTIZE_YEARS * HOURS_PER_YEAR)
    return node_usd_per_hour(8, 0, 0, 0.0) + dram


def break_even_dram_price(
    capacity_ratio: float, dram_gb: float, baseline_flash_life_years: float
) -> float:
    """DRAM price per GB at which the DRAM node costs the same per token as the
    8H+SSD4 baseline. Negative means no price breaks even."""
    baseline = node_usd_per_hour(
        8, 0, 4, 0.0, flash_life_years=baseline_flash_life_years
    )
    spare = baseline * capacity_ratio - dram_node_usd_per_hour(dram_gb, 0.0)
    return spare * AMORTIZE_YEARS * HOURS_PER_YEAR / dram_gb
