"""Turn every finished cell folder into one row of experiments/results/summary.csv (input of analyze.py).

    python experiments/summarize.py
    python experiments/summarize.py --only FIXED   # replace one experiment's rows
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/results"
SETTINGS = "settings"  # subfolder of a cell folder holding its inputs (read from the folder's top when absent)
# MLPerf Inference server limits for Llama-2-70B (mlcommons.org, Inference v4.0): a request meets
# the SLO with TTFT <= 2 s and mean time between tokens <= 0.2 s; a load is sustained when 95% of
# requests meet both.
SLO_TTFT_S = 2.0
SLO_TBT_S = 0.2
SLO_SHARE = 0.95
# Long-context limits (MLPerf Llama-3.1-405B server) for the public traces,
# whose prompts are 5 to 20 times longer than Bailian's.
SLO_LONG_TTFT_S = 6.0
SLO_LONG_TBT_S = 0.175
DWPD_RATING_YEARS = 5  # SSD DWPD ratings are stated over a 5-year warranty


def settings_file(folder: Path, name: str) -> Path:
    """A cell's input file, under settings/ or, when that is absent, at the folder's top."""
    path = folder / SETTINGS / name
    return path if path.exists() else folder / name


def pct(values, q):
    """The nearest-rank ``q``-th percentile of ``values`` (NaN when empty)."""
    if not values:
        return math.nan
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(q / 100 * len(ordered)) - 1))
    return ordered[index]


def flash_profile(result):
    """The first offload tier's profile in TokenSim's result ({} without a tier)."""
    profiles = result.get("mooncake_offload_profiles") or []
    return profiles[0] if profiles else {}


def dwpd_pe_cycles(dwpd_rating, capacity_bytes, rated_capacity_bytes=None):
    """P/E cycles of ``capacity_bytes`` that a 5-year DWPD rating allows: dwpd x 365 x 5 x rated / modeled.
    Without a rated capacity, the rating is stated on the modeled capacity.
    """
    cycles = dwpd_rating * 365 * DWPD_RATING_YEARS
    if rated_capacity_bytes is None:
        return cycles
    return cycles * rated_capacity_bytes / capacity_bytes


def rated_capacity_bytes(media):
    """Bytes the DWPD rating is stated on, for the devices the rank sees (None: the modeled capacity).
    A result without ``dwpd_capacity_bytes`` takes it from the preset, times ``stacks``.
    """
    rated = media.get("dwpd_capacity_bytes")
    if rated is None and media.get("preset"):
        try:
            from tokensim_hbf.presets import PRESETS
        except ImportError as error:
            raise ImportError(
                "summarizing results written before dwpd_capacity_bytes needs"
                " the HBF plugin (pip install -e examples/storage/hbf)"
            ) from error

        per_device = PRESETS.get(media["preset"], {}).get("dwpd_capacity_bytes")
        if per_device is not None:
            rated = per_device * (media.get("stacks") or 1)
    return rated


def wear_life_years(pe, capacity_bytes, bytes_per_day):
    """Years until ``bytes_per_day`` uses ``pe`` cycles of ``capacity_bytes``."""
    if not (pe and bytes_per_day):
        return math.inf
    return pe * capacity_bytes / (bytes_per_day * 365)


def latency_fields(cell, result) -> dict:
    """The cell's identity, request latencies, SLO shares, throughput and cache counters."""
    lat = result["hbfplus_request_latencies"]
    e2e, ttft, tbt = lat["e2e_s"], lat["ttft_s"], lat["tbt_s"]
    n = len(e2e)
    ok = [a <= SLO_TTFT_S and b <= SLO_TBT_S for a, b in zip(ttft, tbt)]
    ok_long = [a <= SLO_LONG_TTFT_S and b <= SLO_LONG_TBT_S for a, b in zip(ttft, tbt)]
    duration = result["duration"]
    return {
        "experiment": cell["experiment"],
        "cell": cell["id"],
        "model": cell["model"],
        "trace": cell["trace"],
        "window": cell["window"],
        "load": cell["load"],
        "system": cell["system"],
        "policy": cell["policy_name"],
        "label": cell.get("label") or "",
        "requests": n,
        "duration_s": duration,
        "unfinished": len(result.get("notdone") or []),
        "e2e_mean_s": statistics.fmean(e2e),
        "e2e_p50_s": pct(e2e, 50),
        "e2e_p99_s": pct(e2e, 99),
        "ttft_mean_s": statistics.fmean(ttft),
        "ttft_p50_s": pct(ttft, 50),
        "ttft_p99_s": pct(ttft, 99),
        "tbt_mean_s": statistics.fmean(tbt),
        "tbt_p99_s": pct(tbt, 99),
        "slo_pct": 100.0 * sum(ok) / n,
        "slo_long_pct": 100.0 * sum(ok_long) / n,
        "slo_ok": int(sum(ok) >= SLO_SHARE * n),
        "goodput_rps": sum(ok) / duration if duration else 0.0,
        "throughput_rps": result["output_qps"],
        "output_tok_ps": result["output_token_ps"],
        "gpu_prefix_hit_rate": result["prefix_cache_hit_rate"],
        "flash_hit_tokens": result["mooncake_disk_hit_tokens"],
        "dram_hit_tokens": result.get("mooncake_memory_hit_tokens", 0),  # host-memory tier hits
        "kv_capacity_tokens_per_gpu": result["kv_cache_capacity_tokens_per_dp_rank"],
        "save_wait_s": result["connector_save_wait_time"],
        "load_wait_s": result["connector_load_wait_time"],
        "preemptions": result["preemption_count"],
    }


def first_tier_of_first_store(stores: dict):
    """The first tier's counters in the first store of ``stores``, or None when either is empty."""
    first_store = next(iter(stores.values()), {})
    return next(iter(first_store.values()), None)


def rank_metrics(result):
    """The offload tier's counters for the simulated rank, or None without a tier."""
    store = result.get("storage_metrics") or {}
    return first_tier_of_first_store(store) if store else None


def pe_rating(cell, media, profile, capacity, share):
    """P/E cycles of the modeled capacity: the HBF preset's (100,000 for SLC), or an SSD's 5-year DWPD rating
    on its rated capacity (3.2 TB CM7-V) spread over the modeled one (3 TB a drive), giving the rated write budget.
    """
    pe = media.get("pe_cycles")
    dwpd_rating = media.get("dwpd_rating")
    if pe is None and dwpd_rating:
        # The rating's capacity in the node: the tier pools ``channels`` backends.
        channels = (profile.get("hbfplus") or {}).get("media_channels", 1)
        rated = rated_capacity_bytes(media)
        if rated is not None:
            rated *= channels * share
        pe = dwpd_pe_cycles(dwpd_rating, capacity, rated if capacity else None)
    return pe


def flash_fields(cell, result, metrics) -> dict:
    """Node-level flash traffic, wear life, power and store counters (rank 0's counters x GPUs).
    Physical writes = host writes x write amplification + reclaim copies + read-disturb rewrites.
    """
    duration = result["duration"]
    profile = flash_profile(result)
    media = profile.get("profile", profile)
    gpus = cell.get("gpus", 1)
    share = 1 if cell.get("as_printed") else gpus  # node devices per simulated rank's tier
    written = metrics["write_bytes"] * gpus
    read = metrics["read_bytes"] * gpus
    block_bytes = result["kv_cache_bytes_per_token_per_rank"] * (
        result.get("kv_cache_block_size") or 16
    )
    capacity = profile.get("capacity_blocks", 0) * block_bytes * share
    wa = media.get("write_amplification") or 1.0
    copied = metrics.get("gc_copied_blocks", 0) * block_bytes * gpus
    reclaim = metrics.get("reclaim_write_bytes", 0.0) * gpus
    physical = written * wa + copied + reclaim
    per_day = physical / duration * 86_400 if duration else 0.0
    pe = pe_rating(cell, media, profile, capacity, share)
    channels = (profile.get("hbfplus") or {}).get("media_channels", 1)
    devices = (media.get("stacks") or 1) * channels * share
    return {
        "flash_kind": media.get("kind", "ssd"),
        "flash_write_bytes": written,
        "flash_read_bytes": read,
        "reads_per_write": read / written if written else math.nan,  # HBF Sucks?'s rho
        "write_read_ratio": written / read if read else math.nan,
        "flash_capacity_bytes": capacity,
        "flash_bytes_written_per_day": per_day,
        "dwpd": per_day / capacity if capacity else math.nan,
        "life_years": wear_life_years(pe, capacity, per_day),
        "pe_cycles": pe,
        "flash_power_w_per_device": power_per_device(
            media, read, physical, duration, devices
        ),
        "flash_devices": devices,
        "admission_rejected_blocks": metrics.get("admission_rejected_blocks", 0),
        "budget_denied_blocks": metrics.get("budget_denied_blocks", 0),
        "evicted_blocks": metrics.get("evicted_blocks", 0),
        "evicted_unread_blocks": metrics.get("evicted_unread_blocks", 0),
        "queue_wait_s": metrics.get("queue_wait_seconds", 0.0),
        "waf": physical / written if written else math.nan,
        "gc_copied_bytes": copied,
        "gc_dropped_blocks": metrics.get("gc_dropped_blocks", 0),
        "gc_segments": metrics.get("gc_segments", 0),
        "reclaim_write_bytes": reclaim,
        "read_bound": ((media.get("binding_bounds") or {}).get("read") or {}).get(
            "binding", ""
        ),
    }


def power_per_device(media, read, physical, duration, devices):
    """Average watts per flash device (stack): read and write energy at the preset's pJ/bit, plus idle."""
    if not (duration and media.get("read_energy_pj_per_bit")):
        return math.nan
    energy_j = 0.0
    if media.get("read_energy_pj_per_bit"):
        energy_j += read * 8 * media["read_energy_pj_per_bit"] * 1e-12
    if media.get("write_energy_pj_per_bit"):
        energy_j += physical * 8 * media["write_energy_pj_per_bit"] * 1e-12
    return energy_j / duration / devices + (media.get("idle_power_w") or 0.0)


def write_path_fields(result) -> dict:
    """Write-back blocks, save time off the critical path, and the async write buffer's waits."""
    write_path = result.get("hbfplus_write_path") or {}
    return {
        "write_back_written_blocks": write_path.get("write_back_written_blocks", 0),
        "save_s_off_critical_path": write_path.get(
            "save_seconds_off_critical_path", 0.0
        ),
        "write_buffer_wait_s": write_path.get("write_buffer_wait_seconds", 0.0),
        "async_write_peak_bytes": write_path.get("async_write_peak_bytes", 0),
    }


def weight_fields(result) -> dict:
    """Weights held in HBF: bytes per GPU, added step time, read bytes and read-lane waits."""
    fields = {}
    for backend in (result.get("latency_backends") or {}).values():
        if isinstance(backend, dict) and "hbf_weights" in backend:
            weights = backend["hbf_weights"]
            fields["hbf_weight_bytes_per_gpu"] = weights["hbf_resident_bytes_per_worker"]
            fields["hbf_weight_added_s"] = weights["added_seconds"]
            fields["hbf_weight_read_bytes_per_gpu"] = weights.get("read_bytes", 0.0)
            fields["hbf_weight_lane_wait_s"] = weights.get("lane_wait_seconds", 0.0)
    return fields


def moe_fields(result) -> dict:
    """Expert load imbalance: per expert, and the busiest GPU's routed load over the mean."""
    ranks = list((result.get("moe_per_rank_expert_load") or {}).values())
    mean_rank = statistics.fmean(ranks) if ranks else 0.0
    return {
        "moe_imbalance": result.get("moe_expert_load_imbalance_ratio", 0.0),
        "moe_rank_imbalance": max(ranks) / mean_rank if mean_rank else 0.0,
    }


def run_fields(folder, cell) -> dict:
    """Wall time of the run and the code version from cell.json.
    Both version fields are empty when cell.json records no version.
    """
    fields = {}
    status = folder / "status.json"
    if status.exists():
        fields["sim_wall_s"] = json.loads(status.read_text()).get("wall_s")
    version = cell.get("code_version") or {}
    fields["code_commit"] = version.get("commit")
    fields["code_dirty"] = version.get("dirty")
    return fields


# turn a finished simulation into paper metrics
def row_for(folder: Path) -> dict | None:
    """The summary row of one cell folder (either layout), or None before result.json exists."""
    result_path = folder / "result.json"
    # exclude unfinished cells from the summary
    if not result_path.exists():
        return None
    cell = json.loads(settings_file(folder, "cell.json").read_text())
    result = json.loads(result_path.read_text())
    # derive the latency and SLO fields used in the paper comparisons
    row = latency_fields(cell, result)
    # scale rank counters to node traffic for the flash endurance estimates
    metrics = rank_metrics(result)
    if metrics:
        row.update(flash_fields(cell, result, metrics))
    # attach write stalls, weight streaming, expert balance and run metadata
    row.update(write_path_fields(result))
    row.update(weight_fields(result))
    row.update(moe_fields(result))
    row.update(run_fields(folder, cell))
    return row


def merged_rows(out: Path, experiments: list[str]) -> list[dict]:
    """The existing summary's rows of every other experiment, unchanged, then these experiments' new rows.
    Lets a checkout holding only some cell folders add an experiment without rebuilding the rest.
    """
    if not out.exists():
        raise SystemExit(f"{out} does not exist; run summarize.py without --only")
    missing = [name for name in experiments if not (RESULTS / name).is_dir()]
    if missing:
        raise SystemExit(f"no cell folders for {missing} under {RESULTS}")
    with out.open(newline="") as f:
        kept = [r for r in csv.DictReader(f) if r["experiment"] not in experiments]
    fresh = [
        row
        for name in experiments
        for d in sorted((RESULTS / name).glob("*"))
        if d.is_dir() and (row := row_for(d))
    ]
    return kept + fresh


def write_summary(rows, out: Path) -> None:
    """Write ``rows`` to ``out``, swapping a finished file in so an interrupted run keeps the old one."""
    columns = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    partial = out.with_name(out.name + ".partial")
    with partial.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(partial, out)


def main(argv=None):
    """Rebuild summary.csv from every cell folder, or replace only the ``--only`` experiments' rows."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="EXPERIMENT",
        help=(
            "summarize only these experiments' cell folders and keep every "
            "other row of the existing summary.csv"
        ),
    )
    args = parser.parse_args(argv)
    out = RESULTS / "summary.csv"
    if args.only:
        rows = merged_rows(out, args.only)
    else:
        rows = [
            row
            for d in sorted(RESULTS.glob("*/*"))
            if d.is_dir() and (row := row_for(d))
        ]
    write_summary(rows, out)
    print(f"{len(rows)} cells -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
