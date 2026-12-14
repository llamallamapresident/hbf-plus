"""Turn every finished cell into one row of experiments/results/summary.csv.

    python experiments/summarize.py
    python experiments/summarize.py --only FIXED   # replace one experiment's rows

Definitions (units in the column names):

* Latency: per-request end-to-end (e2e), time to first token (ttft) and mean
  time between tokens (tbt), from TokenSim's per-request records.
* SLO: a request meets the SLO when TTFT <= 2 s and TBT <= 0.2 s, the MLPerf
  Inference server limits for Llama-2-70B (mlcommons.org, Inference v4.0).
  ``slo_pct`` is the share of requests that meet both. A system "sustains" a
  load when at least 95% of requests meet every limit (``slo_ok``).
* Flash traffic: bytes the flash tier wrote and read (all GPUs).
  ``reads_per_write`` is read bytes over written bytes, HBF Sucks?'s rho.
* Endurance: written bytes per day scaled from the simulated duration, times
  the preset's write amplification, against the tier's capacity. ``life_years``
  is ``P/E x capacity / (bytes written per day x 365)``, and ``dwpd`` is drive
  writes per day of the modeled capacity (``flash_capacity_bytes``). HBF uses
  the preset's P/E rating (100,000 for SLC). An SSD's ``pe_cycles`` is its
  5-year DWPD rating, stated on the rated capacity (``dwpd_capacity_bytes``,
  3.2 TB for the CM7-V) and spread over the modeled capacity (3 TB per
  drive), so ``pe_cycles x flash_capacity_bytes`` is the rated write budget
  and every row has ``life_years = pe_cycles / (365 x dwpd)``.
* Energy: read and write bytes times the preset's pJ/bit, averaged over the
  simulated time, plus idle power, per stack.
* Code version: ``code_commit`` and ``code_dirty`` copy the ``code_version``
  that run.py records in cell.json (the git commit, and whether files other
  than results differed from it). Both are empty for cells run before run.py
  recorded it, so readers must accept an empty value.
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
SLO_TTFT_S = 2.0
SLO_TBT_S = 0.2
# Long-context limits (MLPerf Llama-3.1-405B server) for the public traces,
# whose prompts are 5 to 20 times longer than Bailian's.
SLO_LONG_TTFT_S = 6.0
SLO_LONG_TBT_S = 0.175
SLO_SHARE = 0.95
DWPD_RATING_YEARS = 5  # SSD DWPD ratings are stated over a 5-year warranty


def pct(values, q):
    if not values:
        return math.nan
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(q / 100 * len(ordered)) - 1))
    return ordered[index]


def flash_profile(result):
    profiles = result.get("mooncake_offload_profiles") or []
    return profiles[0] if profiles else {}


def dwpd_pe_cycles(dwpd_rating, capacity_bytes, rated_capacity_bytes=None):
    """P/E cycles of ``capacity_bytes`` that a 5-year DWPD rating allows.

    The rating allows ``dwpd_rating`` writes of ``rated_capacity_bytes`` a day
    for 5 years, dwpd x rated x 365 x 5 bytes. Spread over the modeled
    capacity, that is dwpd x 365 x 5 x rated / modeled cycles. Without a rated
    capacity, the rating is stated on the modeled capacity.
    """
    cycles = dwpd_rating * 365 * DWPD_RATING_YEARS
    if rated_capacity_bytes is None:
        return cycles
    return cycles * rated_capacity_bytes / capacity_bytes


def rated_capacity_bytes(media):
    """Bytes the DWPD rating is stated on, for the devices the rank sees.

    Results written before offload profiles carried ``dwpd_capacity_bytes``
    take it from the preset, scaled by ``stacks`` as the backend scales it.
    None means the rating is stated on the modeled capacity.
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


def row_for(cell_dir: Path) -> dict | None:
    result_path = cell_dir / "result.json"
    if not result_path.exists():
        return None
    cell = json.loads((cell_dir / "cell.json").read_text())
    result = json.loads(result_path.read_text())
    lat = result["hbfplus_request_latencies"]
    e2e, ttft, tbt = lat["e2e_s"], lat["ttft_s"], lat["tbt_s"]
    n = len(e2e)
    ok = [a <= SLO_TTFT_S and b <= SLO_TBT_S for a, b in zip(ttft, tbt)]
    ok_long = [a <= SLO_LONG_TTFT_S and b <= SLO_LONG_TBT_S for a, b in zip(ttft, tbt)]
    duration = result["duration"]
    row = {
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
        # Tokens loaded from the store's host-memory tier (the DRAM systems).
        "dram_hit_tokens": result.get("mooncake_memory_hit_tokens", 0),
        "kv_capacity_tokens_per_gpu": result["kv_cache_capacity_tokens_per_dp_rank"],
        "save_wait_s": result["connector_save_wait_time"],
        "load_wait_s": result["connector_load_wait_time"],
        "preemptions": result["preemption_count"],
    }
    store = result.get("storage_metrics") or {}
    metrics = (
        next(iter(next(iter(store.values()), {}).values()), None) if store else None
    )
    profile = flash_profile(result)
    media = profile.get("profile", profile)
    if metrics:
        # Only TP rank 0 runs the connector (systems.py), so every GPU wrote
        # what rank 0 wrote: node volume = GPUs x rank volume. A rank-scoped
        # tier holds 1/GPUs of the node's flash; an as-printed tier is the
        # node's whole tier already.
        gpus = cell.get("gpus", 1)
        written = metrics["write_bytes"] * gpus
        read = metrics["read_bytes"] * gpus
        block_bytes = result["kv_cache_bytes_per_token_per_rank"] * (
            result.get("kv_cache_block_size") or 16
        )
        capacity = (
            profile.get("capacity_blocks", 0)
            * block_bytes
            * (1 if cell.get("as_printed") else gpus)
        )
        # Physical writes: host writes times the preset's write amplification,
        # plus blocks the erase-unit reclaim copied and read-disturb rewrites.
        wa = media.get("write_amplification") or 1.0
        copied = metrics.get("gc_copied_blocks", 0) * block_bytes * gpus
        reclaim = metrics.get("reclaim_write_bytes", 0.0) * gpus
        physical = written * wa + copied + reclaim
        per_day = physical / duration * 86_400 if duration else 0.0
        stacks = media.get("stacks") or 1
        channels = (profile.get("hbfplus") or {}).get("media_channels", 1)
        pe = media.get("pe_cycles")
        dwpd_rating = media.get("dwpd_rating")
        if pe is None and dwpd_rating:
            # The rating's capacity in the node, scaled as ``capacity`` is:
            # the tier pools ``channels`` backends (TokenSim/mooncake/ssd.py).
            rated = rated_capacity_bytes(media)
            if rated is not None:
                rated *= channels * (1 if cell.get("as_printed") else gpus)
            pe = dwpd_pe_cycles(dwpd_rating, capacity, rated if capacity else None)
        energy_j = 0.0
        if media.get("read_energy_pj_per_bit"):
            energy_j += read * 8 * media["read_energy_pj_per_bit"] * 1e-12
        if media.get("write_energy_pj_per_bit"):
            energy_j += physical * 8 * media["write_energy_pj_per_bit"] * 1e-12
        # Devices in the node: the rank's share times the GPUs, or the whole
        # as-printed tier.
        devices = stacks * channels * (1 if cell.get("as_printed") else gpus)
        row.update(
            {
                "flash_kind": media.get("kind", "ssd"),
                "flash_write_bytes": written,
                "flash_read_bytes": read,
                "reads_per_write": read / written if written else math.nan,
                "write_read_ratio": written / read if read else math.nan,
                "flash_capacity_bytes": capacity,
                "flash_bytes_written_per_day": per_day,
                "dwpd": per_day / capacity if capacity else math.nan,
                "life_years": wear_life_years(pe, capacity, per_day),
                "pe_cycles": pe,
                "flash_power_w_per_device": (
                    energy_j / duration / devices + (media.get("idle_power_w") or 0.0)
                    if duration and media.get("read_energy_pj_per_bit")
                    else math.nan
                ),
                "flash_devices": devices,
                "admission_rejected_blocks": metrics.get(
                    "admission_rejected_blocks", 0
                ),
                "budget_denied_blocks": metrics.get("budget_denied_blocks", 0),
                "evicted_blocks": metrics.get("evicted_blocks", 0),
                "evicted_unread_blocks": metrics.get("evicted_unread_blocks", 0),
                "queue_wait_s": metrics.get("queue_wait_seconds", 0.0),
                "waf": physical / written if written else math.nan,
                "gc_copied_bytes": copied,
                "gc_dropped_blocks": metrics.get("gc_dropped_blocks", 0),
                "gc_segments": metrics.get("gc_segments", 0),
                "reclaim_write_bytes": reclaim,
                "read_bound": (
                    (media.get("binding_bounds") or {}).get("read") or {}
                ).get("binding", ""),
            }
        )
    write_path = result.get("hbfplus_write_path") or {}
    row["write_back_written_blocks"] = write_path.get("write_back_written_blocks", 0)
    row["save_s_off_critical_path"] = write_path.get(
        "save_seconds_off_critical_path", 0.0
    )
    # Steps' waits for the asynchronous write buffer and its fullest point.
    row["write_buffer_wait_s"] = write_path.get("write_buffer_wait_seconds", 0.0)
    row["async_write_peak_bytes"] = write_path.get("async_write_peak_bytes", 0)
    for backend in (result.get("latency_backends") or {}).values():
        if isinstance(backend, dict) and "hbf_weights" in backend:
            row["hbf_weight_bytes_per_gpu"] = backend["hbf_weights"][
                "hbf_resident_bytes_per_worker"
            ]
            row["hbf_weight_added_s"] = backend["hbf_weights"]["added_seconds"]
            row["hbf_weight_read_bytes_per_gpu"] = backend["hbf_weights"].get(
                "read_bytes", 0.0
            )
            row["hbf_weight_lane_wait_s"] = backend["hbf_weights"].get(
                "lane_wait_seconds", 0.0
            )
    row["moe_imbalance"] = result.get("moe_expert_load_imbalance_ratio", 0.0)
    # The busiest GPU's routed load over the mean, which placement and EPLB
    # copies change. moe_imbalance is per expert, and Zipf routing with
    # exponent 1 or more holds it at 16: the top share is capped at 1/k.
    ranks = list((result.get("moe_per_rank_expert_load") or {}).values())
    mean_rank = statistics.fmean(ranks) if ranks else 0.0
    row["moe_rank_imbalance"] = max(ranks) / mean_rank if mean_rank else 0.0
    status = cell_dir / "status.json"
    if status.exists():
        row["sim_wall_s"] = json.loads(status.read_text()).get("wall_s")
    version = cell.get("code_version") or {}
    row["code_commit"] = version.get("commit")
    row["code_dirty"] = version.get("dirty")
    return row


def merged_rows(out: Path, experiments: list[str]) -> list[dict]:
    """The existing summary's rows of every other experiment, then these ones.

    Rows of other experiments keep their text and order, so a checkout that
    holds only some cell folders can add an experiment without rebuilding
    the rows it cannot summarize.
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


def main(argv=None):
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
    columns = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    # Write a sibling file and swap it in, so an interrupted run keeps the
    # old summary, whose rows --only cannot rebuild.
    partial = out.with_name(out.name + ".partial")
    with partial.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(partial, out)
    print(f"{len(rows)} cells -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
