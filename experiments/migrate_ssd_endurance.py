"""Recompute the SSD endurance columns of a summary.csv for the rated capacity.

    python experiments/migrate_ssd_endurance.py [path/to/summary.csv]

Rows written before summarize.py stated an SSD's DWPD rating on the drive's
rated capacity carry ``pe_cycles = dwpd x 365 x 5`` on the modeled capacity.
This script recomputes ``pe_cycles`` and ``life_years`` for those rows from
their stored columns with summarize.py's own functions, so a committed
summary.csv follows the fix without the raw cell folders. Rerunning
summarize.py over the raw cells gives the same values.

Each row's preset comes from the experiment matrix, through its experiment
and cell id. A row changes when its preset has a ``dwpd_capacity_bytes`` and
its ``pe_cycles`` still equals the old budget, so a second run changes
nothing. The script stops without writing if a row's stored life does not
follow from its stored columns, if its device count does not match its
system, or if its ``pe_cycles`` is neither the old nor the new budget.
"""

from __future__ import annotations

import csv
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "examples/storage/hbf"))

import matrix  # noqa: E402
import summarize  # noqa: E402
from systems import GPUS  # noqa: E402
from tokensim_hbf.presets import PRESETS  # noqa: E402


def systems_by_cell() -> dict:
    """(experiment, cell id) -> System for every cell of the matrix."""
    found = {}
    for build in matrix.EXPERIMENTS.values():
        for cell in build():
            key = (cell["experiment"], cell["id"])
            system = cell["system"]
            if key in found and found[key] != system:
                raise SystemExit(f"cell {key} names two different systems")
            found[key] = system
    return found


def migrate_row(row: dict, system) -> bool:
    """Recompute one row's pe_cycles and life_years. True when it changed."""
    device = {**PRESETS[system.preset], **system.tier_overrides}
    if not (device.get("dwpd_rating") and device.get("dwpd_capacity_bytes")):
        return False
    # The offload profile of a run before the fix, as summarize.py reads it.
    media = {"preset": system.preset, "stacks": system.rank_devices}
    node = 1 if system.as_printed else GPUS
    where = f"{row['experiment']}/{row['cell']}"
    if not math.isclose(float(row["flash_devices"]), system.rank_devices * node):
        raise SystemExit(f"{where}: flash_devices differs from {system.name}")
    capacity = float(row["flash_capacity_bytes"])
    per_day = float(row["flash_bytes_written_per_day"])
    stored_pe = float(row["pe_cycles"])
    stored_life = float(row["life_years"])
    old_pe = summarize.dwpd_pe_cycles(device["dwpd_rating"], capacity)
    rated = summarize.rated_capacity_bytes(media) * node
    new_pe = summarize.dwpd_pe_cycles(device["dwpd_rating"], capacity, rated)
    if math.isclose(stored_pe, new_pe, rel_tol=1e-12):
        return False  # already migrated
    if not math.isclose(stored_pe, old_pe, rel_tol=1e-12):
        raise SystemExit(f"{where}: pe_cycles {stored_pe} is not {old_pe}")
    old_life = summarize.wear_life_years(old_pe, capacity, per_day)
    if not (stored_life == old_life or math.isclose(stored_life, old_life)):
        raise SystemExit(f"{where}: life_years {stored_life} is not {old_life}")
    row["pe_cycles"] = str(new_pe)
    row["life_years"] = str(summarize.wear_life_years(new_pe, capacity, per_day))
    return True


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    path = Path(argv[0]) if argv else summarize.RESULTS / "summary.csv"
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        columns, rows = reader.fieldnames, list(reader)
    systems = systems_by_cell()
    changed = Counter()
    for row in rows:
        if row.get("flash_kind") != "ssd":
            continue
        system = systems.get((row["experiment"], row["cell"]))
        if system is None:
            raise SystemExit(f"{row['experiment']}/{row['cell']} is not in the matrix")
        if migrate_row(row, system):
            changed[row["system"]] += 1
    if changed:
        # The committed summary.csv ends its lines with \n.
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for name, count in sorted(changed.items()):
        print(f"{name}: {count} rows")
    print(f"{sum(changed.values())} of {len(rows)} rows recomputed -> {path}")


if __name__ == "__main__":
    main()
