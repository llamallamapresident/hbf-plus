"""Rerun a sample of finished cells and compare each with summary.csv.

    python experiments/rerun_sample.py --n 30 --seed 2430     # pick, rerun, compare
    python experiments/rerun_sample.py --n 30 --list          # show the pick only
    python experiments/rerun_sample.py --experiments E2 E3C --n 6
    python experiments/rerun_sample.py --cells sample.txt     # "EXPERIMENT CELL_ID" lines

The pick draws from the cells that have both a row in the reference summary
(``--reference``, default experiments/results/summary.csv) and a cell in the
matrix. It visits the experiments in a seeded random order and takes one cell
from each per round until it has ``--n`` cells, so even a small sample spreads
over the experiments. The same seed, reference and matrix give the same pick.

Each picked cell runs through run.py's ``run_cell`` into ``--out`` (default: a
new temporary directory), ``--workers`` cells at a time (default 2). A
full-trace cell peaks near 3.7 GB of memory, so a 16 GB laptop runs two at
once. A later run with the same ``--out`` resumes: finished cells are compared
without running again.

``summarize.row_for`` turns each rerun into a summary row, and the script
compares every field with the reference row as text. The fields in ``IGNORED``
are left out: the run's wall time and the code version, which differ between
runs by design. Each cell ends in one of four outcomes.

* equal: every compared field has the same text.
* different: at least one compared field differs, and the fields are listed.
* skipped: an input is missing on this machine (its trace, or torch for EPLB
  expert placement), and the reason is printed.
* failed: the simulator exited with an error; the cell's log.txt has it.

The script exits with status 1 when a cell is different or failed.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import random
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run  # noqa: E402
import summarize  # noqa: E402

# Fields that differ between runs of the same code and input.
IGNORED = ("sim_wall_s", "code_commit", "code_dirty")

Key = tuple[str, str]  # (experiment, cell id)


def load_reference(path: Path) -> dict[Key, dict]:
    """The reference summary's rows by (experiment, cell id)."""
    with path.open(newline="") as f:
        return {(row["experiment"], row["cell"]): row for row in csv.DictReader(f)}


def matrix_cells() -> dict[Key, dict]:
    """Every cell of the matrix by (experiment, cell id).

    EXTRA files its cells under the experiments they extend, so they appear
    under those names, as in summary.csv.
    """
    return {
        (c["experiment"], c["id"]): c
        for build in run.matrix.EXPERIMENTS.values()
        for c in build()
    }


def pick_cells(
    keys, n: int, seed: int, experiments: list[str] | None = None
) -> list[Key]:
    """``n`` keys spread over the experiments, the same for the same seed.

    The experiments are visited in a seeded random order, one key from each
    per round, and the keys within an experiment are shuffled with the same
    random stream.
    """
    groups: dict[str, list[Key]] = {}
    for key in sorted(keys):
        if not experiments or key[0] in experiments:
            groups.setdefault(key[0], []).append(key)
    rng = random.Random(seed)
    order = sorted(groups)
    rng.shuffle(order)
    for name in order:
        rng.shuffle(groups[name])
    picked: list[Key] = []
    while len(picked) < n and any(groups.values()):
        for name in order:
            if groups[name] and len(picked) < n:
                picked.append(groups[name].pop())
    return picked


def missing_input(cell: dict) -> str | None:
    """Why the cell cannot run on this machine, or None when it can."""
    trace = run.trace_path(cell)
    if not trace.exists():
        return f"trace {trace.relative_to(run.ROOT).as_posix()} is missing"
    args = cell.get("extra_args", [])
    flag = "--expert_placement_strategy"
    placement = args[args.index(flag) + 1] if flag in args[:-1] else None
    if placement == "eplb" and importlib.util.find_spec("torch") is None:
        return "EPLB expert placement needs torch (the eplb extra)"
    return None


def as_text(value) -> str:
    """The text csv.DictWriter writes for a value."""
    return "" if value is None else str(value)


def relative_difference(old: str, new: str) -> float:
    """|old - new| over the larger magnitude; inf unless both are finite numbers."""
    try:
        x, y = float(old), float(new)
    except ValueError:
        return math.inf
    if x == y or (math.isnan(x) and math.isnan(y)):
        return 0.0
    if not (math.isfinite(x) and math.isfinite(y)):
        return math.inf
    return abs(x - y) / max(abs(x), abs(y))


def compare_rows(reference: dict, rerun: dict) -> dict[str, tuple[str, str]]:
    """Fields whose text differs, as {field: (reference, rerun)}.

    A field missing from one row counts as empty text, which is what
    csv.DictWriter writes for it. The fields in IGNORED are not compared.
    """
    fields = [f for f in reference if f not in IGNORED]
    fields += [f for f in rerun if f not in reference and f not in IGNORED]
    diffs = {}
    for field in fields:
        old, new = as_text(reference.get(field)), as_text(rerun.get(field))
        if old != new:
            diffs[field] = (old, new)
    return diffs


def outcome(cell: dict, out: Path, status: str, reference: dict) -> tuple[str, str]:
    """The outcome and its detail for a cell that run_cell has returned."""
    directory = run.cell_dir(cell, out)
    if status not in ("ok", "skip"):
        return "failed", f"{status}; log {directory / 'log.txt'}"
    diffs = compare_rows(reference, summarize.row_for(directory))
    if not diffs:
        return "equal", ""
    return "different", "\n".join(
        f"{field}: reference {old} rerun {new} "
        f"(relative {relative_difference(old, new):.2e})"
        for field, (old, new) in diffs.items()
    )


def read_cell_list(path: Path) -> list[Key]:
    keys = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 2:
            raise SystemExit(f"{path}:{number}: expected 'EXPERIMENT CELL_ID'")
        keys.append((parts[0], parts[1]))
    return keys


def recorded_versions(reference: dict[Key, dict], keys: list[Key]) -> str:
    """The code commits the reference rows of ``keys`` record, with counts."""
    counts = Counter(
        reference[k].get("code_commit") or "not recorded"
        for k in keys
        if k in reference
    )
    return ", ".join(f"{commit} ({n})" for commit, n in sorted(counts.items()))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=30, help="cells to pick")
    parser.add_argument("--seed", type=int, default=2430, help="seed of the pick")
    parser.add_argument(
        "--experiments", nargs="*", help="pick only from these experiments"
    )
    parser.add_argument(
        "--cells", type=Path, help="rerun the cells in this file instead of a pick"
    )
    parser.add_argument("--workers", type=int, default=2, help="cells run at once")
    parser.add_argument(
        "--reference",
        type=Path,
        default=summarize.RESULTS / "summary.csv",
        help="summary.csv to compare with",
    )
    parser.add_argument(
        "--out", type=Path, help="results directory (default: a new temporary one)"
    )
    parser.add_argument(
        "--list", action="store_true", help="print the pick and skips, run nothing"
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    reference = load_reference(args.reference)
    cells = matrix_cells()
    if args.cells:
        keys = read_cell_list(args.cells)
    else:
        candidates = [k for k in reference if k in cells]
        unknown = set(args.experiments or ()) - {k[0] for k in candidates}
        if unknown:
            print(f"no reference rows for {', '.join(sorted(unknown))}")
        keys = pick_cells(candidates, args.n, args.seed, args.experiments)
    results: dict[Key, tuple[str, str]] = {}
    for key in keys:
        if key not in cells:
            results[key] = ("skipped", "no cell with this id in the matrix")
        elif key not in reference:
            results[key] = ("skipped", "no row in the reference summary")
        elif reason := missing_input(cells[key]):
            results[key] = ("skipped", reason)
    runnable = [k for k in keys if k not in results]
    print(f"{len(keys)} cells, {len(runnable)} runnable; reference {args.reference}")
    print(f"code version of the reference rows: {recorded_versions(reference, keys)}")
    if args.list:
        for key in keys:
            state, reason = results.get(key, ("run", ""))
            print(f"{state:9s} {key[0]:8s} {key[1]}  {reason}".rstrip())
        return 0
    out = args.out or Path(tempfile.mkdtemp(prefix="hbfplus-rerun-"))
    print(f"rerun code {run.code_version()}; results in {out}", flush=True)
    with ThreadPoolExecutor(max(1, args.workers)) as pool:
        futures = {pool.submit(run.run_cell, cells[k], out): k for k in runnable}
        for future in as_completed(futures):
            key = futures[future]
            try:
                _, status, wall = future.result()
                results[key] = outcome(cells[key], out, status, reference[key])
            except Exception as error:  # report the cell and keep the others
                wall = 0.0
                results[key] = ("failed", f"{type(error).__name__}: {error}")
            print(
                f"[{time.strftime('%H:%M:%S')}] {results[key][0]:9s} "
                f"{wall:6.0f}s {key[0]} {key[1]}",
                flush=True,
            )
    print()
    for key in keys:
        state, detail = results[key]
        print(f"{state:9s} {key[0]:8s} {key[1]}")
        for line in detail.splitlines():
            print(f"    {line}")
    counts = Counter(state for state, _ in results.values())
    print("counts:", ", ".join(f"{s} {counts[s]}" for s in sorted(counts)))
    return 1 if counts["different"] or counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
