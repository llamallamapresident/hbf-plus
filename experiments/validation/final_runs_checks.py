"""Checks for the AWS runs of the final runs (experiments/final-runs-2026-12-11.md).

Run from the repository root after `launch.py pull` and `summarize.py`:

    PYTHONPATH=$PWD/examples/storage/hbf python experiments/validation/final_runs_checks.py

The reference for C1 is summary.csv as committed at the plan's commit.

* Completeness and provenance: every cell of every experiment has status ok,
  records the expected all-reduce topology and a clean pre-registered commit.
* C1 to C5 as pre-registered.
"""

import csv
import io
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict

sys.path.insert(0, "experiments")
import matrix  # noqa: E402
import run  # noqa: E402
from analysis.common import slo_capacity  # noqa: E402
from rerun_sample import IGNORED, as_text  # noqa: E402
from systems import topology_for  # noqa: E402

PLAN_COMMIT = "9dc8ae5"
COMMITS = ("9dc8ae5", "93c6e86")  # smoke and launch; 93c6e86 changes only the launcher
BATCH23 = {
    "DRAM",
    "E6D",
    "SCEN",
    "TORNADO",
    "BUDGET",
    "E4D",
    "E6Z",
    "E6R",
    "E6P",
    "AGXW",
}
CODE = {"code_commit", "code_dirty"}


def reference_rows():
    """The committed summary.csv the runs replace, read from git at the plan's commit."""
    text = subprocess.run(
        ["git", "show", f"{PLAN_COMMIT}:experiments/results/summary.csv"],
        capture_output=True,
        text=True,
        check=True,
        cwd=run.ROOT,
    ).stdout
    return list(csv.DictReader(io.StringIO(text)))


new = {
    (r["experiment"], r["cell"]): r
    for r in csv.DictReader(open(run.RESULTS / "summary.csv"))
}
old = {(r["experiment"], r["cell"]): r for r in reference_rows()}


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def strip_budget(obj):
    if isinstance(obj, dict):
        return {k: strip_budget(v) for k, v in obj.items() if k != "write_budget_dwpd"}
    if isinstance(obj, list):
        return [strip_budget(v) for v in obj]
    return obj


def fingerprint(out, drop_budget=False):
    """Everything the simulator reads, with the cell's own paths blanked."""
    cluster, kv = load(out / "cluster.json"), load(out / "kv_transfer.json")
    if drop_budget:
        kv = strip_budget(kv)
    cmd = re.sub(r"\S*/experiments/results/\S+", "<OUT>", (out / "cmd.txt").read_text())
    return json.dumps([cluster, kv, cmd], sort_keys=True)


def same(x, y):
    """Equal as text, or as numbers (an explicit override writes 100000.0 for 100000)."""
    if as_text(x) == as_text(y):
        return True
    try:
        return float(x) == float(y)
    except (TypeError, ValueError):
        return False


def diff(a, b, ignore):
    return {
        c: (as_text(a.get(c)), as_text(b.get(c)))
        for c in a
        if c not in ignore and not same(a.get(c), b.get(c))
    }


# Completeness and provenance. Cells the smoke run lost to memory kills were
# rerun in the full run, but the other shards re-uploaded the smoke's stale
# status.json and log.txt over the new ones (sizes differ, so `aws s3 sync`
# uploads). Their result.json is the full run's; the shard logs say ok.
shard_ok = set()
for log in (run.RESULTS / "aws-logs").glob("shardall*.log"):
    for line in log.read_text().splitlines():
        m = re.match(r"\[[0-9:]+\] ok\s+\S+ (\S+)", line)
        if m:
            shard_ok.add(m.group(1))
cells, failed, prov, stale = {}, [], Counter(), []
for make in matrix.EXPERIMENTS.values():
    for cell in make():
        experiment = cell["experiment"]
        out = run.cell_dir(cell, run.RESULTS)
        status = (load(out / "status.json") or {}).get("status", "missing")
        if status != "ok" and (out / "result.json").exists() and cell["id"] in shard_ok:
            stale.append((experiment, cell["id"], status))
            status = "ok (stale status.json)"
            cells[(experiment, cell["id"])] = (cell, out)
            continue
        if status != "ok":
            failed.append((experiment, cell["id"], status))
            continue
        version = (load(out / "cell.json") or {}).get("code_version") or {}
        if not str(version.get("commit", "")).startswith(COMMITS) or version.get(
            "dirty"
        ):
            prov[f"{experiment} code version {version}"] += 1
        topology = (load(out / "cluster.json") or {}).get("topology")
        if topology != topology_for(cell.get("extra_args", [])):
            prov[f"{experiment} topology {topology}"] += 1
        if (experiment, cell["id"]) not in new:
            prov[f"{experiment} ok but no summary row"] += 1
        cells[(experiment, cell["id"])] = (cell, out)
print(
    f"cells ok: {len(cells)} ({len(stale)} with a stale status.json, ok in the shard log); not ok: {len(failed)}"
)
for f in stale:
    print("  STALE STATUS", *f)
for f in failed:
    print("  NOT OK", *f)
print("provenance problems:", dict(prov) or "none")

# C1
equal, different = 0, []
columns = [c for c in next(iter(old.values())) if c not in IGNORED]
for experiment in ("MEAS", "MEASA"):
    for cell in matrix.EXPERIMENTS[experiment]():
        if "_vllm" not in cell["id"] or (cell["experiment"], cell["id"]) not in cells:
            continue
        ref, row = old[(experiment, cell["id"])], new[(experiment, cell["id"])]
        d = {
            c: (as_text(ref.get(c)), as_text(row.get(c)))
            for c in columns
            if as_text(ref.get(c)) != as_text(row.get(c))
        }
        (different.append((cell["id"], d)) if d else None)
        equal += not d
print(f"C1: {equal} equal, {len(different)} different, of 192")
for d in different:
    print("  DIFFERENT", *d)

# Fingerprints of every unbudgeted cell, for C2 and C5
by_fp = defaultdict(list)
for (experiment, cid), (cell, out) in cells.items():
    if experiment != "BUDGET":
        by_fp[fingerprint(out)].append((experiment, cid))

# Name index for twins whose configuration files spell the preset out (SCEN's
# base arms write every per-stack value explicitly, so fingerprints differ).
by_name = defaultdict(list)
for experiment, cid in cells:
    r = new[(experiment, cid)]
    if experiment != "BUDGET":
        by_name[
            (
                r["model"],
                r["system"].removesuffix("-base"),
                r["policy"],
                r["trace"],
                r["load"],
            )
        ].append((experiment, cid))

# C2
slc = 100_000 / (365 * 5)
C2_IGNORE = {
    "experiment",
    "cell",
    "label",
    "policy",
    "sim_wall_s",
    "budget_denied_blocks",
} | CODE  # policy holds the label
stats, arms = Counter(), defaultdict(lambda: ([], []))
for (experiment, cid), (cell, out) in cells.items():
    row = new.get((experiment, cid))
    if experiment != "BUDGET" or row["system"] not in ("4H+4F", "8H+4F"):
        continue
    stats["SLC budget cells"] += 1
    matches = by_fp.get(fingerprint(out, drop_budget=True), []) or by_name.get(
        (
            row["model"],
            row["system"],
            row["policy"].removesuffix("-life5y"),
            row["trace"],
            row["load"],
        ),
        [],
    )
    if not matches:
        stats["no unbudgeted twin"] += 1
        stats["  no twin, denied blocks 0"] += (
            float(row["budget_denied_blocks"] or 0) == 0
        )
        stats["  no twin, writes under 54.8 DWPD"] += float(row["dwpd"]) < slc
        continue
    twin = new[matches[0]]
    stats["with a twin"] += 1
    if float(twin["dwpd"]) < slc:
        stats["twin writes under 54.8 DWPD"] += 1
        stats["  denied blocks 0"] += float(row["budget_denied_blocks"] or 0) == 0
        d = diff(row, twin, C2_IGNORE | {"system"})
        stats["  row equal to twin"] += not d
        if d:
            print("  C2 DIFFERENT", cid, matches[0], d)
        key = (row["system"], row["policy"], row["trace"])
        arms[key][0].append((float(row["load"]), float(row["slo_pct"])))
        arms[key][1].append((float(twin["load"]), float(twin["slo_pct"])))
    else:
        stats["twin writes 54.8 DWPD or more"] += 1
cap_equal = sum(slo_capacity(a) == slo_capacity(b) for a, b in arms.values())
print("C2:", dict(stats), f"arms with equal SLO capacity: {cap_equal} of {len(arms)}")

# C3, per system; CXL8 is a store tier, not host DRAM, so it reports flash_hit_tokens
c3 = defaultdict(lambda: [0, 0, 0])
for k in cells:
    r = new[k]
    if k[0] == "DRAM" and r["trace"] == "traceA":
        col = "flash_hit_tokens" if "CXL" in r["system"] else "dram_hit_tokens"
        c3[(r["system"], col)][0] += 1
        c3[(r["system"], col)][1] += float(r.get(col) or 0) > 0
print(
    "C3: traceA cells with hits > 0, per system:",
    {f"{s} ({c})": f"{v[1]}/{v[0]}" for (s, c), v in sorted(c3.items())},
)

# C4
NO_RATE = (
    "pe_cycles-min",
    "pe_cycles-max",
    "read_energy_pj_per_bit-min",
    "write_energy_pj_per_bit-min",
    "power_budget_w-max",
    "link_bandwidth-max",
)
C4_IGNORE = {
    "experiment",
    "cell",
    "system",
    "sim_wall_s",
    "pe_cycles",
    "life_years",
    "flash_power_w_per_device",
    "read_bound",
} | CODE
scen = {
    (r["system"], r["policy"], r["trace"], r["load"]): r
    for k, r in new.items()
    if k[0] == "SCEN"
}
n4, eq4 = 0, 0
for k, r in new.items():
    if k[0] != "TORNADO" or not r["system"].endswith(NO_RATE):
        continue
    n4 += 1
    base = scen[
        (r["system"].split("-", 1)[0] + "-base", r["policy"], r["trace"], r["load"])
    ]
    d = diff(r, base, C4_IGNORE)
    eq4 += not d
    if d:
        print("  C4 DIFFERENT", k[1], d)
print(f"C4: {eq4} equal of {n4} (pre-registered 396)")

# C5
C5_IGNORE = {"experiment", "cell", "system", "label", "sim_wall_s"} | CODE
n5, eq5 = 0, 0
for (experiment, cid), (cell, out) in cells.items():
    if experiment != "SCEN":
        continue
    r = new[(experiment, cid)]
    twins = [m for m in by_fp.get(fingerprint(out), []) if m[0] not in BATCH23] or [
        m
        for m in by_name.get(
            (
                r["model"],
                r["system"].removesuffix("-base"),
                r["policy"],
                r["trace"],
                r["load"],
            ),
            [],
        )
        if m[0] not in BATCH23
    ]
    if not twins:
        continue
    n5 += 1
    d = diff(new[(experiment, cid)], new[twins[0]], C5_IGNORE)
    eq5 += not d
    if d:
        print("  C5 DIFFERENT", cid, twins[0], d)
print(f"C5: {eq5} equal of {n5} SCEN cells with a batch 1 twin (pre-registered 63)")
c5_sys = Counter(
    new[k]["system"] + " " + new[k]["policy"] for k in cells if k[0] == "SCEN"
)
print("  SCEN cells per system and policy:", dict(c5_sys))
