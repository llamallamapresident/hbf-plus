"""Freeze the full run's loads and request sets before it starts (README.md here).

The smoke probe measures capacity on each box. One rule, fixed before the smoke,
turns it into the full run's loads, and launch.sh checks before every upload that
the request sets on disk are the registered ones.

- Capacity C is the largest probe load such that it and every lower probe load
  kept up under the registered rule (compare.py ``keeps_up``) with a usable run.
- The full run's loads are C x 0.25, 0.5, 0.75 and 1.0, rounded to four decimals.
  When even the lowest probe load did not keep up, they are that load x the same
  factors.
- A probe is unusable when any request failed or came back short (compare.py
  ``valid_request``) or the p99 send lag passed 50 ms.

    # 1. capacity, loads and logged KV room from a collected smoke run
    python experiments/calibration/register.py choose \
      --smoke experiments/calibration/measured/<date>-smoke/4gpu
    # 2. after loads.py wrote one manifest covering both boxes' loads
    python experiments/calibration/register.py write \
      --manifest dataset/windows/calibration/traceA_w0_manifest.json \
      --box 1gpu --capacity C --kv-tokens N --loads ... \
      --box 4gpu --capacity C --kv-tokens N --loads ...
    # 3. launch.sh, before any upload (the full run also checks registration.json)
    python experiments/calibration/register.py verify \
      --manifest dataset/windows/calibration/traceA_w0_manifest.json \
      --box 4gpu --loads 0.0625 0.125 0.1875 0.25 --registration
    # on the instance, after each probe: exit 0 keeps up, 1 saturated, 2 unusable
    python3 register.py probe probe_x0.1.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path

from compare import KEEPS_UP_RULE, LATE_P99_S, keeps_up, measured_stats

FACTORS = (0.25, 0.5, 0.75, 1.0)
REGISTRATION = Path(__file__).with_name("registration.json")
KV_LINE = re.compile(r"GPU KV cache size: ([\d,]+) tokens")


def probe_verdict(run: dict) -> str:
    """ "keeps up", "saturated" or "unusable" for one probe run."""
    m = measured_stats(run)
    if m["invalid_requests"] or (m["late_p99_s"] or 0.0) > LATE_P99_S:
        return "unusable"
    return "keeps up" if keeps_up(m, 0.0) else "saturated"


def capacity(verdicts: dict[float, str]) -> float | None:
    """The largest load at and below which every probe kept up."""
    best = None
    for load in sorted(verdicts):
        if verdicts[load] != "keeps up":
            break
        best = load
    return best


def full_loads(cap: float | None, probe_loads: list[float]) -> list[float]:
    base = cap if cap is not None else min(probe_loads)
    return [round(base * f, 4) for f in FACTORS]


def kv_tokens(server_kv: str) -> int | None:
    """The KV room vLLM logged at startup ("GPU KV cache size: N tokens")."""
    found = KV_LINE.search(server_kv)
    return int(found.group(1).replace(",", "")) if found else None


def choose(smoke: Path) -> dict:
    runs = {
        float(p.stem.removeprefix("probe_x")): json.loads(p.read_text())
        for p in smoke.glob("probe_x*.json")
    }
    if not runs:
        raise SystemExit(f"no probe_x*.json under {smoke}")
    verdicts = {load: probe_verdict(run) for load, run in runs.items()}
    cap = capacity(verdicts)
    kv_file = smoke / "server_kv.txt"
    return {
        "verdicts": {f"{k:g}": v for k, v in sorted(verdicts.items())},
        "capacity": cap,
        "loads": full_loads(cap, list(runs)),
        "kv_tokens": kv_tokens(kv_file.read_text()) if kv_file.exists() else None,
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(
    manifest: Path, loads: list[float], registered: dict | None = None
) -> list[str]:
    """Problems with the request sets for these loads; empty when they match the
    manifest (and, when given, one box's registration)."""
    entries = {row["load"]: row for row in json.loads(manifest.read_text())}
    problems = []
    if registered is not None and sorted(loads) != sorted(registered["loads"]):
        problems.append(f"loads {loads} are not the registered {registered['loads']}")
    for load in loads:
        entry = entries.get(load)
        if entry is None:
            problems.append(f"load {load:g}: not in {manifest.name}")
            continue
        path = manifest.parent / entry["file"]
        if not path.exists():
            problems.append(f"load {load:g}: {path} is missing")
            continue
        digest = sha256(path)
        if digest != entry["sha256"]:
            problems.append(f"load {load:g}: {path.name} does not match the manifest")
        if registered is not None and digest != registered["subsets"].get(f"{load:g}"):
            problems.append(f"load {load:g}: {path.name} is not the registered file")
    return problems


def write(manifest: Path, boxes: list[dict], out: Path = REGISTRATION) -> dict:
    """Write registration.json; refuses if any box's request sets do not verify."""
    entries = {row["load"]: row for row in json.loads(manifest.read_text())}
    registration = {
        "registered": date.today().isoformat(),
        "rule": KEEPS_UP_RULE,
        "factors": list(FACTORS),
        "manifest": manifest.name,
        "boxes": {},
    }
    for box in boxes:
        problems = verify(manifest, box["loads"])
        if problems:
            raise SystemExit("\n".join(problems))
        registration["boxes"][box["box"]] = {
            "capacity": box["capacity"],
            "kv_tokens": box["kv_tokens"],
            "loads": sorted(box["loads"]),
            "subsets": {f"{x:g}": entries[x]["sha256"] for x in sorted(box["loads"])},
        }
    out.write_text(json.dumps(registration, indent=1) + "\n")
    return registration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("run", type=Path)
    c = sub.add_parser("choose")
    c.add_argument("--smoke", type=Path, required=True)
    w = sub.add_parser("write")
    w.add_argument("--manifest", type=Path, required=True)
    w.add_argument("--box", action="append", required=True)
    w.add_argument(
        "--capacity",
        action="append",
        type=lambda text: None if text == "none" else float(text),
        required=True,
        help='the chosen capacity, or "none" when the lowest probe did not keep up',
    )
    w.add_argument("--kv-tokens", action="append", type=int, required=True)
    w.add_argument("--loads", action="append", nargs="+", type=float, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--manifest", type=Path, required=True)
    v.add_argument("--box", required=True)
    v.add_argument("--loads", nargs="+", type=float, required=True)
    v.add_argument("--registration", action="store_true")
    args = parser.parse_args()
    if args.cmd == "probe":
        verdict = probe_verdict(json.loads(args.run.read_text()))
        print(verdict)
        sys.exit({"keeps up": 0, "saturated": 1}.get(verdict, 2))
    if args.cmd == "choose":
        print(json.dumps(choose(args.smoke)))
    elif args.cmd == "write":
        boxes = [
            {"box": b, "capacity": c, "kv_tokens": k, "loads": x}
            for b, c, k, x in zip(args.box, args.capacity, args.kv_tokens, args.loads)
        ]
        print(json.dumps(write(args.manifest, boxes), indent=1))
    else:
        registered = None
        if args.registration:
            if not REGISTRATION.exists():
                raise SystemExit(f"{REGISTRATION} is missing: run register.py write")
            registered = json.loads(REGISTRATION.read_text())["boxes"].get(args.box)
            if registered is None:
                raise SystemExit(f"{args.box} is not in {REGISTRATION.name}")
        problems = verify(args.manifest, args.loads, registered)
        for line in problems:
            print(line, file=sys.stderr)
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
