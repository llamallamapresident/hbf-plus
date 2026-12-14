"""Compare measured vLLM runs with simulated runs (README.md here).

Both sides are reduced the same way, with Russell's statistics from
experiments/summarize.py: nearest-rank percentiles (``pct``) over per-request
lists, and his SLO share (TTFT <= 2 s and TBT <= 0.2 s per request). The
registered rule, fixed before any run:

- a load "keeps up" when every request completed and at least 95% of requests
  meet the SLO, the rule experiments/summarize.py uses for a sustained load
  (``slo_ok``), applied to the measured side;
- at a load that keeps up, median TPOT within 15% and median TTFT within 15%;
- a load that does not keep up is "saturated" and gets no verdict.

Two other tests are reported for information: served requests per second at
least 90% of offered, and median TTFT at most 2 s.

The repeat of the lowest load gives one repeat gap, |repeat / first - 1|,
reported beside every gap. It and the bootstrap intervals are descriptive: the
bootstrap resamples requests as if independent, which arrivals and cache reuse
are not, and one repeat is not a detection limit. A gap whose distance from the
15% bar is within the repeat gap is marked unresolved.

Every registered load gets a row. A load with a missing measured or simulated
run, a failed or short request, or an unfinished simulated request gets an
explicit missing or invalid verdict. When no load gets a verdict, the outcome is
inconclusive.

    python experiments/calibration/compare.py \
      --manifest dataset/windows/calibration/traceA_w0_manifest.json \
      --measured experiments/calibration/measured/<date>/4gpu \
      --simulated experiments/results/calibration/sim --box 4gpu --arm formula \
      --registration experiments/calibration/registration.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize import SLO_SHARE, SLO_TBT_S, SLO_TTFT_S, pct  # noqa: E402

FLAG = 0.15
KEEPS_UP = 0.90
# "slo": every request completed and at least SLO_SHARE (95%) of them meet the
# hbf-plus SLO, the sustained-load rule of experiments/summarize.py. Chosen
# 11/30/2026, before any measured run, to match the hbf-plus repository; the
# "rate" test counts the drain of the last long outputs. "rate" and "ttft"
# (median TTFT at most 2 s) are reported for information.
KEEPS_UP_RULE = "slo"
LATE_P99_S = 0.05  # a load whose sends ran later than this is flagged
BOOTSTRAP = 1000


def interval(values: list[float], seed: int = 0) -> tuple[float, float] | None:
    """90% bootstrap interval of the nearest-rank median."""
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    medians = sorted(
        pct([rng.choice(values) for _ in values], 50) for _ in range(BOOTSTRAP)
    )
    return pct(medians, 5), pct(medians, 95)


def stats(ttft: list[float], tbt: list[float], requests: int, duration: float) -> dict:
    """One side's numbers from its per-request lists (finished requests only)."""
    completed = len(ttft)
    ok = [a <= SLO_TTFT_S and b <= SLO_TBT_S for a, b in zip(ttft, tbt)]
    return {
        "requests": requests,
        "completed": completed,
        "served_req_s": completed / duration if duration > 0 else None,
        "ttft_p50_s": pct(ttft, 50),
        "ttft_p99_s": pct(ttft, 99),
        "tpot_p50_s": pct(tbt, 50),
        "tpot_p99_s": pct(tbt, 99),
        "ttft_p50_interval": interval(ttft),
        "tpot_p50_interval": interval(tbt),
        "slo_share": sum(ok) / completed if completed else None,
    }


def valid_request(record: dict) -> bool:
    """A measured request counts only when it returned HTTP 200 with no error,
    produced its full output length and, where vLLM reported it, its exact
    prompt length."""
    return (
        record.get("status") == 200
        and "error" not in record
        and record.get("ttft_s") is not None
        and record.get("tokens") == record["output_length"]
        and record.get("prompt_tokens") in (None, record["input_length"])
    )


def measured_stats(run: dict) -> dict:
    records = run["requests"]
    done = [r for r in records if valid_request(r)]
    out = stats(
        [r["ttft_s"] for r in done],
        [r["tbt_s"] for r in done],
        len(records),
        float(run["duration_s"]),
    )
    lags = [r["send_lag_s"] for r in records if r.get("send_lag_s") is not None]
    out["late_p99_s"] = pct(lags, 99)
    out["invalid_requests"] = len(records) - len(done)
    return out


def simulated_stats(result: dict, requests: int) -> dict:
    """The simulator's numbers; ``completed`` below ``requests`` marks an
    incomplete run (TokenSim lists finished requests only)."""
    lat = result["hbfplus_request_latencies"]
    out = stats(lat["ttft_s"], lat["tbt_s"], requests, float(result["duration"]))
    out["prefix_hit_rate"] = result.get("prefix_cache_hit_rate")
    return out


def gauge(text: str, names: tuple[str, ...]) -> float | None:
    """The first value of the first named Prometheus series present."""
    for name in names:
        for line in text.splitlines():
            if line.startswith(name) and not line.startswith("#"):
                return float(line.rsplit(" ", 1)[1])
    return None


CACHE_USAGE = ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")


def prefix_hit_rate(before: str, after: str) -> float | None:
    """Token hit rate from vLLM's Prometheus prefix-cache counters."""
    q0 = gauge(before, ("vllm:prefix_cache_queries_total",))
    h0 = gauge(before, ("vllm:prefix_cache_hits_total",))
    q1 = gauge(after, ("vllm:prefix_cache_queries_total",))
    h1 = gauge(after, ("vllm:prefix_cache_hits_total",))
    if None in (q0, h0, q1, h1) or q1 <= q0:
        return None
    return (h1 - h0) / (q1 - q0)


def keeps_up(side: dict, offered_req_s: float, rule: str | None = None) -> bool:
    if side["completed"] != side["requests"]:
        return False
    rule = rule or KEEPS_UP_RULE
    if rule == "slo":
        return side["slo_share"] is not None and side["slo_share"] >= SLO_SHARE
    if rule == "ttft":
        return side["ttft_p50_s"] <= SLO_TTFT_S
    served = side["served_req_s"]
    return served is not None and served >= KEEPS_UP * offered_req_s


def gap(simulated: float | None, measured: float | None) -> float | None:
    if simulated is None or measured is None or measured == 0:
        return None
    return simulated / measured - 1


def noise(first: dict | None, repeat: dict | None) -> dict:
    """|repeat / first - 1| of the measured medians at the first load: one
    descriptive repeat gap, not an established detection limit."""
    if first is None or repeat is None:
        return {"ttft": None, "tpot": None}
    out = {}
    for key in ("ttft", "tpot"):
        a, b = first[f"{key}_p50_s"], repeat[f"{key}_p50_s"]
        out[key] = abs(b / a - 1) if a else None
    return out


def verdict(up: bool, g: float | None, repeat_gap: float | None = None) -> str:
    """The registered verdict. A gap whose distance from the 15% bar is within
    the repeat gap is marked unresolved, since run-to-run variation spans it."""
    if not up:
        return "saturated"
    if g is None:
        return "no data"
    label = "within 15%" if abs(g) <= FLAG else "outside 15%"
    if repeat_gap is not None and abs(abs(g) - FLAG) <= repeat_gap:
        label += " (unresolved)"
    return label


def row(load: float, offered: float, m: dict, s: dict, n: dict) -> dict:
    complete = m["completed"] == m["requests"] and s["completed"] == s["requests"]
    up = keeps_up(m, offered)
    out = {
        "load": load,
        "offered_req_s": round(offered, 4),
        "valid": complete,
        "keeps_up": up,
        "keeps_up_rate": keeps_up(m, offered, "rate"),
        "keeps_up_ttft": keeps_up(m, offered, "ttft"),
        "keeps_up_slo": keeps_up(m, offered, "slo"),
        "late_flag": (m.get("late_p99_s") or 0.0) > LATE_P99_S,
        "invalid_requests": m.get("invalid_requests"),
        "simulated_unfinished": s["requests"] - s["completed"],
        "cache_usage_at_start": m.get("cache_usage_at_start"),
        "served_measured": m["served_req_s"],
        "served_simulated": s["served_req_s"],
        "slo_share_measured": m["slo_share"],
        "slo_share_simulated": s["slo_share"],
        "prefix_hit_measured": m.get("prefix_hit_rate"),
        "prefix_hit_simulated": s.get("prefix_hit_rate"),
    }
    for key in ("ttft", "tpot"):
        g = gap(s[f"{key}_p50_s"], m[f"{key}_p50_s"])
        out.update(
            {
                f"{key}_p50_measured_s": m[f"{key}_p50_s"],
                f"{key}_p50_simulated_s": s[f"{key}_p50_s"],
                f"{key}_p50_interval_measured": m.get(f"{key}_p50_interval"),
                f"{key}_p50_interval_simulated": s.get(f"{key}_p50_interval"),
                f"{key}_gap": None if g is None else round(g, 4),
                f"{key}_repeat_gap": None if n[key] is None else round(n[key], 4),
                f"{key}_verdict": (verdict(up, g, n[key]) if complete else "invalid"),
            }
        )
    return out


def missing_row(load: float, what: str) -> dict:
    return {"load": load, "valid": False, "ttft_verdict": what, "tpot_verdict": what}


def compare(
    manifest: list[dict],
    measured: Path,
    simulated: Path,
    box: str,
    arm: str,
    loads: list[float] | None = None,
):
    """One row for every registered load (all manifest loads, or ``loads``): a
    missing measured or simulated cell gives an explicit "missing" row, never an
    omission."""
    if loads is not None:
        manifest = [entry for entry in manifest if entry["load"] in loads]
        absent = sorted(set(loads) - {entry["load"] for entry in manifest})
        if absent:
            raise SystemExit(f"loads {absent} are not in the manifest")
    first = min(manifest, key=lambda r: r["load"])
    first_path = measured / f"run_x{first['load']:g}.json"
    first_run = measured_stats(_read(first_path)) if first_path.exists() else None
    repeat_path = measured / "repeat_first_load.json"
    repeat = measured_stats(_read(repeat_path)) if repeat_path.exists() else None
    n = noise(first_run, repeat)
    rows = []
    for entry in sorted(manifest, key=lambda r: r["load"]):
        load = entry["load"]
        run_path = measured / f"run_x{load:g}.json"
        cell = simulated / f"{box}_{arm}_x{load:g}" / "res"
        results = sorted(cell.rglob("result_*.json"))
        if not run_path.exists():
            rows.append(missing_row(load, "missing measured run"))
            continue
        if not results:
            rows.append(missing_row(load, "missing simulated run"))
            continue
        m = measured_stats(_read(run_path))
        before = measured / f"metrics_before_x{load:g}.txt"
        after = measured / f"metrics_after_x{load:g}.txt"
        if before.exists() and after.exists():
            m["prefix_hit_rate"] = prefix_hit_rate(
                before.read_text(), after.read_text()
            )
            m["cache_usage_at_start"] = gauge(before.read_text(), CACHE_USAGE)
        s = simulated_stats(_read(results[0]), entry["requests"])
        rows.append(row(load, entry["offered_req_s"], m, s, n))
    return rows


def summary(rows: list[dict]) -> dict:
    """Verdict counts per metric; with no load giving a verdict the outcome is
    inconclusive."""
    out = {}
    for key in ("ttft", "tpot"):
        counts: dict[str, int] = {}
        for r in rows:
            label = r[f"{key}_verdict"]
            counts[label] = counts.get(label, 0) + 1
        judged = sum(
            v for k, v in counts.items() if k.startswith(("within", "outside"))
        )
        out[key] = {"counts": counts, "outcome": "judged" if judged else "inconclusive"}
    return out


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for r in rows for key in r))
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--measured", type=Path, required=True)
    parser.add_argument("--simulated", type=Path, required=True)
    parser.add_argument("--box", choices=("1gpu", "4gpu"), required=True)
    parser.add_argument("--arm", choices=("formula", "tables", "link"), required=True)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument(
        "--registration",
        type=Path,
        default=None,
        help="registration.json: judge exactly this box's registered loads",
    )
    args = parser.parse_args()
    manifest = _read(args.manifest)
    loads = None
    if args.registration is not None:
        loads = _read(args.registration)["boxes"][args.box]["loads"]
    rows = compare(manifest, args.measured, args.simulated, args.box, args.arm, loads)
    if args.csv:
        write_csv(rows, args.csv)
    for r in rows:
        print(json.dumps(r))
    print(json.dumps({"summary": summary(rows)}))


if __name__ == "__main__":
    main()
