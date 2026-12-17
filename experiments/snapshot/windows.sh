#!/bin/bash
# Every snapshot and fork cell on the first 1,200 requests of each of traceA's five 20-minute windows
# (experiments/traces/prepare_windows.py), then the ratios per window. Usage: experiments/snapshot/windows.sh [python]
set -euo pipefail
S="$(cd "$(dirname "$0")" && pwd)"
PY="${1:-python}"
for w in 0 1 2 3 4; do
  for kv in hbf2 ssd12; do
    [ -d "$S/runs/${kv}_fixed0_w$w" ] || python3 "$S/run.py" "$kv" --window "$w" &
    [ -d "$S/runs/${kv}_fixed7.8_w$w" ] || python3 "$S/run.py" "$kv" --fixed_ms 7.8 --window "$w" &
  done
  wait
  "$PY" "$S/fork.py" "$w" | sed "s/^/w$w /"
done
python3 "$S/ratios.py"
