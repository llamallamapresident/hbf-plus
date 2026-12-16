#!/bin/bash
# Extract HBF Sucks?'s TokenSim snapshot (commit 0b8d751, already in this repository's history) to
# experiments/snapshot/ts_snap and make a Python 3.11 venv for it at experiments/snapshot/.venv.
# Usage: experiments/snapshot/setup.sh   (needs uv or python3.11)
set -euo pipefail
S="$(cd "$(dirname "$0")" && pwd)"
SHA=0b8d75184f404ab95b69dc0e003ad5623946db0d
if [ ! -d "$S/ts_snap" ]; then
  mkdir "$S/ts_snap"
  git -C "$(git -C "$S" rev-parse --show-toplevel)" archive "$SHA" | tar -x -C "$S/ts_snap"
fi
if [ ! -x "$S/.venv/bin/python" ]; then
  if command -v uv >/dev/null; then
    uv venv --quiet --python 3.11 "$S/.venv"
    uv pip install --quiet --python "$S/.venv/bin/python" -r "$S/requirements.txt"
  else
    python3.11 -m venv "$S/.venv"
    "$S/.venv/bin/python" -m pip install --quiet -r "$S/requirements.txt"
  fi
fi
echo "snapshot $SHA at $S/ts_snap"
