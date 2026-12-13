#!/usr/bin/env bash
# Runs on one rented L40S instance, unattended, then powers it off (README.md here). The user data
# has already scheduled the hard stop (shutdown -h +STOP_MINUTES from boot) before this starts.
# BOX=1gpu serves Qwen3-14B on one L40S. BOX=4gpu serves Qwen3-32B with tensor parallelism 4
# and first measures the NCCL all-reduce between the four GPUs (allreduce.py).
# Both serve vLLM at the version in engines.env with hbf-plus's batching: at most 256 running
# requests, 8,192 batched tokens, 16-token blocks, chunked prefill, prefix caching, and the
# model's configured 40,960-token context. Each load starts with an empty prefix cache, as the
# simulator does. The dev-mode reset endpoint returns 200 without checking that the engine reset,
# so the server log is checked for vLLM's "Failed to reset prefix cache" warning and the server is
# restarted when it appears (resets.txt records which). Results go to S3 right after each load.
# MODE=smoke probes the loads with 3-minute windows and stops at the first one that does not keep
# up under the registered rule (register.py probe). It fails, and powers off, when a probe is
# unusable (a failed or short request, or a p99 send lag over 50 ms) or the all-reduce
# measurement fails. MODE=full replays each load's 10-minute window, then the lowest load again
# for the repeat gap, then the extra window's loads while each still fits before the stop.
# Logs are named .txt because the repository's .gitignore drops *.log.
# Usage (user data): BOX=4gpu MODE=full LOADS="0.05 0.1" RESULTS_S3=s3://<bucket>/<prefix> bash on_instance.sh
set -euo pipefail
: "${RESULTS_S3:?set RESULTS_S3 to the S3 prefix for results}"
: "${BOX:?set BOX to 1gpu or 4gpu}"
: "${LOADS:?set LOADS to the load multipliers}"
MODE="${MODE:-full}"
WINDOW="${WINDOW:-traceA_w0}"
EXTRA_WINDOW="${EXTRA_WINDOW:-}"       # coder_w0 on the 4-GPU box when time allows
EXTRA_LOADS="${EXTRA_LOADS:-}"
STOP_MINUTES="${STOP_MINUTES:-60}"     # the user data's stop, counted from boot
LOAD_MINUTES=15                        # one 10-minute window, its drain and the reset
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK=/opt/calib
URL=http://127.0.0.1:30000
minutes_since_boot() { awk '{ print int($1 / 60) }' /proc/uptime; }

sync_results() { aws s3 cp --only-show-errors --recursive --exclude "venv/*" --exclude "kit/*" "$WORK" "$RESULTS_S3/" || true; }
finish() {
  status=$?
  echo "on_instance.sh exit status $status at $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$WORK/exit_status.txt" || true
  nvidia-smi > "$WORK/nvidia_smi.txt" 2>&1 || true
  sync_results
  sudo shutdown -h now
}
mkdir -p "$WORK" && cd "$WORK"
trap finish EXIT
. "$HERE/engines.env"
if [ "$BOX" = 4gpu ]; then MODEL="$MODEL_4GPU"; TP=4; else MODEL="$MODEL_1GPU"; TP=1; fi
# The model goes to the instance's local NVMe when there is one: the root gp3 disk writes at
# 125 MB/s by default, which would make the 65.5 GB download take at least 9 minutes.
if [ -d /opt/dlami/nvme ]; then export HF_HOME=/opt/dlami/nvme/hf; fi

python3 -m venv venv || { sudo apt-get update -y && sudo apt-get install -y python3-venv && python3 -m venv venv; }
. venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet "vllm==$VLLM_VERSION"
python3 -c 'import torch, vllm; print("torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count(), torch.cuda.get_device_name(0), "vllm", vllm.__version__)' | tee versions.txt
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >> versions.txt
nvidia-smi topo -m > topo.txt 2>&1 || true
nvidia-smi topo -p2p r > topo_p2p.txt 2>&1 || true
if [ "$TP" -gt 1 ]; then
  if ! NCCL_DEBUG=INFO torchrun --nproc_per_node "$TP" "$HERE/allreduce.py" --out allreduce.json > allreduce_log.txt 2>&1 ||
    [ ! -s allreduce.json ]; then
    echo "all-reduce measurement failed; see allreduce_log.txt" >> events.txt
    # The smoke's all-reduce is the link arm's input, so the smoke stops here. A full run keeps
    # going on the smoke's measurement.
    if [ "$MODE" = smoke ]; then exit 1; fi
  fi
  sync_results
fi

start_server() {
  VLLM_SERVER_DEV_MODE=1 vllm serve "$MODEL" --host 127.0.0.1 --port 30000 \
    --tensor-parallel-size "$TP" \
    --max-num-seqs 256 \
    --max-num-batched-tokens 8192 \
    --enable-chunked-prefill \
    --enable-prefix-caching \
    --block-size 16 \
    --max-model-len 40960 >> server_log.txt 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 180); do
    if curl -sf "$URL/health" > /dev/null; then return 0; fi
    sleep 10
  done
  echo "server not healthy after 30 minutes; see server_log.txt" >&2
  exit 1
}

restart_server() {
  kill "$SERVER_PID" && wait "$SERVER_PID" || true
  start_server
}

failed_resets() { grep -c "Failed to reset prefix cache" server_log.txt || true; }

cold_start() {  # $1 stem. Empty the prefix cache; restart the server when the reset did not happen.
  local before
  before=$(failed_resets)
  if ! curl -sf -X POST "$URL/reset_prefix_cache" > /dev/null; then
    echo "$1 reset endpoint refused at $(date -u +%H:%M:%S); server restarted" >> resets.txt
    restart_server
    return 0
  fi
  sleep 2
  if [ "$(failed_resets)" -gt "$before" ]; then
    echo "$1 engine logged a failed reset at $(date -u +%H:%M:%S); server restarted" >> resets.txt
    restart_server
  else
    echo "$1 reset with no failure logged at $(date -u +%H:%M:%S)" >> resets.txt
  fi
}

replay_load() {  # $1 window, $2 load, $3 output stem, $4 optional max seconds of arrivals
  cold_start "$3"
  curl -sf "$URL/metrics" > "metrics_before_${3#run_}.txt" || true
  python3 "$HERE/replay.py" --model "$MODEL" --load "$2" ${4:+--max-seconds "$4"} \
    --trace "$HERE/subsets/${1}_x${2}.jsonl" --out "$3.json"
  curl -sf "$URL/metrics" > "metrics_after_${3#run_}.txt" || true
  sync_results
}

start_server
curl -sf "$URL/v1/models" > server_info.json || true
grep -E "KV cache size|Maximum concurrency|allreduce|SymmMem" server_log.txt > server_kv.txt || true
sync_results
if [ "$MODE" = smoke ]; then
  for load in $(printf '%s\n' $LOADS | sort -g); do
    replay_load "$WINDOW" "$load" "probe_x${load}" 180
    verdict=0
    python3 "$HERE/register.py" probe "probe_x${load}.json" > "probe_verdict_x${load}.txt" || verdict=$?
    if [ "$verdict" -eq 2 ]; then
      echo "smoke FAILED at load $load: unusable probe (failed or short requests, or late sends)" >> events.txt
      exit 1
    elif [ "$verdict" -ne 0 ]; then
      echo "probe stopped at load $load: it did not keep up" >> events.txt
      break
    fi
  done
  exit 0
fi
for load in $LOADS; do
  replay_load "$WINDOW" "$load" "run_x${load}"
done
first=$(printf '%s\n' $LOADS | sort -g | head -1)
replay_load "$WINDOW" "$first" repeat_first_load
for load in $EXTRA_LOADS; do
  if [ $(($(minutes_since_boot) + LOAD_MINUTES)) -ge "$STOP_MINUTES" ]; then
    echo "extra load $load skipped: it would not finish before the stop" >> events.txt
    continue
  fi
  replay_load "$EXTRA_WINDOW" "$load" "extra_${EXTRA_WINDOW}_x${load}"
done
