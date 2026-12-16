#!/usr/bin/env bash
# Launch the L40S calibration (README.md here) with your own AWS credentials.
# experiments/aws/launch.py runs only the simulator matrix on CPU instances (CPU torch, a 60 GB
# disk, no GPU driver), so this script launches the GPU instances.
#   bash experiments/calibration/launch.sh check
#       who you are, the AMI, prices, the G and VT vCPU quotas and a dry run of each launch.
#       Launches nothing. The only write is the bucket test object, deleted again.
#   bash experiments/calibration/launch.sh smoke
#       probe loads on both boxes with 3-minute windows (60-minute stop), to set the full loads
#   bash experiments/calibration/launch.sh full
#       the loads in the committed registration.json (register.py) plus the repeat on both
#       boxes, coder on the 4-GPU box if time allows
#   bash experiments/calibration/launch.sh status
#       every instance this checkout launched (ledger in dataset/windows/calibration/launches.tsv),
#       and the most each can cost: minutes since launch, capped at its stop, times the hourly price
#   bash experiments/calibration/launch.sh collect smoke|full
#       copy the results to experiments/calibration/measured/<date>-<mode>/
# AWS_PROFILE must name the calibration account's profile. The script refuses to guess.
# BUCKET defaults to hbfplus-runs-<account>. PROFILE_NAME (instance role, default hbfplus-box) or
# PROFILE_ARN, PROJECT_TAG (default hbfplus), REGION (default us-east-1). BOX=1gpu or 4gpu launches
# one box. MARKET_4GPU (default on-demand: a spot interruption would cost the whole run) and
# MARKET_1GPU (default spot). PROBE_LOADS_* override the smoke probe. A paid run comes from a
# committed tree. Every launch is refused when the full stop-time cost of every ledgered launch
# plus the new boxes' bound would pass BUDGET (default 50 dollars), and a lock keeps two shells
# from checking and launching at once.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${AWS_PROFILE:?set AWS_PROFILE to the profile of the calibration account, for example AWS_PROFILE=<profile> bash $0 check}"
export AWS_PROFILE
REGION="${REGION:-us-east-1}"
MODE="${1:?usage: launch.sh check|smoke|full|status|collect}"
TAG="${PROJECT_TAG:-hbfplus}"
BOXES="${BOX:-1gpu 4gpu}"
PROFILE_NAME="${PROFILE_NAME:-hbfplus-box}"
MARKET_4GPU="${MARKET_4GPU:-on-demand}"
MARKET_1GPU="${MARKET_1GPU:-spot}"
PROBE_LOADS_1GPU="${PROBE_LOADS_1GPU:-0.1 0.2 0.3 0.4 0.6}"
PROBE_LOADS_4GPU="${PROBE_LOADS_4GPU:-0.05 0.1 0.25 0.5 0.8}"
: "${LOADS_1GPU:=}" "${LOADS_4GPU:=}"
AMI_PARAM=/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id
SPOT='MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}'
SUBSETS="${SUBSETS:-dataset/windows/calibration}"
KIT_FILES="experiments/calibration/on_instance.sh experiments/calibration/engines.env
  experiments/calibration/replay.py experiments/calibration/loads.py experiments/calibration/allreduce.py
  experiments/calibration/compare.py experiments/calibration/register.py experiments/summarize.py"
if [ -n "${PROFILE_ARN:-}" ]; then PROFILE="Arn=$PROFILE_ARN"; else PROFILE="Name=$PROFILE_NAME"; fi

instance_type() { [ "$1" = 4gpu ] && echo g6e.12xlarge || echo g6e.xlarge; }
hourly() { [ "$1" = g6e.12xlarge ] && echo 10.49264 || echo 1.861; }  # AWS on-demand price list, us-east-1
vcpus() { [ "$1" = 4gpu ] && echo 48 || echo 4; }
market() { [ "$1" = 4gpu ] && echo "$MARKET_4GPU" || echo "$MARKET_1GPU"; }
registered_loads() {  # $1 box: the loads in registration.json, formatted as the subset names are
  python3 -c 'import json, sys; print(" ".join(f"{x:g}" for x in json.load(open(sys.argv[1]))["boxes"][sys.argv[2]]["loads"]))' \
    experiments/calibration/registration.json "$1" 2>/dev/null || true
}
full_loads() {
  local given
  given=$([ "$1" = 4gpu ] && echo "$LOADS_4GPU" || echo "$LOADS_1GPU")
  if [ -n "$given" ]; then echo "$given"; else registered_loads "$1"; fi
}
probe_loads() { [ "$1" = 4gpu ] && echo "$PROBE_LOADS_4GPU" || echo "$PROBE_LOADS_1GPU"; }
# Stops run from boot (the user data sets them before anything else). At on-demand prices the
# worst case is smoke 60/60 x (10.49264 + 1.861) = $12.35 plus full 160/60 x 10.49264 +
# 140/60 x 1.861 = $32.32, so $44.68 of compute, leaving about $5 of the $50 for storage,
# transfer and the minutes shutdown takes.
stop_minutes() {
  if [ "$2" = smoke ]; then echo 60; elif [ "$1" = 4gpu ]; then echo 160; else echo 140; fi
}
BUDGET="${BUDGET:-50}"
# One line per launch: epoch seconds, instance id, type, box, mode, stop minutes, hourly price.
LEDGER="$SUBSETS/launches.tsv"
spent_bound() {  # the most every ledgered instance can have cost: minutes since launch, capped at its stop
  [ -f "$LEDGER" ] || { echo 0; return; }
  awk -F'\t' -v now="$(date +%s)" '{ m = (now - $1) / 60; if (m > $6) m = $6; s += m / 60 * $7 } END { printf "%.2f\n", s + 0 }' "$LEDGER"
}
committed_bound() {  # what the budget reserves: every ledgered launch at its full stop time
  # A launch still running can cost up to its stop, so reserving its elapsed minutes alone would
  # let overlapping launches pass the budget together.
  [ -f "$LEDGER" ] || { echo 0; return; }
  awk -F'\t' '{ s += $6 / 60 * $7 } END { printf "%.2f\n", s + 0 }' "$LEDGER"
}
launch_bound() {  # $1 mode: the most the boxes about to launch can cost
  local total=0 box
  for box in $BOXES; do
    total=$(awk -v t="$total" -v m="$(stop_minutes "$box" "$1")" -v p="$(hourly "$(instance_type "$box")")" 'BEGIN { printf "%.2f", t + m / 60 * p }')
  done
  echo "$total"
}
verify_subsets() {  # $1 mode: the request sets on disk are the manifest's (and registration's) files
  local box loads flag="" against="the manifest"
  if [ "$1" = full ]; then flag=--registration; against="the manifest and registration.json"; fi
  for box in $BOXES; do
    if [ "$1" = smoke ]; then loads="$(probe_loads "$box")"; else loads="$(full_loads "$box")"; fi
    # shellcheck disable=SC2086
    if python3 experiments/calibration/register.py verify --manifest "$SUBSETS/traceA_w0_manifest.json" \
      --box "$box" --loads $loads $flag; then
      pass "subsets $box: $loads match $against"
    else
      fail "subsets $box: $loads do not verify" "rerun loads.py for these loads (README.md, Prepare) and register.py write for a full run"
    fi
  done
}
account() { aws sts get-caller-identity --query Account --output text; }
# The AMI's public SSM parameter, or, for a user without ssm:GetParameter, the newest image of
# the same name from ec2:DescribeImages.
AMI_NAME='Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)*'
find_ami() {
  aws ssm get-parameter --region "$REGION" --name "$AMI_PARAM" --query Parameter.Value --output text 2>/dev/null ||
    aws ec2 describe-images --region "$REGION" --owners amazon \
      --filters "Name=name,Values=$AMI_NAME" "Name=state,Values=available" "Name=architecture,Values=x86_64" \
      --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text 2>/dev/null || true
}

# RI_ARGS: the run-instances arguments for box $1 in mode $2. The dry run sends the same list.
plan_launch() {
  local box="$1" run_mode="$2" box_loads extra=""
  if [ "$run_mode" = smoke ]; then box_loads="$(probe_loads "$box")"; else box_loads="$(full_loads "$box")"; fi
  if [ -z "$box_loads" ]; then echo "set LOADS_1GPU and LOADS_4GPU (README.md registers them)" >&2; exit 1; fi
  if [ "$run_mode" = full ] && [ "$box" = 4gpu ] && [ -n "${EXTRA_LOADS_4GPU:-}" ]; then
    extra="EXTRA_WINDOW=coder_w0 EXTRA_LOADS=\"$EXTRA_LOADS_4GPU\""
  fi
  RESULTS="s3://$BUCKET/hbf-plus/calibration/$(date +%Y-%m-%d)-$run_mode/$box"
  AMI="${AMI:-$(find_ami)}"
  rm -f "${UD:-}" && UD=$(mktemp)
  cat > "$UD" <<EOF
#!/bin/bash
shutdown -h +$(stop_minutes "$box" "$run_mode")
mkdir -p /opt/calib && cd /opt/calib
aws s3 cp --recursive $KIT/ kit/ || { aws s3 cp /var/log/cloud-init-output.log $RESULTS/kit_download_failed.txt; shutdown -h now; }
BOX=$box MODE=$run_mode LOADS="$box_loads" STOP_MINUTES=$(stop_minutes "$box" "$run_mode") $extra RESULTS_S3=$RESULTS bash kit/on_instance.sh > run_log.txt 2>&1
EOF
  RI_ARGS=(--region "$REGION" --image-id "$AMI" --instance-type "$(instance_type "$box")")
  if [ "$(market "$box")" = spot ]; then RI_ARGS+=(--instance-market-options "$SPOT"); fi
  RI_ARGS+=(--instance-initiated-shutdown-behavior terminate --iam-instance-profile "$PROFILE"
    --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=200,VolumeType=gp3,DeleteOnTermination=true}'
    --user-data "file://$UD"
    --tag-specifications "ResourceType=instance,Tags=[{Key=project,Value=$TAG},{Key=run,Value=hbf-plus-calibration-$box-$run_mode},{Key=Name,Value=hbf-plus-calibration-$box-$run_mode}]"
    --query 'Instances[0].[InstanceId,InstanceLifecycle,State.Name]' --output text)
}
trap 'rm -f "${UD:-}"' EXIT

FAILS=0
pass() { echo "PASS  $1"; }
fail() { echo "FAIL  $1"; echo "      what to do: $2"; FAILS=$((FAILS + 1)); }

preflight_launch() {  # $1 box
  local out
  if [ -z "$AMI" ] || [ "$AMI" = None ]; then fail "launch: no AMI from $AMI_PARAM" "set AMI=<image id>"; return 0; fi
  out=$(aws ec2 run-instances "${RI_ARGS[@]}" --dry-run 2>&1) || true
  case "$out" in
    *DryRunOperation*) pass "launch $1: dry run permitted ($(instance_type "$1"), $(market "$1"), AMI $AMI)" ;;
    *) fail "launch $1: dry run refused: $out" "check PROJECT_TAG, PROFILE_NAME and REGION" ;;
  esac
}

preflight_bucket() {
  local url sent got
  url="s3://$BUCKET/hbf-plus/calibration/preflight-$(date -u +%Y%m%dT%H%M%SZ).txt"
  sent=$(mktemp) && got=$(mktemp)
  echo "hbf-plus calibration preflight $$-$RANDOM" > "$sent"
  if aws s3 cp --only-show-errors "$sent" "$url" && aws s3 cp --only-show-errors "$url" "$got" && cmp -s "$sent" "$got"; then
    pass "bucket: wrote and read back $url"
  else
    fail "bucket: cannot write and read back $url" "check BUCKET and S3 permissions for these credentials and the role"
  fi
  aws s3 rm --only-show-errors "$url" || true
  rm -f "$sent" "$got"
}

preflight_quota() {  # each market's G and VT vCPU quota against the boxes that use it
  local out want have label
  out=$(aws service-quotas list-service-quotas --region "$REGION" --service-code ec2 \
    --query "Quotas[?contains(QuotaName, 'G and VT')].[QuotaName,Value]" --output text 2>&1) || true
  for want in spot on-demand; do
    local need=0
    for box in $BOXES; do [ "$(market "$box")" = "$want" ] && need=$((need + $(vcpus "$box"))); done
    [ "$need" -eq 0 ] && continue
    label=$([ "$want" = spot ] && echo Spot || echo On-Demand)
    have=$(awk -F'\t' -v m="$label" '$1 ~ m && !n { print $NF; n = 1 }' <<< "$out")
    if [ -n "$have" ] && awk -v v="$have" -v n="$need" 'BEGIN { exit !(v + 0 >= n) }'; then
      pass "quota: $label G and VT vCPUs $have, at least $need"
    else
      fail "quota: $label G and VT vCPUs ${have:-not found}, below $need" \
        "request at least $need in Service Quotas (EC2, $label G and VT instances)"
    fi
  done
}

BUCKET="${BUCKET:-}"
if [ -z "$BUCKET" ] && [ "$MODE" != status ]; then BUCKET="hbfplus-runs-$(account)"; fi
KIT="s3://$BUCKET/hbf-plus/calibration/kit-$(git rev-parse --short HEAD)"
case "$MODE" in
check)
  aws sts get-caller-identity --output table
  for box in $BOXES; do
    aws ec2 describe-spot-price-history --region "$REGION" --instance-types "$(instance_type "$box")" \
      --product-descriptions Linux/UNIX --max-items 4 --query 'SpotPriceHistory[].[AvailabilityZone,SpotPrice]' --output table || true
    plan_launch "$box" smoke
    preflight_launch "$box"
  done
  preflight_bucket
  preflight_quota
  verify_subsets smoke
  echo "preflight: $FAILS FAIL"
  echo "spend bound so far $(spent_bound) dollars, $(committed_bound) reserved at full stop times; a smoke adds at most $(launch_bound smoke), a full at most $(launch_bound full)"
  [ "$FAILS" -eq 0 ]
  ;;
smoke|full)
  if [ -n "$(git status --porcelain experiments/calibration data/clusters data/models)" ]; then
    echo "commit experiments/calibration first: paid runs come from a committed tree" >&2; exit 1
  fi
  for box in $BOXES; do plan_launch "$box" "$MODE"; preflight_launch "$box"; done
  preflight_bucket
  preflight_quota
  verify_subsets "$MODE"
  LOCK="$LEDGER.lock"
  if ! mkdir "$LOCK" 2>/dev/null; then
    echo "another launch holds $LOCK: wait for it, or remove the folder if no launch is running" >&2; exit 1
  fi
  trap 'rm -f "${UD:-}"; rmdir "$LOCK" 2>/dev/null || true' EXIT
  reserved=$(committed_bound) && adding=$(launch_bound "$MODE")
  if awk -v s="$reserved" -v a="$adding" -v b="$BUDGET" 'BEGIN { exit !(s + a > b) }'; then
    fail "budget: $reserved dollars reserved for earlier launches, plus $adding for this $MODE, passes $BUDGET" "raise BUDGET deliberately"
  fi
  if [ "$FAILS" -gt 0 ]; then echo "preflight: $FAILS FAIL. Nothing uploaded, nothing launched." >&2; exit 1; fi
  for f in $KIT_FILES; do aws s3 cp --only-show-errors "$f" "$KIT/"; done
  aws s3 cp --only-show-errors --recursive "$SUBSETS" "$KIT/subsets/"
  for box in $BOXES; do
    plan_launch "$box" "$MODE"
    read -r id lifecycle state < <(aws ec2 run-instances "${RI_ARGS[@]}")
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$id" "$(instance_type "$box")" "$box" "$MODE" \
      "$(stop_minutes "$box" "$MODE")" "$(hourly "$(instance_type "$box")")" >> "$LEDGER"
    echo "launched $box $MODE: $id ${lifecycle:-on-demand} $state; results land in $RESULTS; the box powers off within $(stop_minutes "$box" "$MODE") minutes of boot"
  done
  ;;
status)
  [ -f "$LEDGER" ] || { echo "no launches recorded in $LEDGER"; exit 0; }
  while IFS=$'\t' read -r launched id type box run_mode stop price; do
    state=$(aws ec2 describe-instances --region "$REGION" --instance-ids "$id" \
      --query 'Reservations[0].Instances[0].State.Name' --output text 2>/dev/null || echo gone)
    awk -v id="$id" -v t="$type" -v b="$box" -v r="$run_mode" -v st="$state" -v l="$launched" -v s="$stop" -v p="$price" -v now="$(date +%s)" \
      'BEGIN { m = (now - l) / 60; if (m > s) m = s; printf "%s %s %s %s %s: at most %d min, %.2f dollars at on-demand prices\n", id, b, r, t, st, m, m / 60 * p }'
  done < "$LEDGER"
  echo "total at most $(spent_bound) of $BUDGET dollars"
  ;;
collect)
  RUN="${2:?usage: launch.sh collect smoke|full}"
  DATE="${DATE:-$(date +%Y-%m-%d)}"
  aws s3 cp --recursive "s3://$BUCKET/hbf-plus/calibration/$DATE-$RUN" "experiments/calibration/measured/$DATE-$RUN/"
  ;;
*)
  echo "usage: launch.sh check|smoke|full|status|collect" >&2; exit 2
  ;;
esac
