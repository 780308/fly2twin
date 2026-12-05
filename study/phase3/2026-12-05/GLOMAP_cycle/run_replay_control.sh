#!/usr/bin/env bash
set -eu
p3_dir=$(cd "$(dirname "$0")" && pwd)
p3_repo=$(cd "$p3_dir/../../../.." && pwd)
p3_work=$(cd "$p3_repo/../fly2twin_work" && pwd)
p3_root="$p3_work/phase3_20261205"
p3_main=${1:?pass the main p3_ run ID}
p3_run_id=${2:?pass a unique control p3_ run ID}
[[ "$p3_main" =~ ^p3_[0-9A-Za-z_-]+$ && "$p3_run_id" =~ ^p3_[0-9A-Za-z_-]+$ ]]
p3_out="$p3_root/$p3_run_id"
mkdir "$p3_out"
export PYTHONPATH="$p3_repo:$p3_work/phase2_20261201/m2_trace_01/plot_packages"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$p3_out/mpl"
export CUDA_VISIBLE_DEVICES=""
p3_started=$(date -u +%FT%TZ)
p3_exit=0
timeout 5400 "$p3_work/environment/native/bin/python" -B "$p3_dir/replay_control.py"     "$p3_root/$p3_main" "$p3_out" > "$p3_out/control.stdout" 2> "$p3_out/control.stderr" || p3_exit=$?
p3_ended=$(date -u +%FT%TZ)
printf 'stage,start_utc,end_utc,exit_code,stdout,stderr\n' > "$p3_out/run_receipts.csv"
printf 'uniform_public_replay,%s,%s,%s,control.stdout,control.stderr\n' "$p3_started" "$p3_ended" "$p3_exit" >> "$p3_out/run_receipts.csv"
printf '%s\n' "$p3_exit" > "$p3_out/exit_code.txt"
(
    cd "$p3_out"
    find . -type f ! -name 'artifacts.sha256' -print0 | sort -z | xargs -0 sha256sum > artifacts.sha256
)
exit "$p3_exit"
