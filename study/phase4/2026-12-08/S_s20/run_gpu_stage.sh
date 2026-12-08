#!/usr/bin/env bash
set -euo pipefail

stage="${1:?expected train, evaluate, walkthrough, or decode}"
arm="${2:?expected S55 or S80}"
run="${3:?expected absolute run directory}"
case "$arm" in
    S55|S80) ;;
    *) exit 2 ;;
esac
here="$(cd "$(dirname "$0")" && pwd)"
report="${4:-$here}"
repo="$(git -C "$here" rev-parse --show-toplevel)"
work="$(dirname "$repo")/fly2twin_work"
source "$work/environment/activate.sh"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$repo:$work/environment/truck/metrics"
export TORCH_HOME="$work/models/torch"
export TORCH_EXTENSIONS_DIR="$run/torch_extensions"
mkdir -p "$run/$arm/process"
dest="$run/$arm/process"
if [[ -e "$dest/${stage}.status" ]]; then
    printf 'Stage receipt already exists: %s\n' "$dest/${stage}.status" >&2
    exit 2
fi

case "$stage" in
    train) command=(python -u "$here/train_ablation.py" "$arm" --run "$run" --report "$report") ;;
    evaluate|walkthrough|decode) command=(python -u "$here/evaluate_ablation.py" "$stage" "$arm" --run "$run") ;;
    *) exit 2 ;;
esac
gpu_query=(nvidia-smi -i 0 --query-gpu=name,uuid,driver_version,memory.total,memory.used,memory.free,temperature.gpu --format=csv)
if [[ "$stage" != decode ]]; then
    exec 9>"$work/environment/continuation/gpu.lock"
    flock -x 9
    "${gpu_query[@]}" > "$dest/${stage}.gpu_before.csv"
fi
{
    printf 'started_utc=%s\n' "$(date -u +%FT%TZ)"
    printf 'command='
    printf '%q ' "${command[@]}"
    printf '\n'
} > "$dest/${stage}.status"
set +e
"${command[@]}" > "$dest/${stage}.log" 2>&1
code=$?
set -e
printf 'finished_utc=%s\nexit_code=%s\n' "$(date -u +%FT%TZ)" "$code" >> "$dest/${stage}.status"
if [[ "$stage" != decode ]]; then
    "${gpu_query[@]}" > "$dest/${stage}.gpu_after.csv"
fi
exit "$code"
