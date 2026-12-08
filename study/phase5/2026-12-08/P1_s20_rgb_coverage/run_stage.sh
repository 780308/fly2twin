#!/usr/bin/env bash
set -euo pipefail

stage="${1:?expected train, evaluate, walkthrough, or decode}"
arm="${2:?expected arm}"
run="${3:?expected absolute run directory}"
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(git -C "$here" rev-parse --show-toplevel)"
work="$(dirname "$repo")/fly2twin_work"
source "$work/environment/activate.sh"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$repo:$work/environment/truck/metrics"
export TORCH_HOME="$work/models/torch"
export TORCH_EXTENSIONS_DIR="$run/torch_extensions"
dest="$run/$arm/process"
mkdir -p "$dest" "$TORCH_EXTENSIONS_DIR"
if [[ -e "$dest/$stage.status" ]]; then
    printf 'Stage receipt already exists at %s\n' "$dest/$stage.status" >&2
    exit 2
fi
case "$stage" in
  train) command=(python -u "$here/train.py" "$arm" --run "$run");;
  evaluate|walkthrough|decode) command=(python -u "$here/evaluate.py" "$stage" "$arm" --run "$run");;
  *) exit 2;;
esac
if [[ "$stage" != decode ]]; then
    exec 9<"$work/environment/continuation/gpu.lock"
    flock -x 9
    {
        date -u
        nvidia-smi
        nvidia-smi --query-gpu=memory.free,temperature.gpu,utilization.gpu --format=csv
        free -h
        df -h "$run"
        nproc
        uptime
    } > "$dest/$stage.preflight.log"
    read -r free_mib temperature < <(nvidia-smi --query-gpu=memory.free,temperature.gpu --format=csv,noheader,nounits | tr -d ',')
    if (( free_mib < 8192 || temperature >= 80 )); then
        printf 'GPU resource admission failed free_mib=%d temperature=%d\n' "$free_mib" "$temperature" >&2
        exit 3
    fi
    if [[ ! -d "$TORCH_EXTENSIONS_DIR/gsplat_cuda" ]]; then
        cp -a "$work/phase4_20261208/s_ablation_01/torch_extensions/gsplat_cuda" "$TORCH_EXTENSIONS_DIR/"
    fi
fi
{
    printf 'started_utc=%s\ncommand=' "$(date -u +%FT%TZ)"
    printf '%q ' "${command[@]}"
    printf '\n'
} > "$dest/$stage.status"
set +e
"${command[@]}" > "$dest/$stage.log" 2>&1
code=$?
set -e
printf 'finished_utc=%s\nexit_code=%s\n' "$(date -u +%FT%TZ)" "$code" >> "$dest/$stage.status"
if [[ "$stage" != decode ]]; then
    nvidia-smi > "$dest/$stage.gpu_after.log"
fi
exit "$code"
