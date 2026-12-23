#!/usr/bin/env bash
set -euo pipefail
lock=$1
minimum_mib=$2
shift 2
exec flock -x -w 20 "$lock" bash -c '
set -euo pipefail
minimum_mib=$1
shift
nvidia-smi -i 0 --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader
free_mib=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free_mib < minimum_mib )); then
    printf "GPU admission failed: %s MiB free, require %s MiB\n" "$free_mib" "$minimum_mib" >&2
    exit 75
fi
printf "GPU command PID %s\n" "$$"
exec env CUDA_VISIBLE_DEVICES=0 "$@"
' vr-gate "$minimum_mib" "$@"
