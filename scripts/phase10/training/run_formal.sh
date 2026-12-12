#!/usr/bin/env bash
# Run GPU phases serially and allow already rendered plates to score on CPU.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$repo"
source scripts/truck/env.sh
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
work="$FLY2TWIN_WORK/phase10_tum_quality_20261212/run_001/training"
gpu="$FLY2TWIN_WORK/environment/native/bin/python"
runners=()

start_segment() {
    local arm=$1 seed=$2 steps=$3 id pid
    printf -v id '%06d' "$steps"
    bash scripts/phase10/training/run_segment.sh "$@" &
    pid=$!
    runners+=("$pid")
    until [[ -f "$work/${arm}-seed${seed}/gpu_complete_$id" ]]; do
        if ! kill -0 "$pid" 2>/dev/null; then
            wait "$pid"
            echo "Exit without GPU completion for $arm $seed $steps" >&2
            exit 1
        fi
        sleep 2
    done
}

replay="$work/replay_warm"
if [[ ! -f "$replay/verify.json" ]]; then
    "$gpu" -u -m scripts.phase10.training.fit train H1 "$replay/continuous" --cap 1500000 \
        --until 610 --keep 595 > "$work/replay-warm-continuous.log" 2>&1
    "$gpu" -u -m scripts.phase10.training.fit train H1 "$replay/restarted" --cap 1500000 \
        --until 610 --resume "$replay/continuous/checkpoint_000595.pt" > "$work/replay-warm-restarted.log" 2>&1
    "$gpu" -u -m scripts.phase10.training.verify_resume "$replay/continuous/checkpoint_000610.pt" \
        "$replay/continuous/checkpoint_000595.pt" "$replay/restarted/checkpoint_000610.pt" "$replay/verify.json" &
    runners+=("$!")
fi

increments=(12000 14000 15000 16000 18000 20000 22000 24000 25000 26000 28000)
start_segment H1 42 30000 "${increments[@]}"
start_segment H2 42 30000 "${increments[@]}"
start_segment D1 42 10000 h2-init 2000 4000 5000 6000 8000
touch "$work/formal_gpu_complete"
status=0
for runner in "${runners[@]}"; do
    wait "$runner" || status=1
done
exit "$status"
