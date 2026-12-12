#!/usr/bin/env bash
# Run one serial GPU segment, then queue its fixed-camera measurements on CPU.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$repo"
source scripts/truck/env.sh
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
arm=${1:?R1, H1, H2 or D1}
seed=${2:?training seed}
until=${3:?end iteration}
shift 3
work="$FLY2TWIN_WORK/phase10_tum_quality_20261212/run_001/training"
gpu="$FLY2TWIN_WORK/environment/native/bin/python"
run="$work/${arm}-seed${seed}"
mkdir -p "$run"
nvidia-smi --query-gpu=memory.free,memory.used,utilization.gpu --format=csv,noheader >> "$run/gpu-before-segment.csv"
resume=()
seed_path=()
flags=()
if [[ -f "$run/restart.pt" ]]; then
    resume=(--resume "$run/restart.pt")
fi
if [[ "$arm" == H2 ]]; then
    seed_path=(--seed-path "$work/independent_init/H2.npz")
fi
if [[ "${1:-}" == h2-init ]]; then
    seed_path=(--seed-path "$work/independent_init/H2.npz")
    shift
fi
if ((until > 30000)); then
    flags=(--extend)
fi
keep=("$@")
if ((${#keep[@]})); then
    flags+=(--keep "${keep[@]}")
fi
transient=()
if [[ "${PHASE10_KEEP_SMALL_CHECKPOINTS:-1}" == 0 && "$arm" != R1 ]]; then
    for step in "${keep[@]}"; do
        printf -v id '%06d' "$step"
        if ((step % 5000 != 0)) && ((step != until)) && [[ ! -e "$run/checkpoint_$id.pt" ]]; then
            transient+=("$id")
        fi
    done
fi
printf -v date_id '%06d' "$until"
if [[ ! -f "$run/segment_$date_id.json" && ! -f "$run/checkpoint_$date_id.pt" ]]; then
    "$gpu" -u -m scripts.phase10.training.fit train "$arm" "$run" --cap 1500000 --seed "$seed" \
        --until "$until" "${resume[@]}" "${seed_path[@]}" "${flags[@]}" >> "$work/${arm}-seed${seed}.log" 2>&1
fi
score_pids=()
for step in "${keep[@]}" "$until"; do
    printf -v id '%06d' "$step"
    sample=()
    if ((step % 5000 != 0)) && [[ "$arm" != R1 ]]; then
        sample=(--small)
    fi
    if [[ -f "$run/score_$id/evaluation.json" ]]; then
        continue
    fi
    if [[ ! -f "$run/dev_$id/render_receipt.json" ]]; then
        "$gpu" -u -m scripts.phase10.training.render_dev "$arm" "$run/dev_$id" \
            --model "$run/checkpoint_$id.pt" "${sample[@]}" > "$work/${arm}-seed${seed}-render-$id.log" 2>&1
    fi
    "$gpu" -u -m scripts.phase10.training.score_dev "$arm" "$run/dev_$id" "$run/score_$id" \
        > "$work/${arm}-seed${seed}-score-$id.log" 2>&1 &
    score_pids+=("$!")
done
touch "$run/gpu_complete_$date_id"
for job in "${score_pids[@]}"; do
    wait "$job"
done
for id in "${transient[@]}"; do
    if [[ -f "$run/dev_$id/render_receipt.json" && -f "$run/score_$id/evaluation.json" ]]; then
        rm -f "$run/checkpoint_$id.pt"
    fi
done
