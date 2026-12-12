#!/usr/bin/env bash
# Run one authorized GPU job at a time. Each mode can resume after a disconnect.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$repo"
source scripts/truck/env.sh
export PHASE10_KEEP_SMALL_CHECKPOINTS=0
work="$FLY2TWIN_WORK/phase10_tum_quality_20261212/run_001/training"
gpu="$FLY2TWIN_WORK/environment/native/bin/python"
mode=${1:?extend, seed43, export, or verify}

if [[ "$mode" != export ]]; then
    exec 9> "$work/finish_gpu.lock"
    flock -n 9
fi

run_segment() {
    bash scripts/phase10/training/run_segment.sh "$@"
}

seed_jobs=()
start_seed43_segment() {
    local stop=$1 id job
    printf -v id '%06d' "$stop"
    run_segment H2 43 "$@" &
    job=$!
    seed_jobs+=("$job")
    until [[ -f "$work/H2-seed43/gpu_complete_$id" ]]; do
        if ! kill -0 "$job" 2>/dev/null; then
            wait "$job"
            echo "Missing GPU completion for seed43 at $stop" >&2
            return 1
        fi
        sleep 2
    done
}

render() {
    local log=$1 arm=$2 output=$3
    shift 3
    if [[ ! -s "$output/render_receipt.json" ]]; then
        "$gpu" -u -m scripts.phase10.training.render_dev "$arm" "$output" "$@" > "$log" 2>&1
    fi
}

case "$mode" in
    extend)
        stop=${2:?endpoint 45000, 50000, 55000 or 60000}
        case "$stop" in
            45000|50000|55000|60000) ;;
            *) exit 2 ;;
        esac
        run_segment H2 42 "$stop" "$((stop - 3000))" "$((stop - 1000))"
        ;;
    seed43)
        stop=${2:-30000}
        case "$stop" in
            30000|35000|40000|45000|50000|55000|60000) ;;
            *) exit 2 ;;
        esac
        start_seed43_segment 10000 2000 4000 5000 6000 8000
        start_seed43_segment 20000 12000 14000 15000 16000 18000
        start_seed43_segment 30000 22000 24000 25000 26000 28000
        for ((next = 35000; next <= stop; next += 5000)); do
            start_seed43_segment "$next" "$((next - 3000))" "$((next - 1000))"
        done
        status=0
        for job in "${seed_jobs[@]}"; do
            wait "$job" || status=1
        done
        exit "$status"
        ;;
    export|verify)
        stop=${2:?selected iteration}
        printf -v id '%06d' "$stop"
        candidate="$work/H2-seed42"
        model="$candidate/model_$id"
        if [[ ! -s "$model/identity.json" ]]; then
            stage=$(mktemp -d "$candidate/.export_$id.XXXXXX")
            "$gpu" -u -m scripts.phase10.training.fit export "$candidate/checkpoint_$id.pt" "$stage/model" \
                --published-output "$model" \
                > "$work/H2-export-$id.log" 2>&1
            mv -T "$stage/model" "$model"
            rmdir "$stage"
        fi
        if [[ "$mode" == export ]]; then
            exit 0
        fi
        verification="$work/verification/$id"
        render "$work/H2-ply-readback-$id.log" H2 "$verification/ply_dev" --model "$model/export"
        render "$work/R0-train-diagnostics.log" R0 "$work/references/R0_train_diagnostics" \
            --train-ids 94 95 275 43 64 146 199 288 356
        render "$work/H2-train-diagnostics-$id.log" H2 "$verification/ply_train" --model "$model/export" \
            --train-ids 94 95 275 43 64 146 199 288 356
        ;;
    *) exit 2 ;;
esac
