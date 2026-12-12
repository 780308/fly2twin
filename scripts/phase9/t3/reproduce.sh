#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$repo"
source scripts/truck/env.sh

mode=${1:?render-cpu, render-gpu, score, publish or train required}
label=${2:?supply a unique t3_ run label}
[[ "$label" =~ ^t3_[[:alnum:]_]+$ ]] || exit 2
p9="$FLY2TWIN_WORK/phase9_20261211"
supplement="$FLY2TWIN_WORK/phase9_completion_20261211"
survey="$FLY2TWIN_WORK/phase2_20261201/m6_public_rgbd_01/survey"
base="$repo/study/phase9/2026-12-11/P0_tum_3dgs/configs/protocol.json"
protocol="$repo/study/phase9/2026-12-11/supplement/t3/protocol.json"
frozen="$supplement/t3_holdout_001"
t0="$survey/registered_rgbd_tsdf.ply"
t2="$p9/visual_t2_001/export"
t3="$supplement/${3:-t3_fit_001}/export"
cpu="$repo/../s20_work/method_baselines/environments/pgsr_r0/bin/python"
gpu="$FLY2TWIN_WORK/environment/native/bin/python"
source_inputs=(--input "$base" --input "${protocol%/*}/holdout_freeze_receipt.json"
    --input "${protocol%/*}/extra_91_frames.csv" --input "$frozen/frames.csv" --input "$frozen/survey.npz"
    --input "$survey/frames.csv" --input "$survey/survey.npz" --input "$survey/survey.json"
    --input "$repo/scripts/phase9/t3/reproduce.sh" --input "$repo/scripts/phase9/t3/render_holdouts.py")

render() {
    local python=$1 floor=$2 arm=$3 model=$4
    shift 4
    local output="$supplement/${label}_${arm,,}"
    local model_inputs=()
    if [[ "$arm" == T0 ]]; then
        model_inputs=(--input "$model")
    else
        model_inputs=(--input "$model/gaussians.ply" --input "$model/cloud.ply" --input "$model/cameras.npz"
            --input "$model/scene.json" --input "$model/../identity.json")
    fi
    "$python" -m scripts.phase9.visual.record --config "$protocol" --min-gpu-mib "$floor" \
        "${source_inputs[@]}" "${model_inputs[@]}" "$output" "$python" -u -m scripts.phase9.t3.render_holdouts \
        "$survey" "$frozen" "$model" "$output" "$base" "$protocol" "$arm" "$@"
}

case "$mode" in
    render-cpu)
        render "$cpu" 0 T0 "$t0"
        ;;
    render-gpu)
        render "$gpu" 2000 T3 "$t3" --legacy
        render "$gpu" 2000 T2 "$t2"
        ;;
    score)
        renders=("$supplement/${label}_t0" "$supplement/${label}_t2" "$supplement/${label}_t3")
        history=("$p9/visual_t0_render_001" "$p9/visual_t2_render_001")
        receipts=()
        for inputs in "${renders[@]}" "${history[@]}"; do
            receipts+=(--input "$inputs/render_receipt.json")
        done
        out="$supplement/${label}_score"
        "$cpu" -m scripts.phase9.visual.record --config "$protocol" "${source_inputs[@]}" "${receipts[@]}" \
            --input "$repo/scripts/phase9/t3/score_holdouts.py" --input "$t0" \
            "$out" "$cpu" -u -m scripts.phase9.t3.score_holdouts "$survey" "$frozen" "$out" "$base" "$protocol" \
            --renders "${renders[@]}" --history "${history[@]}"
        ;;
    publish)
        score_dir="$supplement/${label}_score"
        out="$supplement/${label}_viewer"
        portable="$supplement/${label}_portable"
        if [[ -e "$portable" ]]; then
            echo "Portable output already exists at $portable" >&2
            exit 1
        fi
        "$cpu" -m scripts.phase9.visual.record --config "$protocol" "${source_inputs[@]}" \
            --input "$score_dir/evaluation.json" --input "$score_dir/metrics.csv" --input "$score_dir/per_frame.csv" \
            --input "$t2/scene.json" --input "$t3/scene.json" --input "$repo/scripts/phase9/t3/publish.py" \
            --input "$repo/scripts/phase9/t3/gallery.html" "$out" "$cpu" -u -m scripts.phase9.t3.publish \
            "$score_dir" "$out" "$portable" "$base" "$frozen" "$(command -v ffmpeg)" "$(command -v ffprobe)" \
            /usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc --models "$t2" "$t3" \
            --renders "$supplement/${label}_t2" "$supplement/${label}_t3"
        ;;
    train)
        out="$supplement/$label"
        "$gpu" -m scripts.phase9.visual.record --config "$protocol" --min-gpu-mib 3300 \
            --input "$base" --input "$survey/survey.npz" --input "$p9/visual_prepare_001/T2.npz" \
            --input "$t2/../train/config.json" --input "$t2/../train/frame_sequence.npy" \
            --input "$repo/scripts/phase9/t3/train_metric.py" "$out" "$gpu" -u -m scripts.phase9.t3.train_metric \
            "$survey" "$p9/visual_prepare_001" "$out" "$t2/.." "$base" "$protocol"
        ;;
    *)
        exit 2
        ;;
esac
