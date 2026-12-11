#!/usr/bin/env bash
set -euo pipefail

phase9_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$phase9_repo"
source scripts/truck/env.sh

phase9_label="${1:?set a new run label, such as visual_repro_001}"
if [[ ! "$phase9_label" =~ ^visual_[[:alnum:]_]+$ ]]; then
    echo "Run label must start with visual_ and contain letters, digits or underscores" >&2
    exit 2
fi
phase9_base="$FLY2TWIN_WORK/phase9_20261211"
phase9_survey="$FLY2TWIN_WORK/phase2_20261201/m6_public_rgbd_01/survey"
phase9_config="$PWD/study/phase9/2026-12-11/P0_tum_3dgs/configs/protocol.json"
phase9_cpu="$PWD/../s20_work/method_baselines/environments/pgsr_r0/bin/python"
phase9_init="$phase9_base/${phase9_label}_prepare"
mkdir -p "$phase9_base"
python -m scripts.phase9.visual.record --config "$phase9_config" \
    --input "$phase9_survey/frames.csv" --input "$phase9_survey/survey.npz" \
    --input "$phase9_survey/registered_rgbd_tsdf.ply" --input "$phase9_survey/../room_from_validated_ranges.tgz" \
    "$phase9_init" python -u -m scripts.phase9.visual.initialize "$phase9_survey" "$phase9_init" "$phase9_config"

for phase9_arm in T1 T2; do
    phase9_lower="${phase9_arm,,}"
    phase9_smoke="${phase9_label}_${phase9_lower}_smoke"
    bash scripts/phase9/visual/run_fit.sh "$phase9_init" "$phase9_arm" smoke "$phase9_smoke"
    bash scripts/phase9/visual/run_render.sh "$phase9_arm" smoke "${phase9_smoke}_render" "$phase9_base/$phase9_smoke/export"
done
bash scripts/phase9/visual/run_render.sh T0 formal "${phase9_label}_t0_render"
for phase9_arm in T1 T2; do
    phase9_lower="${phase9_arm,,}"
    phase9_formal="${phase9_label}_${phase9_lower}"
    bash scripts/phase9/visual/run_fit.sh "$phase9_init" "$phase9_arm" formal "$phase9_formal"
    bash scripts/phase9/visual/run_render.sh "$phase9_arm" formal "${phase9_formal}_render" "$phase9_base/$phase9_formal/export"
done

phase9_t1="$phase9_base/${phase9_label}_t1/export"
phase9_t2="$phase9_base/${phase9_label}_t2/export"
phase9_renders=("$phase9_base/${phase9_label}_t0_render" "$phase9_base/${phase9_label}_t1_render" "$phase9_base/${phase9_label}_t2_render")
phase9_inputs=(--input "$phase9_init/raw_inputs.sha256")
for phase9_render in "${phase9_renders[@]}"; do
    phase9_inputs+=(--input "$phase9_render/render_receipt.json")
done
phase9_eval="$phase9_base/${phase9_label}_score"
python -m scripts.phase9.visual.record --config "$phase9_config" "${phase9_inputs[@]}" "$phase9_eval" \
    python -u -m scripts.phase9.visual.score "$phase9_survey" "$phase9_eval" "$phase9_config" \
    --renders "${phase9_renders[@]}" --models "$phase9_survey/registered_rgbd_tsdf.ply" "$phase9_t1/gaussians.ply" "$phase9_t2/gaussians.ply"
phase9_geom="$phase9_base/${phase9_label}_geometry"
"$phase9_cpu" -m scripts.phase9.visual.record --config "$phase9_config" "${phase9_inputs[@]}" "$phase9_geom" \
    "$phase9_cpu" -u -m scripts.phase9.visual.geometry "$phase9_survey" "$phase9_geom" "$phase9_config" --renders "${phase9_renders[@]}"

phase9_preview="$phase9_base/${phase9_label}_preview"
python -m scripts.phase9.visual.record --config "$phase9_config" --input "$phase9_eval/metrics.csv" \
    --input "$phase9_t1/scene.json" --input "$phase9_t2/scene.json" "$phase9_preview" \
    python -m scripts.phase9.visual.preview "$phase9_eval" "$phase9_preview" "$phase9_t1" "$phase9_t2"
phase9_spz="$phase9_base/${phase9_label}_spz"
python -m scripts.phase9.visual.record --config "$phase9_config" --input "$phase9_t1/gaussians.ply" \
    --input "$phase9_t2/gaussians.ply" "$phase9_spz" python -m scripts.phase9.visual.encode_spz "$phase9_spz" "$phase9_t1" "$phase9_t2"
