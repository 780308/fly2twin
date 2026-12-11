#!/usr/bin/env bash
set -euo pipefail

phase9_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$phase9_repo"
source scripts/truck/env.sh

phase9_run="$FLY2TWIN_WORK/phase9_20261211"
phase9_survey="$FLY2TWIN_WORK/phase2_20261201/m6_public_rgbd_01/survey"
phase9_config="$PWD/study/phase9/2026-12-11/P0_tum_3dgs/configs/protocol.json"
phase9_arm="${1:?T0, T1 or T2 required}"
phase9_mode="${2:?smoke or formal required}"
phase9_output="$phase9_run/${3:?unique output run ID required}"
if [[ "$phase9_arm" == T0 ]]; then
    phase9_python="$PWD/../s20_work/method_baselines/environments/pgsr_r0/bin/python"
    phase9_model="$phase9_survey/registered_rgbd_tsdf.ply"
    phase9_model_inputs=(--input "$phase9_model")
    phase9_floor=0
else
    phase9_python="$FLY2TWIN_WORK/environment/native/bin/python"
    phase9_model=$(realpath "${4:?Gaussian export directory required}")
    phase9_model_inputs=(--input "$phase9_model/gaussians.ply" --input "$phase9_model/cameras.npz" --input "$phase9_model/scene.json")
    phase9_floor=2000
fi
"$phase9_python" -m scripts.phase9.visual.record --config "$phase9_config" \
    --min-gpu-mib "$phase9_floor" --input "$phase9_survey/frames.csv" --input "$phase9_survey/survey.npz" \
    "${phase9_model_inputs[@]}" "$phase9_output" "$phase9_python" -u -m scripts.phase9.visual.render_views \
    "$phase9_survey" "$phase9_model" "$phase9_output" "$phase9_config" "$phase9_arm" --mode "$phase9_mode"
