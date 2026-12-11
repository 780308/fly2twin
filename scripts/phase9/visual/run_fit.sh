#!/usr/bin/env bash
set -euo pipefail

phase9_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$phase9_repo"
source scripts/truck/env.sh

phase9_run="$FLY2TWIN_WORK/phase9_20261211"
phase9_survey="$FLY2TWIN_WORK/phase2_20261201/m6_public_rgbd_01/survey"
phase9_config="$PWD/study/phase9/2026-12-11/P0_tum_3dgs/configs/protocol.json"
phase9_init=$(realpath "${1:?initialization directory required}")
phase9_arm="${2:?T1 or T2 required}"
phase9_mode="${3:?smoke or formal required}"
phase9_output="$phase9_run/${4:?unique output run ID required}"
phase9_floor=2800
if [[ "$phase9_mode" == formal ]]; then
    phase9_floor=3900
fi
python -m scripts.phase9.visual.record --config "$phase9_config" \
    --min-gpu-mib "$phase9_floor" --input "$phase9_survey/frames.csv" --input "$phase9_survey/survey.npz" \
    --input "$phase9_init/$phase9_arm.npz" --input "$phase9_init/raw_inputs.sha256" \
    "$phase9_output" python -u -m scripts.phase9.visual.fit \
    "$phase9_survey" "$phase9_init" "$phase9_output" "$phase9_config" "$phase9_arm" "$phase9_mode"
