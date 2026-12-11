#!/usr/bin/env bash
# Replay CPU sensor experiments into a new run root; paths follow the project layout.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
cd "$repo"
export FLY2TWIN_PHASE9_WORK=$(realpath -m "${1:?supply a new Phase IX working directory}")
r=$FLY2TWIN_PHASE9_WORK
mkdir "$r"
exec > >(tee "$r/replay.log") 2>&1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
s=$(realpath ../s20_work)
w=$(realpath ../fly2twin_work)
ros="$s/floor9_minimal_scene_pilot/environment/bin/python"
cal=/data/dongxianghong/datasets/s20/s20_core_v0.1/captures/s20_outdoor1_20260730
stage=study/phase3/2026-12-05/S20_calibration/run_stage.sh
floor="$r/s20_replay_001"
mkdir "$floor" "$r/outdoor_inventory_001"
for win in high low; do bash "$stage" audit "$win" "$floor"; done
bash "$stage" metadata all "$floor"
for win in high low; do bash "$stage" observations "$win" "$floor"; done
bash "$stage" interpolation all "$floor"
for win in high low; do bash "$stage" fit "$win" "$floor"; done
bash "$stage" cross all "$floor"
for win in high low; do bash "$stage" score "$win" "$floor"; done
"$ros" -B scripts/phase6/teaching/audit_outdoor1.py "$cal" "$r/outdoor_inventory_001/sensor_inventory.csv" --visual-overlap \
  study/phase4/2026-12-08/S_s20/frame_manifest.csv study/phase5/2026-12-08/P1_s20_rgb_coverage/candidate_frames.csv \
  "$s/calibration_runs/s20_s3_outdoor1_validation_twoarm_20260913T153000Z/run_manifest.json" "$r/outdoor_inventory_001/overlap.json"
(
  # Historical conda activation shell fragments do not support nounset.
  set +u
  source scripts/truck/env.sh
  export PYTHONPATH="$repo:$w/environment/truck/depth/python"
  "$w/environment/native/bin/python" -Bu scripts/phase9/sensors/vggt_windows.py "$r/vggt_001"
)
"$ros" -Bu scripts/phase9/sensors/outdoor_rtk.py "$r/outdoor_rtk_001"
o="$r/outdoor_lio_001"
mkdir -p "$o"/{ros,Log,PCD}
runner="$s/calibration_runs/s20_s3_outdoor1_validation_twoarm_20260913T153000Z/provenance/runner_postrun_snapshot.sh"
cfg="$s/calibration_runs/s20_s3_floor9_validation_twoarm_20260913T063000Z/B_fastlio_official_mid360_conditional_prior/params.yaml"
bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc --unshare-pid --die-with-parent --tmpfs /tmp \
  --bind "$o" "$o" --bind "$o/Log" "$s/fast_lio_backend/FAST_LIO/Log" --bind "$o/PCD" "$s/fast_lio_backend/FAST_LIO/PCD" \
  --setenv ROS_HOME "$o/ros" --chdir "$o" bash "$runner" B "$cal/windows/cal_build_01/raw.bag" "$o" "$cfg"
"$ros" -Bu scripts/phase9/sensors/outdoor_alignment.py "$r/outdoor_align_001"
"$ros" -Bu scripts/phase9/sensors/outdoor_map.py "$r/outdoor_map_002"
