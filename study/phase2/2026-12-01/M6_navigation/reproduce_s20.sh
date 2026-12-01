#!/usr/bin/env bash
set -euo pipefail
m6_dir=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
m6_repo=$(git -C "$m6_dir" rev-parse --show-toplevel)
m6_projects=$(dirname "$m6_repo")
m6_run=$(realpath -m "${1:?fresh run directory}")
m6_capture=/data/dongxianghong/datasets/s20/s20_core_v0.1/captures/s20_indoor_floor9_20260729
m6_variant=${2:-high}
case "$m6_variant" in
  high) m6_window=cal_dev_high_excitation; m6_lio_arm=high_excitation_B_official_mid360_conditional_prior ;;
  low) m6_window=cal_dev_low_excitation_stress; m6_lio_arm=low_excitation_stress_B_official_mid360_conditional_prior ;;
  *) exit 2 ;;
esac
m6_bag="$m6_capture/windows/$m6_window/raw.bag"
m6_lio="$m6_projects/s20_work/calibration_runs/s20_s3_fastlio_fixed_dev_20260913T041214Z/$m6_lio_arm"
m6_ros="$m6_projects/s20_work/floor9_minimal_scene_pilot/environment/bin/python"
m6_native="$m6_projects/fly2twin_work/environment/native/bin/python"
export PYTHONPATH="$m6_repo" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
mkdir "$m6_run"
exec > >(tee "$m6_run/replay.log") 2>&1
git -C "$m6_repo" rev-parse HEAD > "$m6_run/source_commit.txt"
sha256sum "$m6_bag" "$m6_capture/metadata/calibration.yaml" "$m6_lio/records/consumer_topics.bag" \
    "$m6_lio/Log/pos_log.txt" "$m6_lio/records/resolved_params.yaml" > "$m6_run/inputs.sha256"
"$m6_ros" -B "$m6_dir/read_recording.py" "$m6_bag" "$m6_lio" "$m6_run/recording"
if [[ "$m6_variant" == high ]]; then
    "$m6_native" -B "$m6_dir/build_occupancy.py" "$m6_run/recording" "$m6_run/occupancy_retry"
    "$m6_native" -B "$m6_dir/plan_routes.py" "$m6_run/occupancy_retry" "$m6_run/path_tests"
    mkdir "$m6_run/isaac"
    docker run --rm --runtime runc --network none --user "$(id -u):$(id -g)" \
        -e NVIDIA_VISIBLE_DEVICES=void --mount "type=bind,src=$m6_run,dst=/m6,readonly" \
        --mount "type=bind,src=$m6_run/isaac,dst=/m6_result" \
        --mount "type=bind,src=$m6_dir,dst=/m6code,readonly" --entrypoint /isaac-sim/kit/kit \
        isaac-sim-5.0.0-turbovnc:local /m6code/physx_m6.kit --no-window --portable --portable-root /tmp/ftm6 \
        --exec /m6code/isaac_navigation.py > "$m6_run/isaac/kit.log" 2>&1
fi
"$m6_ros" -B "$m6_dir/extract_rgb.py" "$m6_bag" "$m6_capture/metadata/calibration.yaml" "$m6_run/visual"
"$m6_ros" -B "$m6_dir/camera_clock.py" "$m6_run/visual" "$m6_run/recording/rays.npz" "$m6_run/visual_clock"
"$m6_native" -B "$m6_dir/visual_sfm.py" "$m6_run/visual" "$m6_run/visual_sfm"
"$m6_native" -B "$m6_dir/score_visual_alignment.py" "$m6_run/visual" "$m6_run/visual_clock" "$m6_run/visual_sfm" \
    "$m6_run/recording/rays.npz" "$m6_run/visual_alignment"
"$m6_native" -B "$m6_dir/external_ba.py" "$m6_run/visual" "$m6_run/visual_clock" "$m6_run/visual_sfm" \
    "$m6_run/recording/rays.npz" "$m6_run/visual_ba"
"$m6_native" -B "$m6_dir/score_visual_alignment.py" "$m6_run/visual" "$m6_run/visual_clock" "$m6_run/visual_sfm" \
    "$m6_run/recording/rays.npz" "$m6_run/visual_ba_alignment" --metric-ba "$m6_run/visual_ba"
