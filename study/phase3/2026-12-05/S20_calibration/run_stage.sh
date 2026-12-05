#!/usr/bin/env bash
set -eu
where=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(git -C "$where" rev-parse --show-toplevel)
projects=$(dirname "$repo")
stage=${1:?stage}
window=${2:?high or low, or all for cross}
run=$(realpath "${3:?existing output directory}")
export PYTHONPATH="$where:$repo/study/phase2/2026-12-01/M6_navigation"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
ros="$projects/s20_work/floor9_minimal_scene_pilot/environment/bin/python"
native="$projects/fly2twin_work/environment/native/bin/python"
case "$stage" in
  audit) exe="$ros"; script=audit_clock.py ;;
  metadata) exe="$ros"; script=audit_capture_metadata.py ;;
  observations) exe="$native"; script=observations.py ;;
  interpolation) exe="$native"; script=interpolation_train.py ;;
  fit) exe="$native"; script=calibration_fit.py ;;
  cross) exe="$native"; script=cross_check.py ;;
  score) exe="$native"; script=evaluate_binding.py ;;
  *) exit 2 ;;
esac
label="$stage-$window"
stamp=$(date -u +%Y%m%dT%H%M%S%N)
log="$run/logs/$label-$stamp"
mkdir -p "$run/logs"
{
  printf 'started_utc=%s\n' "$(date -u +%FT%TZ)"
  printf 'source_commit=%s\n' "$(git -C "$repo" rev-parse HEAD)"
  printf 'lio_checkout_commit=%s\n' "$(git -C "$projects/s20_work/fast_lio_backend/FAST_LIO" rev-parse HEAD)"
  git -C "$projects/s20_work/fast_lio_backend/FAST_LIO" status --short
  sha256sum "$where/"*.py "$where/run_stage.sh" "$repo/study/phase2/2026-12-01/M6_navigation/"{camera_clock,read_recording,extract_rgb,score_visual_alignment}.py
  sha256sum "$projects/s20_work/fast_lio_backend/FAST_LIO/src/"{laserMapping.cpp,IMU_Processing.hpp,preprocess.cpp}
  "$exe" -B -c 'import sys, scipy, numpy, cv2, importlib.metadata as m; print(sys.version); print("SciPy", scipy.__version__, "NumPy", numpy.__version__, "OpenCV", cv2.__version__); print({d.metadata["Name"]: d.version for d in m.distributions() if d.metadata["Name"].lower() in {"rosbags", "pycolmap"}})'
  printf 'command='
  printf '%q ' "$exe" -B "$where/$script" "$window" "$run"
  printf '\n'
} > "$log.meta"
set +e
/usr/bin/time -v -o "$log.time" "$exe" -B "$where/$script" "$window" "$run" > "$log.stdout" 2> "$log.stderr"
rc=$?
set -e
printf 'finished_utc=%s\nexit_code=%s\n' "$(date -u +%FT%TZ)" "$rc" >> "$log.meta"
printf '%s %s\n' "$label" "$rc"
exit "$rc"
