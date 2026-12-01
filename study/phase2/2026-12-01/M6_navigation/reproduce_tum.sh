#!/usr/bin/env bash
set -euo pipefail
m6_code=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
m6_repo=$(git -C "$m6_code" rev-parse --show-toplevel)
m6_projects=$(dirname "$m6_repo")
m6_run=$(realpath "${1:?existing run directory}")
m6_dataset="$m6_run/input/rgbd_dataset_freiburg1_room"
m6_cpu="$m6_projects/s20_work/method_baselines/environments/pgsr_r0/bin/python"
m6_native="$m6_projects/fly2twin_work/environment/native/bin/python"
export PYTHONPATH="$m6_repo" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
cd "$m6_repo"
case "${2:-survey}" in
  survey)
    /usr/bin/time -v -o "$m6_run/survey.time" "$m6_cpu" -B -u "$m6_code/tum_rgbd.py" "$m6_dataset" "$m6_run/survey"
    /usr/bin/time -v -o "$m6_run/recording.time" "$m6_cpu" -B -u "$m6_code/tum_rays.py" "$m6_run/survey" "$m6_run/recording"
    /usr/bin/time -v -o "$m6_run/occupancy.time" "$m6_native" -B -u "$m6_code/build_occupancy.py" \
      "$m6_run/recording" "$m6_run/occupancy_retry" --rgbd
    /usr/bin/time -v -o "$m6_run/path_tests.time" "$m6_native" -B -u "$m6_code/plan_routes.py" \
      "$m6_run/occupancy_retry" "$m6_run/path_tests" --compact
    ;;
  train)
    source "$m6_repo/scripts/truck/env.sh"
    "$m6_native" -B -u - "$m6_run" "$m6_code" <<'PY'
import importlib
from pathlib import Path
import sys

run, code = map(Path, sys.argv[1:])
gpu = importlib.import_module("study.phase2.2026-12-01.M4_gaussian.run_matrix")
gpu.run_stage(run, run, "gaussian_fit_reopen",
              [sys.executable, "-B", "-u", str(code / "tum_gaussian.py"), str(run / "survey"),
               str(run / "gaussian_result")], gpu=True)
PY
    ;;
  isaac)
    m6_sim="$m6_run/${3:-isaac}"
    mkdir "$m6_sim"
    docker image inspect nvcr.io/nvidia/isaac-sim:6.0.0 --format '{{.Id}}' > "$m6_sim/image_id.txt"
    docker run --rm --runtime runc --network none --user 0:0 \
      -e ACCEPT_EULA=Y -e LD_LIBRARY_PATH=/isaac-sim/kit -e NVIDIA_VISIBLE_DEVICES=void -e M6_SCENE=tum \
      --mount "type=bind,src=$m6_run,dst=/m6,readonly" --mount "type=bind,src=$m6_sim,dst=/m6_result" \
      --mount "type=bind,src=$m6_code,dst=/m6code,readonly" \
      --entrypoint /isaac-sim/kit/kit nvcr.io/nvidia/isaac-sim:6.0.0 /m6code/physx_m6_gaussian.kit \
      --allow-root --no-window --portable --portable-root /tmp/ftm6 --exec /m6code/isaac_navigation.py \
      > "$m6_sim/kit.log" 2>&1
    ;;
  *) exit 2 ;;
esac
