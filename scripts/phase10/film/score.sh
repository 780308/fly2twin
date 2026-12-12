#!/usr/bin/env bash
# Evaluate the preregistered known-dev captures on CPU.
set -euo pipefail

here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(git -C "$here" rev-parse --show-toplevel)
work=${PHASE10_WORK_ROOT:-$(dirname "$repo")/fly2twin_work}
run=$work/phase10_tum_quality_20261212/run_001
dataset=$work/phase2_20261201/m6_public_rgbd_01/input/rgbd_dataset_freiburg1_room
py=$(dirname "$repo")/s20_work/method_baselines/environments/pgsr_r0/bin/python
output=${1:?Provide a new score directory}

cd "$repo"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TORCH_HOME=$work/models/torch
export PYTHONPATH=$repo:$work/environment/truck/metrics${PYTHONPATH:+:$PYTHONPATH}
"$py" -u -m scripts.phase10.film.score_dev "${PHASE10_DEV_PLAN:-$run/film/dev_plan.json}" "$dataset" "$output" "${@:2}"
