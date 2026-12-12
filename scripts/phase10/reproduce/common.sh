#!/usr/bin/env bash
set -euo pipefail
phase10_repo=${FLY2TWIN_PHASE10_REPO:-/home/dongxianghong/projects/fly2twin_phase10_20261212}
phase10_entry_dir=$(pwd)
phase10_path() { if [[ $1 = /* ]]; then realpath -m "$1"; else realpath -m "$phase10_entry_dir/$1"; fi; }
cd "$phase10_repo"
source scripts/truck/env.sh
phase10_run="$FLY2TWIN_WORK/phase10_tum_quality_20261212/run_001"
phase10_delivery=$(phase10_path "${PHASE10_DELIVERY:-$phase10_run/phase10_delivery}")
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
phase10_training="$phase10_run/training"
phase10_base="$FLY2TWIN_WORK/phase9_completion_20261211/native_t0_package_002"
phase10_survey="$FLY2TWIN_WORK/phase2_20261201/m6_public_rgbd_01/survey"
phase10_python="$FLY2TWIN_WORK/environment/native/bin/python"
phase10_cpu="$phase10_repo/../s20_work/method_baselines/environments/pgsr_r0/bin/python"
phase10_request="$phase10_delivery/evidence/selected_config.json"
phase10_get() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$phase10_request" "$1"; }
