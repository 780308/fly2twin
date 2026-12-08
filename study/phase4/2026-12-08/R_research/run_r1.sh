#!/usr/bin/env bash
set -euo pipefail

phase_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
project_root=$(dirname "$phase_root")
work_root="$project_root/fly2twin_work"
run_dir="$work_root/phase4_20261208/r1_truck_01"
history="$work_root/phase2_20261201/m4_production_d_01"
module="study/phase4/2026-12-08/R_research"
stage=$1
mkdir -p "$run_dir"
cd "$phase_root"
source scripts/truck/env.sh
trap 'rc=$?; printf "%s\n" "$rc" > "$run_dir/$stage.rc"; date -Is > "$run_dir/$stage.end"' EXIT
date -Is > "$run_dir/$stage.start"

case "$stage" in
    labels)
        /usr/bin/time -v -o "$run_dir/$stage.time" python -u "$module/region_labels.py" "$history" "$run_dir" > "$run_dir/$stage.log" 2>&1
        ;;
    reopen)
        lock="$work_root/environment/continuation/gpu.lock"
        exec 9>"$lock"
        flock -x 9
        nvidia-smi --query-gpu=timestamp,name,uuid,memory.used,memory.free,temperature.gpu --format=csv > "$run_dir/gpu_at_admission.csv"
        nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name,used_gpu_memory --format=csv > "$run_dir/gpu_apps_at_admission.csv"
        /usr/bin/time -v -o "$run_dir/$stage.time" python -u "$module/reopen_models.py" "$history" "$run_dir/reopened" > "$run_dir/$stage.log" 2>&1
        nvidia-smi --query-gpu=timestamp,name,uuid,memory.used,memory.free,temperature.gpu --format=csv > "$run_dir/gpu_at_end.csv"
        ;;
    summarize)
        /usr/bin/time -v -o "$run_dir/$stage.time" "$project_root/s20_work/vidmap_s20_pilot/environment/vidmap-py310/bin/python" -u "$module/summarize_regions.py" "$run_dir" "$module" > "$run_dir/$stage.log" 2>&1
        ;;
    *)
        exit 2
        ;;
esac
