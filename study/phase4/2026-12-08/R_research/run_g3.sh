#!/usr/bin/env bash
set -euo pipefail

phase_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
project_root=$(dirname "$phase_root")
work_root="$project_root/fly2twin_work"
root="$work_root/phase4_20261208/r3_conflict_01"
r1="$work_root/phase4_20261208/r1_truck_01"
history="$work_root/phase2_20261201/m4_production_d_01"
module="study/phase4/2026-12-08/R_research"
stage=$1
seed=${2:-42}
mkdir -p "$root"
cd "$phase_root"
source scripts/truck/env.sh
key="$root/$stage-$seed"
monitor_pid=
finish() {
    rc=$?
    if [[ -n "$monitor_pid" ]]; then
        kill "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
    fi
    printf "%s\n" "$rc" > "$key.rc"
    date -Is > "$key.end"
}
trap finish EXIT
date -Is > "$key.start"

case "$stage" in
    prepare)
        /usr/bin/time -v -o "$key.check.time" python -u "$module/check_weighted_pearson.py" > "$key.check.log" 2>&1
        /usr/bin/time -v -o "$key.time" python -u "$module/fit_g3.py" prepare "$history" "$r1" "$root" > "$key.log" 2>&1
        ;;
    train|evaluate)
        lock="$work_root/environment/continuation/gpu.lock"
        exec 9>"$lock"
        flock -x 9
        nvidia-smi --query-gpu=timestamp,name,uuid,memory.used,memory.free,temperature.gpu,utilization.gpu --format=csv > "$key.gpu-start.csv"
        nvidia-smi --query-gpu=timestamp,name,uuid,memory.used,memory.free,temperature.gpu,utilization.gpu --format=csv -lms 1000 > "$key.gpu.csv" 9>&- &
        monitor_pid=$!
        /usr/bin/time -v -o "$key.time" python -u "$module/fit_g3.py" "$stage" "$history" "$r1" "$root" --seed "$seed" > "$key.log" 2>&1
        nvidia-smi --query-gpu=timestamp,name,uuid,memory.used,memory.free,temperature.gpu,utilization.gpu --format=csv > "$key.gpu-end.csv"
        ;;
    distance)
        /usr/bin/time -v -o "$key.time" python -u "$module/surface_distance.py" "$history" "$r1" "$root" --seed "$seed" > "$key.log" 2>&1
        ;;
    *)
        exit 2
        ;;
esac
