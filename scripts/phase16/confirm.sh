#!/bin/bash
# Re-run an interrupted stage with a new operations prefix. Existing verified products are immutable.
set -euo pipefail
cd "$(dirname "$0")/../.."
P="$(dirname "$PWD")"
R="$P/fly2twin_work/phase16_localization_retrieval"
C="$P/s20_work/method_baselines/environments/pgsr_r0/bin/python"
F="$P/fly2twin_work/phase15_task_real2sim"
U="$P/fly2twin_work/phase12_tum_real2sim_20261217/fixed/software/usd_python"
export PYTHONPATH="$U" PYTHONDONTWRITEBYTECODE=1
b="$(git log -n 1 --format=%H -- study/phase16/evidence/locks/confirmation.json)"
test -n "$b"
prefix="${1:-new_001}"
run_stage() {
    local step="$1" module="$2"
    shift 2
    "$R/job" "${prefix}_${step}" "$C" -B -m "scripts.phase16.$module" "$@"
}
run_stage release holdout_release --freeze-commit "$b" --geometry "$R/room/geometry_holdout_001" \
    --source "$F/room/prep_001/source/skokloster-castle.glb" --out "$R/room/holdout_confirm_001"
args=(--run confirm_001 --split confirm)
# Separate anonymous CPU jobs. Exactly one GPU stream, checked between shards.
run_stage alex room_rank "${args[@]}" --descriptor AlexNet
run_stage netvlad room_rank "${args[@]}" --descriptor NetVLAD &
rank_pid=$!
run_stage sift full "${args[@]}" --tool SIFT &
sift_pid=$!
run_stage x full "${args[@]}" --tool X
wait "$sift_pid"
wait "$rank_pid"
run_stage choice room_cases "${args[@]}" --world
run_stage score score --scene room --run confirm_001
