#!/usr/bin/env bash
# Replay the two local TUM cases in separate fresh Isaac processes.
set -euo pipefail
here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(git -C "$here" rev-parse --show-toplevel)
work=$(dirname "$repo")/fly2twin_work
out=$(realpath -m "${1:?usage: run.sh NEW_OUTPUT_DIR [TUM_PACKAGE] [S20_PACKAGE]}")
tum=$(realpath "${2:-$work/phase6_20261208/p2_exec_01}")
s20=$(realpath "${3:-$work/phase7_20261210/p0_s20_001}")
mkdir "$out"
for asset in model.json burger_dynamics.usda; do
    cmp "$tum/$asset" "$s20/$asset"
done
(cd "$tum" && sha256sum model.json burger_dynamics.usda dynamic_scene.usdc costmap.npz replay.json) > "$out/inputs.sha256"
for testcase in closed_loop narrow; do
    { date --iso-8601=seconds; uptime; free -h; df -h "$out"; nvidia-smi; } > "$out/resources_$testcase.txt"
    DYNAMICS_CASE="$testcase" "$repo/scripts/phase6/dynamics/run.sh" replay "$out/$testcase" "$tum/replay.json"
done
python3 "$here/verify.py" "$out" "$tum" "$s20"
