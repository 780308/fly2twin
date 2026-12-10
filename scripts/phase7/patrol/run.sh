#!/usr/bin/env bash
# Start a fresh Isaac Sim 5 Kit process with native CPU PhysX and no GPU device.
set -euo pipefail
here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(git -C "$here" rev-parse --show-toplevel)
package=$(realpath "${1:?usage: run.sh P0_PACKAGE EXPERIMENT_JSON NEW_OUTPUT_DIR [CASE ...]}")
plan=$(realpath "${2:?experiment JSON}")
out=$(realpath -m "${3:?new output directory}")
shift 3
image=${PHASE7_ISAAC_IMAGE:-isaac-sim-5.0.0-turbovnc:local}
mkdir "$out"
git -C "$repo" rev-parse HEAD > "$out/source_commit.txt"
git -C "$repo" status --short > "$out/source_status.txt"
docker image inspect "$image" --format '{{.ID}}' > "$out/isaac_image_id.txt"
cp -- "$plan" "$out/experiment.json"
{
    date -Iseconds
    uptime
    lscpu
    free -h
    df -h "$package" "$out"
    if command -v nvidia-smi >/dev/null; then
        nvidia-smi || true
    fi
} > "$out/resources_before.txt"
(
    cd "$repo"
    sha256sum -- scripts/phase7/patrol/*.py scripts/phase7/patrol/*.sh scripts/phase6/dynamics/*.py scripts/phase6/scenes/live_sensor.py
) > "$out/code.sha256"
container="fly2twin_phase7_patrol_$$"
cleanup() { docker stop --timeout 2 "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 143' SIGTERM
timeout --signal=TERM --kill-after=3 240 docker run --rm --name "$container" --runtime runc --network none \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e PYTHONDONTWRITEBYTECODE=1 -e PHASE7_PATROL_CHECK_FRAME_HOOK \
    -e "PHASE7_PATROL_CASES=$*" \
    --mount "type=bind,src=$package,dst=/package,readonly" \
    --mount "type=bind,src=$out,dst=/execution" \
    --mount "type=bind,src=$repo,dst=/repo,readonly" \
    --entrypoint /isaac-sim/kit/kit "$image" /repo/scripts/phase6/dynamics/cpu_physx.kit \
    --no-window --portable --portable-root /tmp/fly2twin_phase7_patrol \
    --exec /repo/scripts/phase7/patrol/kit_entry.py > "$out/kit.log" 2>&1
test -s "$out/status.json"
(
    cd "$out"
    sha256sum -- source_commit.txt source_status.txt isaac_image_id.txt code.sha256 experiment.json resources_before.txt status.json kit.log
    find . -mindepth 2 -type f -print0 | sort -z | xargs -0 sha256sum
) > "$out/artifacts.sha256"
