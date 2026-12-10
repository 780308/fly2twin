#!/usr/bin/env bash
# Record an independent CPU PhysX + RTX viewport run into a new directory.
set -euo pipefail

here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(git -C "$here" rev-parse --show-toplevel)
work=${PHASE7_WORK_ROOT:-$(dirname "$repo")/fly2twin_work}
image=${PHASE7_ISAAC_IMAGE:-isaac-sim-5.0.0-turbovnc:local}
graphics=${PHASE7_NVIDIA_GRAPHICS:-$work/phase2_20261201/m6_public_rgbd_01/isaac_graphics_580142}
package=$(realpath "${1:?usage: run_capture.sh PACKAGE EXPERIMENT CASE VIEWS OUTPUT}")
experiment=$(realpath "${2:?Provide an experiment JSON path}")
case_id=${3:?Provide the case ID}
views=${4:?Provide comma-separated views from follow,top,robot,overview}
output=$(realpath -m "${5:?Provide a new run directory}")

test -f "$package/s20_patrol_scene.usdc"
test -f "$graphics/libGLX_nvidia.so.0"
test -f "$graphics/nvoptix.bin"
test -f "$experiment"
mkdir "$output"
nvidia-smi -i 0 > "$output/gpu_before.txt"
available=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if ((available < ${PHASE7_CAPTURE_MIN_GPU_MIB:-6000})); then
    printf 'GPU 0 has %s MiB available for the RTX viewport.\n' "$available" >&2
    exit 1
fi
free -h > "$output/memory_before.txt"
df -h "$output" > "$output/storage_before.txt"
git -C "$repo" rev-parse HEAD > "$output/source_commit.txt"
git -C "$repo" status --short > "$output/source_status.txt"
docker image inspect "$image" --format '{{.ID}}' > "$output/isaac_image_id.txt"
(cd "$repo" && find scripts/phase{6,7} -type f \( -name '*.py' -o -name '*.kit' -o -name '*.sh' \) -print0 \
    | sort -z | xargs -0 sha256sum) > "$output/code.sha256"

container="fly2twin_phase7_video_$$"
cleanup() { docker stop --timeout 2 "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 143' SIGTERM
timeout --signal=TERM --kill-after=4 "${PHASE7_CAPTURE_TIMEOUT_S:-2400}" \
    docker run --rm --name "$container" --gpus '"device=0"' --network none --user 0:0 \
    -e ACCEPT_EULA=Y -e NVIDIA_DRIVER_CAPABILITIES=all -e PYTHONDONTWRITEBYTECODE=1 \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e LD_LIBRARY_PATH=/phase7_graphics:/isaac-sim/kit \
    -e "PHASE7_CAPTURE_OWNER=$(id -u):$(id -g)" \
    -e "PHASE7_CAPTURE_CASE=$case_id" -e "PHASE7_CAPTURE_VIEWS=$views" \
    -e "PHASE7_CAPTURE_WIDTH=${PHASE7_CAPTURE_WIDTH:-1280}" \
    -e "PHASE7_CAPTURE_HEIGHT=${PHASE7_CAPTURE_HEIGHT:-720}" \
    -e "PHASE7_CAPTURE_FPS=${PHASE7_CAPTURE_FPS:-10}" \
    -e "PHASE7_CAPTURE_SMOKE_TICKS=${PHASE7_CAPTURE_SMOKE_TICKS:-0}" \
    --mount "type=bind,src=$repo/scripts,dst=/scripts,readonly" \
    --mount "type=bind,src=$experiment,dst=/experiment.json,readonly" \
    --mount "type=bind,src=$package,dst=/package,readonly" \
    --mount "type=bind,src=$output,dst=/execution" \
    --mount "type=bind,src=$graphics,dst=/phase7_graphics,readonly" \
    --mount "type=bind,src=$graphics/nvoptix.bin,dst=/usr/share/nvidia/nvoptix.bin,readonly" \
    --entrypoint /bin/bash "$image" -c '
        status=0
        /isaac-sim/kit/kit /scripts/phase7/video/capture.kit --allow-root --no-window --portable \
            --portable-root /tmp/fly2twin_phase7_video --exec /scripts/phase7/video/record.py || status=$?
        find /execution -mindepth 1 -user root -exec chown "$PHASE7_CAPTURE_OWNER" {} +
        exit "$status"
    ' > "$output/kit.log" 2>&1
test -s "$output/capture_receipt.json"
