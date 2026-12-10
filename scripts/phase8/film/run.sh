#!/usr/bin/env bash
# Execute one fresh Isaac Sim process with an immutable asset package.
set -euo pipefail

here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(git -C "$here" rev-parse --show-toplevel)
work=${PHASE8_WORK_ROOT:-$(dirname "$repo")/fly2twin_work}
image=${PHASE8_ISAAC_IMAGE:-isaac-sim-5.0.0-turbovnc:local}
graphics=${PHASE8_NVIDIA_GRAPHICS:-$work/phase2_20261201/m6_public_rgbd_01/isaac_graphics_580142}
stage=$(realpath "${1:?usage: run.sh STAGE MODE OUTPUT}")
mode=${2:?Provide preview, short, rehearsal, or record}
output=$(realpath -m "${3:?Provide a new output directory}")

case "$mode" in
    preview|short|rehearsal|record) ;;
    *) printf 'Unknown mode %s\n' "$mode" >&2; exit 1 ;;
esac
test -f "$stage"
mkdir "$output"
nvidia-smi -i 0 > "$output/gpu_before.txt"
if [[ "$mode" == preview || "$mode" == record ]]; then
    test -f "$graphics/libGLX_nvidia.so.0"
    test -f "$graphics/nvoptix.bin"
    available=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( available < ${PHASE8_MIN_GPU_MIB:-6000} )); then
        printf 'GPU 0 has %s MiB available.\n' "$available" >&2
        exit 1
    fi
    device=(--gpus '"device=0"' -e NVIDIA_DRIVER_CAPABILITIES=all -e LD_LIBRARY_PATH=/graphics:/isaac-sim/kit
        --mount "type=bind,src=$graphics,dst=/graphics,readonly"
        --mount "type=bind,src=$graphics/nvoptix.bin,dst=/usr/share/nvidia/nvoptix.bin,readonly")
    kit=/scripts/phase7/video/capture.kit
else
    device=(--runtime runc -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
    kit=/scripts/phase6/dynamics/cpu_physx.kit
fi
df -h "$output" > "$output/storage_before.txt"
git -C "$repo" rev-parse HEAD > "$output/source_commit.txt"
git -C "$repo" status --short > "$output/source_status.txt"
docker image inspect "$image" --format '{{.ID}}' > "$output/isaac_image_id.txt"
(cd "$repo" && find scripts/phase6/dynamics scripts/phase7/{patrol,video} scripts/phase8/film \
    -type f \( -name '*.py' -o -name '*.kit' -o -name '*.sh' -o -name '*.json' \) -print0 \
    | sort -z | xargs -0 sha256sum) > "$output/code.sha256"
config=$(realpath "${PHASE8_FILM_CONFIG:-$here/config.json}")

container="fly2twin_phase8_film_$$"
cleanup() { docker stop --timeout 2 "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 143' SIGTERM
timeout --signal=TERM --kill-after=4 "${PHASE8_CAPTURE_TIMEOUT_S:-2400}" \
    docker run --rm --name "$container" "${device[@]}" --network none --user 0:0 \
    -e ACCEPT_EULA=Y -e PYTHONDONTWRITEBYTECODE=1 -e "PHASE8_KIT=$kit" \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
    -e "PHASE8_MODE=$mode" -e "PHASE8_STAGE=$(basename "$stage")" \
    -e "PHASE8_CAPTURE_OWNER=$(id -u):$(id -g)" \
    --mount "type=bind,src=$repo/scripts,dst=/scripts,readonly" \
    --mount "type=bind,src=$(dirname "$stage"),dst=/package,readonly" \
    --mount "type=bind,src=$output,dst=/execution" \
    --mount "type=bind,src=$config,dst=/film_config.json,readonly" \
    --entrypoint /bin/bash "$image" -c '
        status=0
        /isaac-sim/kit/kit "$PHASE8_KIT" --allow-root --no-window --portable \
            --portable-root /tmp/fly2twin_phase8 --/app/name=Fly2TwinRealRoom \
            --/log/level=warn --exec /scripts/phase8/film/run.py || status=$?
        find /execution -mindepth 1 -user root -exec chown "$PHASE8_CAPTURE_OWNER" {} +
        exit "$status"
    ' > "$output/kit.log" 2>&1
if [[ "$mode" == preview ]]; then
    test -s "$output/preview_receipt.json"
else
    test -s "$output/physics_validation.json"
fi
