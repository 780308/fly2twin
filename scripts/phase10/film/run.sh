#!/usr/bin/env bash
# Run one native recording in the frozen Isaac Sim 5 image.
set -euo pipefail

here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(git -C "$here" rev-parse --show-toplevel)
work=${PHASE10_WORK_ROOT:-$(dirname "$repo")/fly2twin_work}
image=${PHASE10_ISAAC_IMAGE:-isaac-sim-5.0.0-turbovnc:local}
graphics=${PHASE10_NVIDIA_GRAPHICS:-$work/phase2_20261201/m6_public_rgbd_01/isaac_graphics_580142}
stage=$(realpath "${1:?Provide scene.usda}")
mode=${2:?Provide pilot, preview, record, record-only, production, or dev}
output=$(realpath -m "${3:?Provide a new output directory}")
config=$(realpath "${4:?Provide camera_plan.json and dev_plan.json directory}")
arm=${5:?Provide the arm label}
cache=$(realpath -m "${PHASE10_ISAAC_CACHE:-$config/isaac5_cache}")
case "$mode" in pilot|preview|record|record-only|production|dev) ;; *) exit 2 ;; esac
test -f "$stage" && test -f "$config/camera_plan.json" && test -f "$config/dev_plan.json"
test -f "$graphics/libGLX_nvidia.so.0" && test -f "$graphics/nvoptix.bin"
mkdir "$output"
mkdir -p "$cache"
nvidia-smi -i 0 > "$output/gpu_before.txt"
available=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( available < ${PHASE10_MIN_GPU_MIB:-4100} )); then
    printf 'GPU 0 has %s MiB available.\n' "$available" >&2
    exit 1
fi
df -h "$output" > "$output/storage_before.txt"
git -C "$repo" rev-parse HEAD > "$output/source_commit.txt"
git -C "$repo" status --short > "$output/source_status.txt"
docker image inspect "$image" --format '{{.ID}}' > "$output/isaac_image_id.txt"
(cd "$repo" && find scripts/phase7/{patrol,video} scripts/phase8/film scripts/phase10/film \
    -type f \( -name '*.py' -o -name '*.kit' -o -name '*.sh' \) -print0 \
    | sort -z | xargs -0 sha256sum) > "$output/code.sha256"
date -u --iso-8601=seconds > "$output/start_utc.txt"
printf "%q " "$0" "$@" > "$output/command.sh"
container="fly2twin_phase10_film_$$"
cleanup() { docker stop --timeout 2 "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 143' SIGTERM
timeout --signal=TERM --kill-after=4 "${PHASE10_CAPTURE_TIMEOUT_S:-2400}" \
    docker run --rm --name "$container" --gpus '"device=0"' --network none --user 0:0 \
    --label "fly2twin.phase12=${FLY2TWIN_PHASE12_JOB:-unset}" \
    -e NVIDIA_DRIVER_CAPABILITIES=all -e LD_LIBRARY_PATH=/graphics:/isaac-sim/kit \
    -e ACCEPT_EULA=Y -e PYTHONDONTWRITEBYTECODE=1 \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
    -e "PHASE10_FILM_MODE=$mode" -e "PHASE10_STAGE=$(basename "$stage")" -e "PHASE10_ARM=$arm" \
    -e "PHASE10_CAPTURE_OWNER=$(id -u):$(id -g)" \
    --mount "type=bind,src=$graphics,dst=/graphics,readonly" \
    --mount "type=bind,src=$graphics/nvoptix.bin,dst=/usr/share/nvidia/nvoptix.bin,readonly" \
    --mount "type=bind,src=$repo/scripts,dst=/scripts,readonly" \
    --mount "type=bind,src=$(dirname "$stage"),dst=/package,readonly" \
    --mount "type=bind,src=$config,dst=/film,readonly" \
    --mount "type=bind,src=$cache,dst=/isaac_cache" \
    --mount "type=bind,src=$output,dst=/execution" \
    --entrypoint /bin/bash "$image" -c '
        status=0
        /isaac-sim/kit/kit /scripts/phase7/video/capture.kit --allow-root --no-window --portable \
            --portable-root /isaac_cache --/app/name=Fly2TwinPhaseXFilm --/rtx/post/aa/op=4 \
            --/app/renderer/resolution/width=640 --/app/renderer/resolution/height=480 \
            --/log/level=warn --exec /scripts/phase10/film/record.py || status=$?
        find /execution -mindepth 1 -user root -exec chown "$PHASE10_CAPTURE_OWNER" {} +
        exit "$status"
    ' > "$output/kit.log" 2>&1
date -u --iso-8601=seconds > "$output/end_utc.txt"
if [[ "$mode" == dev ]]; then
    test -s "$output/development_capture.json"
else
    test -s "$output/capture_receipt.json"
fi
