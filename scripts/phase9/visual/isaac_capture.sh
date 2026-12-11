#!/usr/bin/env bash
set -euo pipefail

phase9_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
phase9_package=$(realpath "${1:?combined Gaussian package required}")
phase9_motion=$(realpath "${2:?reference dry-run directory required}")
phase9_camera=$(realpath "${3:?scouted camera directory required}")
phase9_output=$(realpath -m "${4:?fresh native capture directory required}")
phase9_graphics="$phase9_repo/../fly2twin_work/phase2_20261201/m6_public_rgbd_01/isaac_graphics_580142"
phase9_gaussian_image=nvcr.io/nvidia/isaac-sim:6.0.0
mkdir "$phase9_output"
docker image inspect "$phase9_gaussian_image" --format '{{.Id}}' > "$phase9_output/isaac_image_id.txt"
nvidia-smi -i 0 > "$phase9_output/gpu_before.txt"
phase9_free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( phase9_free < ${PHASE9_T2_MIN_GPU_MIB:-4100} )); then
    echo "Gaussian renderer GPU gate: $phase9_free MiB free" >&2
    exit 1
fi
phase9_container="fly2twin_t2_gaussian_$$"
cleanup() { docker stop --timeout 2 "$phase9_container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 143' SIGTERM
timeout --signal=TERM --kill-after=4 480 docker run --rm --name "$phase9_container" --gpus '"device=0"' \
    --network none --user 0:0 -e ACCEPT_EULA=Y -e PYTHONDONTWRITEBYTECODE=1 \
    -e NVIDIA_DRIVER_CAPABILITIES=all -e LD_LIBRARY_PATH=/graphics:/isaac-sim/kit \
    -e PHASE9_T2_DIRECT_CAPTURE -e PHASE9_T2_HALF_RESOLUTION \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e "PHASE9_CAPTURE_OWNER=$(id -u):$(id -g)" \
    --mount "type=bind,src=$phase9_graphics,dst=/graphics,readonly" \
    --mount "type=bind,src=$phase9_graphics/nvoptix.bin,dst=/usr/share/nvidia/nvoptix.bin,readonly" \
    --mount "type=bind,src=$phase9_repo/scripts,dst=/scripts,readonly" \
    --mount "type=bind,src=$phase9_package,dst=/package,readonly" \
    --mount "type=bind,src=$phase9_motion,dst=/inputs,readonly" \
    --mount "type=bind,src=$phase9_camera,dst=/camera,readonly" \
    --mount "type=bind,src=$phase9_output,dst=/execution" \
    --entrypoint /bin/bash "$phase9_gaussian_image" -c '
        status=0
        /isaac-sim/kit/kit /scripts/phase9/visual/isaac_capture.kit --allow-root --no-window \
            --portable --portable-root /tmp/f2t_native_gaussian --/log/level=warn \
            --exec /scripts/phase9/visual/isaac_capture.py || status=$?
        find /execution -mindepth 1 -user root -exec chown "$PHASE9_CAPTURE_OWNER" {} +
        exit "$status"
    ' > "$phase9_output/kit.log" 2>&1
test -s "$phase9_output/capture_receipt.json"
