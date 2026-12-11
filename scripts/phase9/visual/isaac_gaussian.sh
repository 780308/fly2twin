#!/usr/bin/env bash
set -euo pipefail

phase9_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
phase9_baseline=$(realpath "${1:?validated navigation package}")
phase9_export=$(realpath "${2:?T2 export directory}")
phase9_output=$(realpath -m "${3:?new composition output directory}")
phase9_gaussian_image=nvcr.io/nvidia/isaac-sim:6.0.0
mkdir "$phase9_output"
docker image inspect "$phase9_gaussian_image" --format '{{.Id}}' > "$phase9_output/isaac_image_id.txt"
timeout --signal=TERM --kill-after=4 120 docker run --rm --runtime runc --network none --user 0:0 \
    -e ACCEPT_EULA=Y -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 \
    -e LD_LIBRARY_PATH=/isaac-sim/kit -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
    -e "PHASE9_BASE_NAME=$(basename "$phase9_baseline")" -e "PHASE9_EXPORT_NAME=$(basename "$(dirname "$phase9_export")")" \
    -e "PHASE9_CAPTURE_OWNER=$(id -u):$(id -g)" \
    --mount "type=bind,src=$phase9_repo/scripts,dst=/scripts,readonly" \
    --mount "type=bind,src=$phase9_repo/study/phase2/2026-12-01/M6_navigation,dst=/historical,readonly" \
    --mount "type=bind,src=$phase9_baseline,dst=/baseline,readonly" \
    --mount "type=bind,src=$phase9_export,dst=/export,readonly" \
    --mount "type=bind,src=$phase9_output,dst=/execution" \
    --entrypoint /bin/bash "$phase9_gaussian_image" -c '
        status=0
        /isaac-sim/kit/kit /historical/physx_m6_gaussian.kit --allow-root --no-window \
            --portable --portable-root /tmp/f2t_gaussian_assemble --/log/level=warn \
            --exec /scripts/phase9/visual/isaac_gaussian.py || status=$?
        find /execution -mindepth 1 -user root -exec chown "$PHASE9_CAPTURE_OWNER" {} +
        exit "$status"
    ' > "$phase9_output/kit.log" 2>&1
test -s "$phase9_output/composition_receipt.json"
