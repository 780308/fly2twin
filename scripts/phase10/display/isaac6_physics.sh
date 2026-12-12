#!/usr/bin/env bash
# New CPU-only low-speed control in the same Isaac 6 runtime as the particle probe.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
stage=$(realpath "${1:?TUM package stage}")
out=$(realpath -m "${2:?new output}")
mkdir "$out"
image=nvcr.io/nvidia/isaac-sim:6.0.0
docker image inspect "$image" --format '{{.ID}}' > "$out/image_id.txt"
date -u --iso-8601=seconds > "$out/start_utc.txt"
timeout 180 docker run --rm --runtime runc --network none --user 0:0 -e OWNER="$(id -u):$(id -g)" -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e ACCEPT_EULA=Y -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e PHASE9_MODE=dry -e PHASE9_ENGINE_VERSION=6.0.0 -e PHASE9_STAGE="$(basename "$stage")" -v "$repo/scripts:/scripts:ro" -v "$(dirname "$stage"):/package:ro" -v "$out:/execution" --entrypoint /bin/bash "$image" -c '
s=0
/isaac-sim/kit/kit /scripts/phase10/display/physics6.kit --allow-root --no-window --portable --portable-root /tmp/f2t_t0_physx --/log/file=/execution/engine.log --exec /scripts/phase9/navigation/run.py || s=$?
find /execution -mindepth 1 -user root -exec chown "$OWNER" {} +
exit $s' >"$out/kit.log" 2>&1
date -u --iso-8601=seconds > "$out/end_utc.txt"
test -f "$out/physics_validation.json"
