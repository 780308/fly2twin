#!/usr/bin/env bash
set -euo pipefail
m6_code=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
m6_run=$(realpath "${1:?run with composed Isaac stage}")
m6_render="$m6_run/${2:-viewport}"
m6_graphics="$m6_run/isaac_graphics_580142"
test -f "$m6_graphics/libGLX_nvidia.so.0"
test -f "$m6_graphics/nvoptix.bin"
mkdir "$m6_render"
m6_name="fly2twin-m6-tum-view-$$"
m6_cleanup() {
    docker stop --timeout 2 "$m6_name" >/dev/null 2>&1 || true
}
trap m6_cleanup EXIT
trap 'exit 143' SIGTERM
timeout --signal=TERM --kill-after=3 135 docker run --rm --name "$m6_name" --gpus '"device=0"' \
    --network none --user 0:0 -e ACCEPT_EULA=Y -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e LD_LIBRARY_PATH=/m6_nvidia:/isaac-sim/kit --mount "type=bind,src=$m6_run,dst=/m6,readonly" \
    --mount "type=bind,src=$m6_graphics,dst=/m6_nvidia,readonly" \
    --mount "type=bind,src=$m6_graphics/nvoptix.bin,dst=/usr/share/nvidia/nvoptix.bin,readonly" \
    --mount "type=bind,src=$m6_render,dst=/m6_viewport" --mount "type=bind,src=$m6_code,dst=/m6code,readonly" \
    --entrypoint /isaac-sim/kit/kit nvcr.io/nvidia/isaac-sim:6.0.0 /m6code/tum_viewport.kit \
    --allow-root --no-window --portable --portable-root /tmp/ftm6render --exec /m6code/tum_viewport.py \
    > "$m6_render/kit.log" 2>&1
