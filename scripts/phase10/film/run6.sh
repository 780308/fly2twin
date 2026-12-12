#!/usr/bin/env bash
# Optional actual SH3 pilot using the proven Isaac Sim 6 active viewport path.
set -euo pipefail

here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(git -C "$here" rev-parse --show-toplevel)
work=${PHASE10_WORK_ROOT:-$(dirname "$repo")/fly2twin_work}
graphics=$work/phase2_20261201/m6_public_rgbd_01/isaac_graphics_580142
xvfb=${PHASE10_XVFB_BIN:-$work/phase9_completion_20261211/native_graphics_tools_001/usr/bin/Xvfb}
image=nvcr.io/nvidia/isaac-sim:6.0.0
scene=$(realpath "${1:?Full particle scene.usda}")
mode=${2:?Provide pilot or dev}
output=$(realpath -m "${3:?Provide new output directory}")
config=$(realpath "${4:?Camera protocol directory}")
arm=${5:?Simulation arm label}
case "$mode" in pilot|dev) ;; *) exit 2 ;; esac
mkdir "$output"
nvidia-smi -i 0 > "$output/gpu_before.txt"
available=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
((available >= ${PHASE10_MIN_GPU_MIB:-4100}))
docker image inspect "$image" --format '{{.ID}}' > "$output/isaac_image_id.txt"
git -C "$repo" rev-parse HEAD > "$output/source_commit.txt"
git -C "$repo" status --short > "$output/source_status.txt"
(cd "$repo" && find scripts/phase6/dynamics scripts/phase7/{patrol,video} scripts/phase8/film scripts/phase10/film \
    -type f \( -name '*.py' -o -name '*.kit' -o -name '*.sh' \) -print0 \
    | sort -z | xargs -0 sha256sum) > "$output/code.sha256"
sha256sum "$scene" "$(dirname "$scene")"/Room*.usdc "$(dirname "$scene")/package_receipt.json" \
    "$config/camera_plan.json" "$config/dev_plan.json" > "$output/input.sha256"
date -u --iso-8601=seconds > "$output/start_utc.txt"
printf '%q ' "$0" "$@" > "$output/command.sh"

container="fly2twin_phase10_particle_$$"
auth_dir=$(mktemp -d)
cleanup() {
    docker stop --timeout 2 "$container" >/dev/null 2>&1 || true
    if [[ -n "${display_pid:-}" ]]; then kill "$display_pid" 2>/dev/null || true; fi
    rm -f -- "$auth_dir/authority" "$auth_dir/container"
    rmdir -- "$auth_dir"
}
trap cleanup EXIT
trap 'exit 143' SIGTERM
auth="$auth_dir/authority"
touch "$auth"
display_num=81
while [[ -S "/tmp/.X11-unix/X$display_num" || -f "/tmp/.X${display_num}-lock" ]]; do ((++display_num)); done
xauth -f "$auth" add ":$display_num" . "$(mcookie)"
xauth -f "$auth" nlist ":$display_num" | sed 's/^..../ffff/' | xauth -f "$auth_dir/container" nmerge -
"$xvfb" ":$display_num" -auth "$auth" -screen 0 800x600x24 -nolisten tcp +extension GLX > "$output/display.log" 2>&1 &
display_pid=$!
socket="/tmp/.X11-unix/X$display_num"
for i in {1..70}; do [[ -S "$socket" ]] && break; sleep .1; done
DISPLAY=":$display_num" XAUTHORITY="$auth" xdpyinfo > "$output/display_info.txt"

cache="$config/isaac6_cache"
mkdir -p "$cache"
status=0
timeout --signal=TERM --kill-after=5 "${PHASE10_CAPTURE_TIMEOUT_S:-750}" \
docker run --rm --name "$container" --gpus '"device=0"' --network none --user 0:0 \
    -e "DISPLAY=:$display_num" -e XAUTHORITY=/tmp/film.xauth \
    -e NVIDIA_DRIVER_CAPABILITIES=all -e LD_LIBRARY_PATH=/graphics:/isaac-sim/kit \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e PYTHONDONTWRITEBYTECODE=1 \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e PHASE10_ISAAC_VERSION=6.0.0 \
    -e "PHASE10_FILM_MODE=$mode" -e "PHASE10_ARM=$arm" -e "PHASE10_STAGE=$(basename "$scene")" \
    -e "PHASE10_PARTICLE_WARMUP_S=${PHASE10_PARTICLE_WARMUP_S:-16}" -e "OWNER=$(id -u):$(id -g)" \
    --mount "type=bind,src=$auth_dir/container,dst=/tmp/film.xauth,readonly" \
    --mount "type=bind,src=$socket,dst=$socket,readonly" \
    --mount "type=bind,src=$graphics,dst=/graphics,readonly" \
    --mount "type=bind,src=$graphics/nvoptix.bin,dst=/usr/share/nvidia/nvoptix.bin,readonly" \
    --mount "type=bind,src=$cache,dst=/isaac-sim/kit/cache" \
    --mount "type=bind,src=$repo/scripts,dst=/scripts,readonly" \
    --mount "type=bind,src=$(dirname "$scene"),dst=/package,readonly" \
    --mount "type=bind,src=$config,dst=/film,readonly" \
    --mount "type=bind,src=$output,dst=/execution" \
    --entrypoint /bin/bash "$image" -c '
        status=0
        /isaac-sim/python.sh /scripts/phase10/film/entry6.py || status=$?
        find /execution -mindepth 1 -user root -exec chown "$OWNER" {} +
        exit "$status"
    ' > "$output/kit.log" 2>&1 || status=$?
date -u --iso-8601=seconds > "$output/end_utc.txt"
printf '%d\n' "$status" > "$output/exit_code.txt"
if (( status == 0 )); then
    test -s "$output/particle_development_capture.json"
    if [[ "$mode" == pilot ]]; then test -s "$output/capture_receipt.json"; fi
fi
exit "$status"
