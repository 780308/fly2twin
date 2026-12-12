#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
work=$(realpath "$repo/../fly2twin_work")
output=$(realpath -m "${1:?fresh probe directory}")
package=$(realpath "${FLY2TWIN_PROBE_PACKAGE:-$work/phase9_20261211/visual_t2_tum_usd_002/package}")
camera="${FLY2TWIN_PROBE_CAMERA:-$work/phase9_20261211/visual_t2_camera_001/selected_camera.json}"
graphics="$work/phase2_20261201/m6_public_rgbd_01/isaac_graphics_580142"
image=nvcr.io/nvidia/isaac-sim:6.0.0
mkdir "$output"
nvidia-smi > "$output/gpu_before.txt"
free_mib=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
((free_mib >= 4100))
docker image inspect "$image" --format '{{.Id}}' > "$output/image_id.txt"
git -C "$repo" rev-parse HEAD > "$output/git_sha.txt"
(cd "$repo" && sha256sum scripts/phase9/native_recovery/{probe.py,run_probe.sh}) > "$output/code.sha256"
if [[ " $* " == *" --calibrated-field "* ]]; then
    sha256sum "$package"/scene.usda "$package"/Room*.usdc "$package"/package_receipt.json "$camera" > "$output/inputs.sha256"
else
    sha256sum "$package"/tum_gaussian_patrol.usda "$package"/gaussian_visual.usdc "$camera" > "$output/inputs.sha256"
fi
container="fly2twin_native_probe_$$"
x_server="${container}_display"
cleanup() {
    if [[ -n "${private_dir:-}" && -d "$private_dir" ]]; then
        rm -f -- "$private_dir/authority" "$private_dir/container"
        rmdir -- "$private_dir" || true
    fi
    docker stop --timeout 2 "$container" >/dev/null 2>&1 || true
    if [[ -n "${xvfb_pid:-}" ]]; then kill "$xvfb_pid" 2>/dev/null || true; fi
    if [[ -n "${display_started:-}" ]]; then
        docker stop --timeout 2 "$x_server" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT
trap 'exit 143' SIGTERM
date -u --iso-8601=seconds > "$output/start_utc.txt"
printf 'FLY2TWIN_PROBE_PACKAGE=%q FLY2TWIN_PROBE_TIMEOUT=%q FLY2TWIN_XVFB_BIN=%q FLY2TWIN_RTX_CACHE=%q ' "$package" "${FLY2TWIN_PROBE_TIMEOUT:-230}" "${FLY2TWIN_XVFB_BIN:-}" "${FLY2TWIN_RTX_CACHE:-}" > "$output/command.sh"
printf '%q ' "$0" "$@" >> "$output/command.sh"
display_args=()
if [[ " $* " == *" --windowed "* && -n "${FLY2TWIN_XVFB_BIN:-}" ]]; then
    private_dir=$(mktemp -d)
    auth="$private_dir/authority"
    touch "$auth"
    display_num=79
    while [[ -S "/tmp/.X11-unix/X$display_num" || -f "/tmp/.X${display_num}-lock" ]]; do ((++display_num)); done
    xauth -f "$auth" add ":$display_num" . "$(mcookie)"
    xauth -f "$auth" nlist ":$display_num" | sed 's/^..../ffff/' | xauth -f "$private_dir/container" nmerge -
    "$FLY2TWIN_XVFB_BIN" ":$display_num" -auth "$auth" -screen 0 800x600x24 -nolisten tcp +extension GLX > "$output/display.log" 2>&1 &
    xvfb_pid=$!
    sock="/tmp/.X11-unix/X$display_num"
    for i in {1..70}; do [[ -S "$sock" ]] && break; sleep .1; done
    DISPLAY=":$display_num" XAUTHORITY="$auth" xdpyinfo > "$output/display_info.txt"
    display_args=(-e "DISPLAY=:$display_num" -e XAUTHORITY=/tmp/probe.xauth
        --mount "type=bind,src=$private_dir/container,dst=/tmp/probe.xauth,readonly"
        --mount "type=bind,src=$sock,dst=$sock,readonly")
elif [[ " $* " == *" --windowed "* ]]; then
    mkdir -m 700 "$output/display"
    docker run -d --rm --name "$x_server" --network none --runtime runc \
        --mount "type=bind,src=$output/display,dst=/tmp/.X11-unix" \
        --entrypoint /opt/TurboVNC/bin/Xvnc isaac-sim-5.0.0-turbovnc:local \
        :9 -geometry 800x600 -depth 24 -ac -localhost -SecurityTypes None -rfbport 5999 \
        > "$output/display_id.txt"
    display_started=1
    for i in {1..50}; do [[ -S "$output/display/X9" ]] && break; sleep .1; done
    docker logs "$x_server" > "$output/display.log" 2>&1
    test -S "$output/display/X9"
    display_args=(-e DISPLAY=:9 --mount "type=bind,src=$output/display,dst=/tmp/.X11-unix,readonly")
fi
if [[ -n "${FLY2TWIN_RTX_CACHE:-}" ]]; then
    mkdir -p "$FLY2TWIN_RTX_CACHE"
    display_args+=(--mount "type=bind,src=$(realpath "$FLY2TWIN_RTX_CACHE"),dst=/isaac-sim/kit/cache")
fi
status=0
timeout --kill-after=5 "${FLY2TWIN_PROBE_TIMEOUT:-230}" docker run --rm --name "$container" --gpus '"device=0"' --network none --user 0:0 "${display_args[@]}" \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e LD_LIBRARY_PATH=/graphics:/isaac-sim/kit \
    -e NVIDIA_DRIVER_CAPABILITIES=all -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
    -e "OWNER=$(id -u):$(id -g)" -e PHASE9_ENGINE_VERSION=6.0.0 -e PHASE9_MODE=record -e PHASE9_STAGE=tum_gaussian_patrol.usda \
    --mount "type=bind,src=$repo/scripts,dst=/scripts,readonly" \
    --mount "type=bind,src=$output,dst=/execution" \
    --mount "type=bind,src=$repo/scripts/phase9/native_recovery,dst=/probe,readonly" \
    --mount "type=bind,src=$output,dst=/results" \
    --mount "type=bind,src=$package,dst=/package,readonly" \
    --mount "type=bind,src=$camera,dst=/camera.json,readonly" \
    --mount "type=bind,src=$graphics,dst=/graphics,readonly" \
    --mount "type=bind,src=$graphics/nvoptix.bin,dst=/usr/share/nvidia/nvoptix.bin,readonly" \
    --entrypoint /bin/bash "$image" -c '
       status=0
       /isaac-sim/python.sh /probe/probe.py /results /package /camera.json "$@" || status=$?
       find /results -mindepth 1 -user root -exec chown "$OWNER" {} +
       exit "$status"
    ' bash "${@:2}" > "$output/kit.log" 2>&1 || status=$?
if ((status == 0)); then
    if [[ " $* " == *" --film "* ]]; then
        test -s "$output/capture_receipt.json" || status=3
    elif [[ " $* " == *" --control-only "* ]]; then
        test -s "$output/control_receipt.json" || status=3
    else
        test -s "$output/probe_receipt.json" || status=3
    fi
fi
printf '%d\n' "$status" > "$output/exit_code.txt"
date -u --iso-8601=seconds > "$output/finish_utc.txt"
exit "$status"
