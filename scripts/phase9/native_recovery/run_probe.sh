#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
work=$(realpath "$repo/../fly2twin_work")
output=$(realpath -m "${1:?fresh probe directory}")
package="$work/phase9_20261211/visual_t2_tum_usd_002/package"
camera="$work/phase9_20261211/visual_t2_camera_001/selected_camera.json"
graphics="$work/phase2_20261201/m6_public_rgbd_01/isaac_graphics_580142"
image=nvcr.io/nvidia/isaac-sim:6.0.0
mkdir "$output"
nvidia-smi > "$output/gpu_before.txt"
free_mib=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
((free_mib >= 4100))
docker image inspect "$image" --format '{{.Id}}' > "$output/image_id.txt"
git -C "$repo" rev-parse HEAD > "$output/git_sha.txt"
(cd "$repo" && sha256sum scripts/phase9/native_recovery/{probe.py,run_probe.sh}) > "$output/code.sha256"
sha256sum "$package"/tum_gaussian_patrol.usda "$package"/gaussian_visual.usdc "$camera" > "$output/inputs.sha256"
container="fly2twin_native_probe_$$"
cleanup() { docker stop --timeout 2 "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 143' SIGTERM
date -u --iso-8601=seconds > "$output/start_utc.txt"
printf '%q ' "$0" "$@" > "$output/command.sh"
status=0
timeout --kill-after=5 230 docker run --rm --name "$container" --gpus '"device=0"' --network none --user 0:0 \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e LD_LIBRARY_PATH=/graphics:/isaac-sim/kit \
    -e NVIDIA_DRIVER_CAPABILITIES=all -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
    -e "OWNER=$(id -u):$(id -g)" \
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
    if [[ "${2:-}" == --control-only ]]; then
        test -s "$output/control_receipt.json" || status=3
    else
        test -s "$output/probe_receipt.json" || status=3
    fi
fi
printf '%d\n' "$status" > "$output/exit_code.txt"
date -u --iso-8601=seconds > "$output/finish_utc.txt"
exit "$status"
