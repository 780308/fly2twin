#!/usr/bin/env bash
# Rebuild and independently validate the S20 phase VII scene in a new run directory.
set -euo pipefail

here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(git -C "$here" rev-parse --show-toplevel)
work=${PHASE7_WORK_ROOT:-$(dirname "$repo")/fly2twin_work}
python_bin=${PHASE7_PYTHON:-$work/environment/native/bin/python}
image=${PHASE7_ISAAC_IMAGE:-isaac-sim-5.0.0-turbovnc:local}
graphics=${PHASE7_NVIDIA_GRAPHICS:-$work/phase2_20261201/m6_public_rgbd_01/isaac_graphics_580142}
out=$(realpath -m "${1:?usage: run_p0.sh RUN_DIRECTORY [--cpu-only|--render-only]}")
mode=${2:-all}
case "$mode" in
    all|--cpu-only) mkdir "$out" ;;
    --render-only)
        test -f "$out/s20_patrol_scene.usdc"
        test -f "$out/scene_validation.json"
        ;;
    *) printf 'Invalid mode %s\n' "$mode" >&2; exit 2 ;;
esac

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
mount=(--mount "type=bind,src=$here,dst=/phase7,readonly" --mount "type=bind,src=$out,dst=/execution")

cpu_kit() {
    local script=$1 log=$2
    timeout --signal=TERM --kill-after=3 90 docker run --rm --runtime runc --network none --user "$(id -u):$(id -g)" \
        -e HOME=/tmp -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
        -e OPENBLAS_NUM_THREADS -e OMP_NUM_THREADS -e PYTHONDONTWRITEBYTECODE \
        "${mount[@]}" --mount "type=bind,src=$here/../phase6/dynamics,dst=/dynamics,readonly" \
        --entrypoint /isaac-sim/kit/kit "$image" /dynamics/cpu_physx.kit \
        --no-window --portable --portable-root /tmp/fly2twin_phase7_cpu --exec "/phase7/$script" \
        > "$out/$log" 2>&1
}

if [[ "$mode" != --render-only ]]; then
    git -C "$repo" rev-parse HEAD > "$out/source_commit.txt"
    git -C "$repo" status --short > "$out/source_status.txt"
    docker image inspect "$image" --format '{{.ID}}' > "$out/isaac_image_id.txt"
    docker run --rm --runtime runc --network none --entrypoint /bin/cat "$image" /isaac-sim/VERSION \
        > "$out/isaac_release.txt"
    (
        cd "$here"
        sha256sum -- *.py *.sh *.kit
    ) > "$out/code.sha256"
    "$python_bin" "$here/prepare_s20.py" "$work" "$out" > "$out/preflight.log" 2>&1
    cpu_kit build_scene.py assembly.log
    cpu_kit validate_scene.py validation.log
    test -s "$out/scene_validation.json"
fi

# A failed validation can still write a receipt. Confirm the gate and the current stage bytes.
"$python_bin" - "$out" <<'PYVERIFY'
import hashlib
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
validation = json.loads((out / "scene_validation.json").read_text())
with (out / "s20_patrol_scene.usdc").open("rb") as scene:
    digest = hashlib.file_digest(scene, "sha256").hexdigest()
if not (validation["contact_gate"]["pass"] and validation["default_robot_static_contact"]["pass"] and
        validation["passive_robot_static_contact"]["pass"] and validation["scene_sha256"] == digest):
    raise SystemExit("Current scene has no matching successful PhysX contact validation")
PYVERIFY

if [[ "$mode" != --cpu-only ]]; then
    test -f "$graphics/libGLX_nvidia.so.0"
    test -f "$graphics/nvoptix.bin"
    nvidia-smi -i 0 --query-gpu=name,driver_version,memory.free,memory.total --format=csv > "$out/gpu_before_capture.csv"
    available=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
    headroom=${PHASE7_ADVISORY_GPU_FREE_MIB:-6144}
    if ((available < headroom)); then
        printf 'GPU 0 reports %s MiB free, below the %s MiB RTX advisory threshold.\n' "$available" "$headroom" >&2
    fi
    nvidia-smi -i 0 > "$out/gpu_before_capture.txt"
    container="fly2twin_phase7_rtx_$$"
    cleanup() { docker stop --timeout 2 "$container" >/dev/null 2>&1 || true; }
    trap cleanup EXIT
    trap 'exit 143' SIGTERM
    timeout --signal=TERM --kill-after=3 260 docker run --rm --name "$container" --gpus '"device=0"' \
        --network none --user 0:0 -e ACCEPT_EULA=Y -e NVIDIA_DRIVER_CAPABILITIES=all \
        -e PYTHONDONTWRITEBYTECODE -e LD_LIBRARY_PATH=/phase7_graphics:/isaac-sim/kit \
        -e "PHASE7_OUTPUT_OWNER=$(id -u):$(id -g)" "${mount[@]}" \
        --mount "type=bind,src=$graphics,dst=/phase7_graphics,readonly" \
        --mount "type=bind,src=$graphics/nvoptix.bin,dst=/usr/share/nvidia/nvoptix.bin,readonly" \
        --entrypoint /bin/bash "$image" -c '
            status=0
            /isaac-sim/kit/kit /phase7/viewport.kit --allow-root --no-window --portable \
                --portable-root /tmp/fly2twin_phase7_render --exec /phase7/render_scene.py || status=$?
            find /execution -maxdepth 1 -user root -type f \
                \( -name "s20_0*.png" -o -name render_receipt.json -o -name render_exception.txt \) \
                -exec chown "$PHASE7_OUTPUT_OWNER" {} +
            exit "$status"
        ' > "$out/render.log" 2>&1
    test -s "$out/render_receipt.json"
fi

(
    cd "$out"
    files=(s20_patrol_scene.usdc phase6_measured_scene.usdc burger_dynamics.usda model.json replay.json
           costmap.npz occupancy.npz traversability.npz survey_poses.csv coordinates.json assembly_inputs.npz
           composition.json input_assets.json scene_preflight.json scene_validation.json settle_state.csv settle_contacts.csv
           passive_settle_state.csv passive_settle_contacts.csv)
    if [[ -f render_receipt.json ]]; then
        files+=(render_receipt.json s20_0*.png)
    fi
    sha256sum -- "${files[@]}" > artifacts.sha256
    sha256sum --check --quiet artifacts.sha256
)
