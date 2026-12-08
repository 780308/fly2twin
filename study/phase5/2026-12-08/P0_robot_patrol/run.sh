#!/usr/bin/env bash
set -euo pipefail
here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(git -C "$here" rev-parse --show-toplevel)
projects=$(dirname "$repo")
work="$projects/fly2twin_work"
image=${PATROL_ISAAC_IMAGE:-isaac-sim-5.0.0-turbovnc:local}
python=${PATROL_PYTHON:-"$work/environment/native/bin/python"}
ffmpeg=${PATROL_FFMPEG:-"$projects/s20_work/calibration_environment/li_init_ros1/bin/ffmpeg"}
source=${PATROL_SOURCE:-"$work/phase2_20261201/m6_floor9_02"}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
stage_app() {
    local package=$1 output=$2 build=$3 writable=$4
    docker run --rm --runtime runc --network none --user "$(id -u):$(id -g)" \
        -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e PATROL_BUILD_STAGE="$build" \
        --mount "type=bind,src=$package,dst=/patrol${writable}" \
        --mount "type=bind,src=$output,dst=/execution" \
        --mount "type=bind,src=$here,dst=/code,readonly" --entrypoint /isaac-sim/kit/kit \
        "$image" /code/cpu_physx.kit --no-window --portable --portable-root /tmp/fly2twin_phase5_patrol \
        --exec /code/physics.py > "$output/kit.log" 2>&1
}
if [[ ${1:-} == replay ]]; then
    package=$(realpath "${2:?existing patrol package}")
    output=$(realpath -m "${3:?fresh execution output directory}")
    mkdir "$output"
    stage_app "$package" "$output" 0 ",readonly"
    "$python" -B "$here/audit.py" "$package" "$output"
    exit
fi
out=$(realpath -m "${1:?fresh P0 output directory}")
mkdir "$out"
mkdir "$out/package" "$out/stage_build" "$out/execution"
exec > >(tee "$out/run.log") 2>&1
git -C "$repo" rev-parse HEAD > "$out/source_commit.txt"
git -C "$repo" status --short > "$out/source_status.txt"
docker image inspect "$image" --format '{{.ID}}' > "$out/isaac_image_id.txt"
sha256sum "$here/"{navigation.json,prepare.py,physics.py,patrol_control.py,audit.py,view.py,cpu_physx.kit,run.sh,viewer.html} > "$out/code.sha256"
"$python" -B "$here/prepare.py" "$source" "$out/package"
stage_app "$out/package" "$out/stage_build" 1 ""
stage_app "$out/package" "$out/execution" 0 ",readonly"
"$python" -B "$here/audit.py" "$out/package" "$out/execution"
"$python" -B "$here/view.py" "$out/package" "$out/execution" "$out" "$ffmpeg"
