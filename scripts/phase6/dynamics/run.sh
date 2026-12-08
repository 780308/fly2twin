#!/usr/bin/env bash
set -euo pipefail
here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(git -C "$here" rev-parse --show-toplevel)
image=${DYNAMICS_ISAAC_IMAGE:-isaac-sim-5.0.0-turbovnc:local}
mode=${1:?flat, scene or replay}
out=$(realpath -m "${2:?fresh run directory}")
case "$mode" in
    flat) input="$here/flat_experiment.json" ;;
    scene|replay) input=$(realpath "${3:?existing experiment.json or replay.json}") ;;
    *) printf 'Unsupported mode %s\n' "$mode" >&2; exit 2 ;;
esac
case "${DYNAMICS_CASE:-}" in
    *[!A-Za-z0-9_-]*) printf 'Invalid case identifier\n' >&2; exit 2 ;;
esac
mkdir "$out"
git -C "$repo" rev-parse HEAD > "$out/source_commit.txt"
git -C "$repo" status --short > "$out/source_status.txt"
docker image inspect "$image" --format '{{.ID}}' > "$out/isaac_image_id.txt"
nvidia-smi --query-gpu=name,memory.free,memory.total --format=csv > "$out/host_gpu.csv" || true
(cd "$here" && sha256sum *.py *.sh *.json *.kit) > "$out/code.sha256"
mounts=()
if [[ "$mode" == replay ]]; then
    replay_dir=$(dirname "$input")
    runtime_input="/replay/$(basename "$input")"
    mounts+=(--mount "type=bind,src=$replay_dir,dst=/replay,readonly")
else
    runtime_input="$input"
    projects=$(dirname "$repo")
    mounts+=(--mount "type=bind,src=$projects,dst=$projects,readonly")
fi
scene_code="$here/../scenes"
if [[ -d "$scene_code" ]]; then
    mounts+=(--mount "type=bind,src=$(realpath "$scene_code"),dst=/scene_code,readonly")
fi
docker run --rm --runtime runc --network none --user "$(id -u):$(id -g)" \
    -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
    -e DYNAMICS_MODE="$mode" -e DYNAMICS_INPUT="$runtime_input" -e DYNAMICS_CASE=${DYNAMICS_CASE:-} \
    "${mounts[@]}" --mount "type=bind,src=$out,dst=/execution" \
    --mount "type=bind,src=$here,dst=/code,readonly" --entrypoint /isaac-sim/kit/kit \
    "$image" /code/cpu_physx.kit --no-window --portable --portable-root /tmp/fly2twin_phase6_dynamics \
    --exec /code/physics.py > "$out/kit.log" 2>&1
