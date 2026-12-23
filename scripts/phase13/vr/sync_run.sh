#!/usr/bin/env bash
# Mount an isolated dry-run copy; request RGB twice from one host-side VR-Robo process.
set -euo pipefail
if (( $# != 6 )); then
    printf 'usage: bash scripts/phase13/vr/sync_run.sh <new-probe-dir> <fr1-source-run> <vr-build-dir> <VR-Robo> <Python> <GPU-lock>\n' >&2
    exit 2
fi
output=$(realpath -m "$1")
source_run=$(realpath -e "$2")
vr_build=$(realpath -e "$3")
upstream=$(realpath -e "$4")
python=$(realpath -m -s "$5")
gpu_lock=$(realpath -m "$6")
repo=$(git rev-parse --show-toplevel)
cd "$repo"
image=isaac-sim-5.0.0-turbovnc:local
cpus=${PHASE13_VR_CPUSET:-24-27}
export PYTHONDONTWRITEBYTECODE=1
umask 077
mkdir "$output"
mkdir "$output"/{execution,requests,replies,hook,logs,cache}
mkdir "$output/replies/frames"
cp scripts/phase13/vr/sync_hook.py "$output/hook/"
"$python" -m scripts.phase13.vr.sync_prepare scripts/phase9/navigation/run.py "$output/hook"

docker image inspect "$image" --format '{{.ID}}' > "$output/isaac_image_id.txt"
cmp "$output/isaac_image_id.txt" "$source_run/dry/isaac_image_id.txt"
nonce=$(python3 -c 'from uuid import uuid4; print(uuid4().hex)')
owner="$(id -u):$(id -g)"
container="fly2twin_phase13_vr_sync_$$"
worker_library="$vr_build/build-official-simple-knn/lib.linux-x86_64-cpython-311:$vr_build/site"
record=(python3 -m scripts.phase13.vr.record)
"${record[@]}" "$output/logs/worker.json" -- taskset -c "$cpus" bash scripts/phase13/vr/gate_gpu.sh "$gpu_lock" 4100 \
    timeout --signal=TERM --kill-after=4 45s \
    env PYTHONPATH="$worker_library" XDG_CACHE_HOME="$output/cache" "$python" -m scripts.phase13.vr.sync_worker \
    --vr-robo "$upstream" --rasterizer-root "$vr_build/build-clipped-rasterizer/lib.linux-x86_64-cpython-311" \
    --ply "$source_run/train/model/export/gaussians.ply" --views "$source_run/onboard/views.json" \
    --base-from-summary "$source_run/onboard/summary.json" --requests "$output/requests" --replies "$output/replies" \
    --nonce "$nonce" --request-timeout 20 &
worker_pid=$!
cleanup() { docker stop --timeout 2 "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 143' SIGTERM
ready_deadline=$(( SECONDS + 15 ))
while [[ ! -s "$output/replies/ready.json" ]]; do
    if ! kill -0 "$worker_pid" 2>/dev/null; then
        wait "$worker_pid"
        exit 1
    fi
    if (( SECONDS >= ready_deadline )); then
        printf 'Host VR-Robo startup did not complete in 15 s\n' >&2
        wait "$worker_pid" || true
        exit 1
    fi
    sleep 0.05
done

sim_code=0
"${record[@]}" "$output/logs/physics.json" -- timeout --signal=TERM --kill-after=4 35s \
    docker run --rm --name "$container" --runtime runc --cpuset-cpus "$cpus" --network none --user 0:0 \
    -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e ACCEPT_EULA=Y -e PYTHONDONTWRITEBYTECODE=1 \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e PHASE9_MODE=dry -e PHASE9_STAGE=scene.usda \
    -e "PHASE9_CAPTURE_OWNER=$owner" -e "PHASE13_VR_NONCE=$nonce" \
    --mount "type=bind,src=$repo/scripts,dst=/scripts,readonly" \
    --mount "type=bind,src=$output/hook/run.py,dst=/scripts/phase9/navigation/run.py,readonly" \
    --mount "type=bind,src=$output/hook,dst=/vr_hook,readonly" \
    --mount "type=bind,src=$source_run/A/scene,dst=/package,readonly" \
    --mount "type=bind,src=$output/execution,dst=/execution" \
    --mount "type=bind,src=$output/requests,dst=/vr_requests" \
    --mount "type=bind,src=$output/replies,dst=/vr_responses,readonly" \
    --entrypoint /bin/bash "$image" -c '
        status=0
        /isaac-sim/kit/kit /scripts/phase6/dynamics/cpu_physx.kit --allow-root --no-window --portable \
            --portable-root /tmp/fly2twin_phase9 --/app/name=Fly2TwinLongPatrol \
            --/log/level=warn --exec /scripts/phase9/navigation/run.py || status=$?
        find /execution /vr_requests -mindepth 1 -user root -exec chown "$PHASE9_CAPTURE_OWNER" {} +
        exit "$status"
    ' || sim_code=$?
worker_code=0
wait "$worker_pid" || worker_code=$?
if (( sim_code != 0 || worker_code != 0 )); then
    printf 'Synchronous probe failed: physics=%s renderer=%s\n' "$sim_code" "$worker_code" >&2
    exit 1
fi
