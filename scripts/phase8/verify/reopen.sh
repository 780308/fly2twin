#!/usr/bin/env bash
# Run the published stage with Isaac Kit and no attached GPU.
set -euo pipefail
here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(git -C "$here" rev-parse --show-toplevel)
stage=$(realpath "${1:?usage: reopen.sh STAGE NEW_AUDIT_DIRECTORY}")
output=$(realpath -m "${2:?provide a new audit directory}")
image=${PHASE8_ISAAC_IMAGE:-isaac-sim-5.0.0-turbovnc:local}
test -f "$stage"
mkdir "$output"
date -Iseconds > "$output/started_at.txt"
docker image inspect "$image" --format '{{.ID}}' > "$output/isaac_image_id.txt"
(cd "$repo" && sha256sum scripts/phase8/verify/reopen.* scripts/phase6/dynamics/*.py \
  scripts/phase6/dynamics/cpu_physx.kit) > "$output/code.sha256"
container="fly2twin_phase8_reopen_$$"
cleanup() { docker stop --timeout 2 "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 143' SIGTERM
timeout --signal=TERM --kill-after=3 180 docker run --rm --name "$container" --runtime runc --network none \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e PYTHONDONTWRITEBYTECODE=1 -e PXR_WORK_THREAD_LIMIT=4 \
    -e "PHASE8_AUDIT_STAGE=$(basename "$stage")" \
    --mount "type=bind,src=$(dirname "$stage"),dst=/package,readonly" \
    --mount "type=bind,src=$output,dst=/audit" \
    --mount "type=bind,src=$repo,dst=/repo,readonly" \
    --entrypoint /isaac-sim/kit/kit "$image" /repo/scripts/phase6/dynamics/cpu_physx.kit \
    --no-window --portable --portable-root /tmp/fly2twin_phase8_audit \
    --exec /repo/scripts/phase8/verify/reopen.py > "$output/kit.log" 2>&1
date -Iseconds > "$output/finished_at.txt"
python3 - "$output/readback.json" <<'PY'
import json
from pathlib import Path
import sys
if not json.loads(Path(sys.argv[1]).read_text())["passed"]:
    sys.exit("Independent reopen failed")
PY
(cd "$output" && sha256sum -- started_at.txt finished_at.txt isaac_image_id.txt code.sha256 kit.log readback.json \
  link_writeback.csv trajectory_closed_loop.csv contacts_closed_loop.csv) > "$output/artifacts.sha256"
