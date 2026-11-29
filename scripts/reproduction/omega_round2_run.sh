#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$repo"
source ../fly2twin_work/environment/activate.sh
out="$FLY2TWIN_WORK/progress/round2/omega"
mkdir -p "$out"
exec 8>"$out/run.lock"
flock 8
if [[ ! -f "$out/input/train.json" || ! -f "$out/input/evaluation.json" ]]; then
    python scripts/reproduction/omega_round2.py prepare
fi
python scripts/reproduction/omega_round2.py preflight
python scripts/reproduction/omega_round2_access.py acquire
exec 9>"$FLY2TWIN_WORK/environment/continuation/gpu.lock"
flock 9
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv > "$out/inference_gpu_before.csv"
python -u scripts/reproduction/omega_round2.py infer | tee "$out/inference.log"
flock -u 9
python -u scripts/reproduction/omega_round2.py geometry | tee "$out/geometry.log"
flock 9
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv > "$out/gsplat_gpu_before.csv"
python -u scripts/reproduction/omega_round2.py train | tee "$out/train.log"
flock -u 9
python scripts/reproduction/omega_round2.py compare
python -u scripts/reproduction/omega_round2_walkthrough.py | tee "$out/walkthrough.log"
