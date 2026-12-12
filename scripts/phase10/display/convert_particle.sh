#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
ply=$(realpath "${1:?full SH3 input PLY}")
base=$(realpath "${2:?existing physics package}")
out=$(realpath -m "${3:?new output directory}")
chunks=${4:-1}
mkdir "$out"
docker run --rm --runtime runc --network none --user 0:0 -e OWNER="$(id -u):$(id -g)" -e NVIDIA_VISIBLE_DEVICES=void -e PYTHONDONTWRITEBYTECODE=1 -v "$repo/scripts:/scripts:ro" -v "$ply:/model.ply:ro" -v "$base:/base:ro" -v "$out:/out" --entrypoint bash nvcr.io/nvidia/isaac-sim:6.0.0 -c '
lib=$(ls -d /isaac-sim/extscache/omni.usd.libs-*/ | head -1)
conv=$(ls -d /isaac-sim/extscache/omni.kit.converter.gsplat-*/pip_prebundle | head -1)
export PYTHONPATH="$lib:$conv" LD_LIBRARY_PATH="$lib/bin:$lib/lib:/isaac-sim/kit"
s=0; /isaac-sim/python.sh -B /scripts/phase10/display/particle_asset.py /model.ply /base /out "$1" || s=$?
find /out -user root -exec chown "$OWNER" {} +
exit $s' bash "$chunks"
