#!/usr/bin/env bash
# Reuse the calibrated renderer on the second room's nine new physical requests.
set -euo pipefail
root=$(realpath "${1:?Phase XIII work root}")
out=$2
robot="${3:-$root/physical/wheel_001}/fr3"
sensor="${4:-$root/physical/low_views_001}/fr3"
base=$(dirname "$(dirname "$root")")
build="$root/vr/preflight_001"
py="$base/s20_work/method_baselines/environments/pgsr_r0/bin/python"
vr_env="$build/build-official-simple-knn/lib.linux-x86_64-cpython-311:$build/site"
views="$robot/requests.json"
test "$(git -C "$base/VR-Robo" rev-parse HEAD)" = 0d519b534158b5abff9246bd3f35a2747f926576
mkdir "$out"
test "$(df -B1 --output=avail "$out" | tail -1)" -gt $((50*1024*1024*1024))
export PYTHONDONTWRITEBYTECODE=1
python3 -m scripts.phase13.vr.record "$out/render.json" -- \
    taskset -c 24-27 bash scripts/phase13/vr/gate_gpu.sh "$base/fly2twin_work/.phase12-gpu0.lock" 4100 \
    env PYTHONPATH="$vr_env" XDG_CACHE_HOME="$out/cache" \
    "$py" -m scripts.phase13.vr.render --vr-robo "$base/VR-Robo" \
    --rasterizer-root "$build/build-clipped-rasterizer/lib.linux-x86_64-cpython-311" \
    --ply "$root/fr3/run_001/train/model/export/gaussians.ply" --views "$views" \
    --base-from-summary "$root/fr1/run_002/onboard/summary.json" --output "$out/rgb"
CUDA_VISIBLE_DEVICES= "$py" -B -m scripts.phase13.vr.verify render "$out/rgb" "$views" "$out/verify.json"
CUDA_VISIBLE_DEVICES= "$py" -B -m scripts.phase13.vr.pair --views "$views" --c "$out/rgb" \
    --reference "A=$robot" --reference-views "A=$views" \
    --reference "B=$sensor/pilot_B/frames" --reference-views "B=$sensor/pilot_B/render_manifest.json" \
    --reference "gsplat=$sensor/pilot_C/frames" --reference-views "gsplat=$sensor/pilot_C/render_manifest.json" \
    --report "$out/paired.json"
