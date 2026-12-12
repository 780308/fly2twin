#!/usr/bin/env bash
set -euo pipefail

# Run from the Phase 10 Git worktree. Serve the delivery directory separately with
# python3 -m http.server 8100 --bind 127.0.0.1 --directory "$run/phase10_delivery".
run=$(realpath ../fly2twin_work/phase10_tum_quality_20261212/run_001)
work=$(realpath ../fly2twin_work)
s20=$(realpath ../s20_work)
formal=$run/film/formal
delivery=$run/phase10_delivery
out=$(mktemp -d "$run/audit/formal_native_recheck.XXXXXX")
py=$s20/method_baselines/environments/pgsr_r0/bin/python
ff=$s20/method_baselines/tools/ffmpeg_imageio_0_6_0/ffmpeg-linux-x86_64-v7.0.2
fp=$s20/calibration_environment/li_init_ros1/bin/ffprobe
gates=study/phase9/2026-12-11/P0_tum_3dgs/configs/tum_motion_gates.json
survey=$work/phase2_20261201/m6_public_rgbd_01/survey
mesh=$survey/registered_rgbd_tsdf.ply
layout=$run/display/atlas_final/layout.npz
cad=$work/phase9_20261211/visual_t2_cad_002/cad_parts.npz
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export TORCH_HOME=$work/models/torch

for arm in M-GS-old M-GS-new M-RGB; do
  take=$formal/takes/$arm
  PYTHONPATH="$work/environment/native/lib/python3.11/site-packages" "$py" \
    -m scripts.phase10.audit.recompute_motion "$take" "$run/display/$arm" "$gates" "$out/$arm-motion-media.json" \
    --compare "$run/audit/phase9_engineering_t0_recompute.json" \
    --mp4 "$formal/verified/$arm/media/native_clean.mp4" --ffmpeg "$ff" --ffprobe "$fp"
  "$py" -m scripts.phase10.audit.recompute_visibility "$take" "$mesh" "$layout" "$cad" "$out/$arm-visibility.json"
done
PYTHONPATH="$work/environment/truck/metrics" "$py" -m scripts.phase10.audit.recompute_native_dev \
  "$run/audit" "$formal/dev_plan.json" "$out/fixed_native_scores.json" \
  --take M-GS-old "$formal/takes/M-GS-old" --take M-GS-new "$formal/takes/M-GS-new" --take M-RGB "$formal/takes/M-RGB"
export PYTHONPATH=$run/display/usd_python
"$py" -m scripts.phase10.audit.reopen_assets usd "$layout" "$mesh" "$out/delivery_usd.json" \
  "$delivery/isaac/scene.usda" "$delivery/isaac/M-GS-old/scene.usda" "$delivery/isaac/M-GS-new/scene.usda"
"$py" -m scripts.phase10.audit.reopen_assets ply "$delivery/model/scene.json" "$survey/survey.npz" \
  "$out/delivery_ply.json" --initialization "$run/audit/H2_seed_recomputed.npz"
for mp4 in "$delivery"/media/*.mp4; do
  "$ff" -v error -xerror -i "$mp4" -map 0:v:0 -threads 1 -f null -
  "$fp" -v error -count_frames -select_streams v:0 -show_entries stream=width,height,avg_frame_rate,nb_read_frames \
    -of json "$mp4" > "$out/$(basename "$mp4").json"
done
"$work/environment/native/bin/node" scripts/phase10/audit/reopen_browser.cjs "$work/progress/.browser" \
  "${1:-http://127.0.0.1:8100/}" 'viewer/?manifest=../model/scene.json&guided=0&allowSoftware=1' "$out/browser"
printf '%s\n' "$out"
