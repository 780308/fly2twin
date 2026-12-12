#!/usr/bin/env bash
# Score a captured take on CPU, then verify and encode its MP4.
set -euo pipefail

here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(git -C "$here" rev-parse --show-toplevel)
work=${PHASE10_WORK_ROOT:-$(dirname "$repo")/fly2twin_work}
run=$work/phase10_tum_quality_20261212/run_001
hist=$work/phase9_20261211
survey=$work/phase2_20261201/m6_public_rgbd_01/survey
baseline=$hist/eng_t0_physx_001
cad=$hist/visual_t2_cad_002/cad_parts.npz
gates=$repo/study/phase9/2026-12-11/P0_tum_3dgs/configs/tum_motion_gates.json
media=${PHASE10_MEDIA_ROOT:-$(dirname "$repo")/s20_work}
ffmpeg=$media/method_baselines/tools/ffmpeg_imageio_0_6_0/ffmpeg-linux-x86_64-v7.0.2
ffprobe=$media/calibration_environment/li_init_ros1/bin/ffprobe
py=$media/method_baselines/environments/pgsr_r0/bin/python
source=$(realpath "${1:?Provide native capture directory}")
out=$(realpath -m "${2:?Provide new verification directory}")
verification_options=("${@:3}")
mkdir "$out"
cd "$repo"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
"$py" -u -m scripts.phase10.film.audit_take "$source" "$baseline" "$survey/registered_rgbd_tsdf.ply" \
    "$run/display/atlas_final/layout.npz" "$cad" "$gates" "$out/audit" "${verification_options[@]}"
"$py" -u -m scripts.phase10.film.media take "$source" "$out/audit" "$out/media" "$ffmpeg" "$ffprobe" --technical
