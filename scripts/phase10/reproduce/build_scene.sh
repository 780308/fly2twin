#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
output=$(phase10_path "${1:?new scene build directory}")
mkdir "$output"
new_model=$(phase10_path "${3:-$(phase10_get export)}")
representation=${2:-$(phase10_get film_arm)}
case "$representation" in
    M-GS-old|M-GS-new|M-RGB) ;;
    *) echo "Use M-GS-old, M-GS-new or M-RGB" >&2; exit 2 ;;
esac
# All three arms use the same frozen assignment. Full recomputation is optional.
if [[ ${PHASE10_REGENERATE_LAYOUT:-0} == 1 ]]; then
    OPENBLAS_NUM_THREADS=1 "$phase10_cpu" -m scripts.phase10.display.layout "$phase10_survey" study/phase9/2026-12-11/P0_tum_3dgs/configs/protocol.json "$output/layout"
else
    mkdir "$output/layout"
    cp "$phase10_run/display/atlas_final/"{layout.json,layout.npz,rgb.png} "$output/layout/"
fi
cmp "$phase10_run/display/atlas_final/layout.npz" "$output/layout/layout.npz"
cmp "$phase10_run/display/atlas_final/rgb.png" "$output/layout/rgb.png"
texture="$output/layout/rgb.png"
if [[ "$representation" != M-RGB ]]; then
    model="$new_model/gaussians.ply"
    if [[ -z "${3:-}" ]]; then model="$phase10_delivery/model/best_full_gaussians.ply"; fi
    if [[ "$representation" == M-GS-old ]]; then model="$FLY2TWIN_WORK/phase9_completion_20261211/t3_fit_001/export/gaussians.ply"; fi
    texture="$output/gs.png"
    nvidia-smi --query-gpu=memory.free --format=csv
    test "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 3650
    "$phase10_python" -m scripts.phase10.display.plates "$model" "$output/layout" "$phase10_survey/survey.npz" "$texture"
fi
PYTHONPATH="$phase10_run/display/usd_python:$PYTHONPATH" "$phase10_python" -m scripts.phase10.display.package "$phase10_base" "$output/layout/layout.npz" "$texture" "$output/$representation"
ln -s "$representation" "$output/isaac"
