#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
output=$(phase10_path "${1:?new evaluation directory}")
mkdir "$output"
if [[ -n "${2:-}" ]]; then
    model=$(phase10_path "$2")
else
    # Recreate the original checked export paths while reading the delivered coefficients.
    model="$output/published/export"
    mkdir -p "$model"
    ln -s "$phase10_delivery/evidence/optimizer_state.json" "$output/published/identity.json"
    ln -s "$phase10_delivery/evidence/export_scene.json" "$model/scene.json"
    ln -s "$phase10_delivery/model/best_full_gaussians.ply" "$model/gaussians.ply"
    ln -s "$phase10_delivery/model/training_seed_points.ply" "$model/cloud.ply"
    ln -s "$phase10_delivery/model/cameras.npz" "$model/cameras.npz"
    ln -s "$phase10_delivery/model/preview.splat" "$model/preview.splat"
fi
nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv
"$phase10_python" -u -m scripts.phase10.training.render_dev R0 "$output/R0"
"$phase10_python" -u -m scripts.phase10.training.render_dev best "$output/candidate" --model "$model"
"$phase10_python" -u -m scripts.phase10.training.score_dev best "$output/candidate" "$output/score" --baseline "$output/R0"
