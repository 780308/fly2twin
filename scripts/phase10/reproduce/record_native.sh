#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
output=$(phase10_path "${1:?new recording directory}")
stage=$(phase10_path "${2:-$phase10_delivery/isaac/scene.usda}")
mode=${3:-record}
arm=${4:-$(phase10_get film_arm)}
export PHASE10_ISAAC_CACHE="${PHASE10_ISAAC_CACHE:-$phase10_run/film/isaac5_cache}"
PHASE10_MIN_GPU_MIB=4100 scripts/phase10/film/run.sh "$stage" "$mode" "$output" "$phase10_run/film/formal" "$arm"
if [[ "$mode" = record ]]; then
    bash scripts/phase10/film/verify.sh "$output" "$output-verified"
fi
