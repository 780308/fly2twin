#!/usr/bin/env bash
# Sequential native development sweeps. Always use a fresh output per arm.
set -euo pipefail
source scripts/phase11/env.sh
variant=${1:?res, color or source}
base=$old/film/formal/takes
arms=(H2 M-RGB)
case "$variant" in
    res) output=scores; arms+=(R0) ;;
    color) output=color-scores ;;
    source) output=source-scores ;;
    *) exit 2 ;;
esac
inputs=("M-GS-new=$base/M-GS-new" "M-RGB=$base/M-RGB")
if [[ $variant == res ]]; then
    inputs=("M-GS-old=$base/M-GS-old" "${inputs[@]}")
fi
for src in "${arms[@]}"; do
    arm=${src#M-}-$variant
    stage=$run/surface/$src/C-$variant/C-$variant-$src/scene.usda
    take=$run/native/$arm
    scripts/phase10/film/run.sh "$stage" dev "$take" "$run/plan" "$arm"
    inputs+=("$arm=$take")
done
scripts/phase10/film/score.sh "$run/$output" "${inputs[@]}"
