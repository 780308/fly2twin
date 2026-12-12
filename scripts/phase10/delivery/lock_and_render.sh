#!/usr/bin/env bash
# Single-use camera-only render. Do not access blind target images until the model is frozen.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/phase10/reproduce/common.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
step=${1:?selected H2 iteration}
printf -v id '%06d' "$step"
name="H2-$((step/1000))k"
a="$phase10_run/audit"
d="$phase10_run/display"
h="$phase10_training/H2-seed42"
lock="$a/decision_lock.json"
if [[ ! -e "$lock" ]]; then
    "$phase10_python" -m scripts.phase10.audit.decision_lock "$a" "$lock" \
        --best "$name" "$h/model_$id/export/gaussians.ply" \
        --representation "H2 full SH3 model; Isaac 5 emissive shared UV mesh, M-GS-new vs M-GS-old, M-RGB as a separate RGB control. Film ranking uses only native development and motion." \
        --evidence "$h/score_$id/evaluation.json" --evidence "$d/M-GS-new.json" \
        --evidence "$d/M-GS-new/package_receipt.json" --evidence "$d/M-GS-old/package_receipt.json" \
        --evidence "$d/M-RGB/package_receipt.json" --evidence "$d/atlas_final/layout.json" \
        --evidence "$phase10_run/evidence/particle_fields.json" \
        --evidence "$phase10_run/film/formal/dev_plan.json" --evidence "$phase10_run/film/formal/camera_plan.json"
fi
for arm in R0 "$name"; do
    dest="$a/locked_blind_$arm"
    [[ ! -s "$dest/render_receipt.json" ]] || continue
    nvidia-smi --query-gpu=memory.free,temperature.gpu --format=csv
    "$phase10_python" -m scripts.phase10.audit.render_blind "$a" "$lock" "$dest" "$arm"
done
