#!/usr/bin/env bash
# Run these CPU checks after finish_gpu.sh verify renders the selected full PLY.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$repo"
source scripts/truck/env.sh
gpu="$FLY2TWIN_WORK/environment/native/bin/python"
cpu="$(dirname "$repo")/s20_work/method_baselines/environments/pgsr_r0/bin/python"
work="$FLY2TWIN_WORK/phase10_tum_quality_20261212/run_001/training"
printf -v id '%06d' "${1:?selected iteration}"
candidate="$work/H2-seed42"
verification="$work/verification/$id"
dev_score="$verification/ply_score/evaluation.json"
ref="$work/references/R0"
dev="$verification/ply_dev"
train_ref="$work/references/R0_train_diagnostics"
train_new="$verification/ply_train"

if [[ ! -s "$dev_score" ]]; then
    "$gpu" -m scripts.phase10.training.score_dev H2 "$dev" "$verification/ply_score"
fi
"$gpu" -m scripts.phase10.training.verify_export "$candidate/dev_$id" "$dev" "$verification/ply_readback.json"
"$gpu" -m scripts.phase10.training.score_train_diagnostics "$train_ref" H2 "$train_new" \
    "$dev_score" "$verification/train_diagnostics"
"$gpu" -m scripts.phase10.training.roi_board "$verification/roi" \
    --model R0 "$ref" --model H1-30k "$work/H1-seed42/dev_030000" --model H2 "$dev" \
    --train R0 "$train_ref" --train H2 "$train_new"
"$cpu" -m scripts.phase10.training.collect "$work/summary"
"$gpu" -m scripts.phase10.training.cost "$work/summary"
