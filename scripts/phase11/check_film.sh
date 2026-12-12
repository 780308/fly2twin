#!/usr/bin/env bash
set -euo pipefail
source scripts/phase11/env.sh
base=$old/film/formal/takes/M-RGB
take=$run/native/RGB-color-film
fp=$(dirname "$repo")/s20_work/calibration_environment/li_init_ros1/bin/ffprobe
test -s "$take/capture_receipt.json"
scripts/phase10/film/verify.sh "$take" "$run/verified" --matched "$base"
"$py" -m scripts.phase10.film.media pair "$base" "$take" "$run/paired" "$ff" "$fp" \
    --old-label '照片基线 · M-RGB / C0' --label '照片候选 · RGB / C-color' --dev-plan "$PHASE10_DEV_PLAN"
