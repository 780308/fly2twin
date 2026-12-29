#!/bin/bash
# Verify completed stages, including their original parent bytes. No inference or scoring.
set -euo pipefail
cd "$(dirname "$0")/../.."
P="$(dirname "$PWD")"
R="$P/fly2twin_work/phase16_localization_retrieval"
C="$P/s20_work/method_baselines/environments/pgsr_r0/bin/python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$P/fly2twin_work/phase12_tum_real2sim_20261217/fixed/software/usd_python"
for file in study/phase16/evidence/locks/{inputs,development,confirmation,nomination}.json \
    "$R/room/confirm_001/all_blind.json" "$R/room/holdout_confirm_001/release_receipt.json"
do
    test -s "$file"
done
cmp scripts/phase16/server/job "$R/job"
cmp scripts/phase16/server/preflight.sh "$R/preflight.sh"
"$C" -B -m scripts.phase16.freeze --verify
"$C" -B -m scripts.phase16.confirm_lock
for split in dev confirm
do
    run="$split"_001
    for name in AlexNet NetVLAD
    do
        "$C" -B -m scripts.phase16.room_rank --run "$run" --split "$split" --descriptor "$name" --verify
    done
    for tool in X SIFT
    do
        "$C" -B -m scripts.phase16.full --run "$run" --split "$split" --tool "$tool" --verify
    done
    "$C" -B -m scripts.phase16.room_cases --run "$run" --split "$split" --world --verify
    "$C" -B -m scripts.phase16.score --run "$run" --scene room --verify
done
"$C" -B -m scripts.phase16.icl --verify
"$C" -B -m scripts.phase16.icl --verify --build build_quota36_001 --groups GQ36 TQ36
"$C" -B -m scripts.phase16.icl --verify --run low18_001 --build build_quota18_001 --groups GQ18 TQ18 MQ18
for run in direct00_001 direct11_001 repeat00_001 repeat11_001 repeatNet00_001 repeatNet11_001
do
    "$C" -B -m scripts.phase16.score --run "$run" --scene room --verify
done
for run in localize_001 low18_001 regAlex00_001 regAlex11_001 regNet00_001 regNet11_001
do
    "$C" -B -m scripts.phase16.score --run "$run" --scene icl --verify
done
python3 -B -m scripts.phase16.run_index
"$C" -B -m scripts.phase16.export_raw --verify
python3 -B -m scripts.phase16.tables
