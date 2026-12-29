#!/usr/bin/env bash
# Revalidate an existing Phase XV run in the original Git worktree. No inference or rebuild.
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset PYTHONOPTIMIZE
config_path() {
    python3 -B -c 'import json, os, sys
with open("scripts/phase12/server.json") as f:
    print(os.path.abspath(json.load(f)[sys.argv[1]]))' "$1"
}
cpu=$(config_path cpu_python)
usd=$(config_path usd)
root="$(config_path work)/phase15_task_real2sim"
test -x "$cpu"
test -d "$usd"
test -d "$root"
python3 -B -m scripts.phase15.recheck
"$cpu" -B -m scripts.phase15.inventory server --verify
for split in confirm dev
do
    for phase in regress diagnose
    do
        "$cpu" -B -m scripts.phase15.bench "$phase" --split "$split" --run replay_001 --verify
    done
done
"$cpu" -B -m scripts.phase15.ground --scene icl --run build_001 \
    --groups M36 G36 T36 R36_13 R36_37 R36_73 --verify
"$cpu" -B -m scripts.phase15.bench select --split dev --run acquisition_001 --primary X --verify
for phase in construction confirmation
do
    PYTHONPATH="$usd" "$cpu" -B -m scripts.phase15.release "$phase" --verify
done
"$cpu" -B -m scripts.phase15.ground --scene room --run build_001 --groups H M36 M90 --verify
"$cpu" -B -m scripts.phase15.ground --scene room --run rebuild_001 --groups M90 --verify
"$cpu" -B -m scripts.phase15.bench confirm --scene room --split confirm --capture prep_001/capture_001 \
    --run formal_001 --build build_001 --primary X --verify
"$cpu" -B -m scripts.phase15.bench repeat --scene room --split confirm --capture prep_001/capture_001 \
    --run repeat_001 --build rebuild_001 --primary X --verify
python3 -B scripts/phase15/review/independent_recount.py "$PWD"
python3 -B scripts/phase15/review/independent_depth.py "$PWD" "$root"
echo "PASS Phase XV server receipts, estimates, source z indices and repeat provenance"
