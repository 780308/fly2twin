#!/usr/bin/env bash
# Run from the Phase II checkout. Supply a fresh external run directory.
set -eo pipefail
run=$(realpath -m "${1:?supply the new run directory}")
mkdir "$run"
exec > >(tee "$run/run.log") 2>&1
trap 'rc=$?; echo "$rc" > "$run/exit_code"; date -Is > "$run/end.txt"' EXIT
source scripts/truck/env.sh
set -u
work="$FLY2TWIN_WORK"
src="$work/environment/truck/depth/vggt-original-a288dd0"
weights="$work/models/vggt-1b-860abec/model.safetensors"
prepared="$work/data/prepared/D"
export PYTHONPATH="$PWD:$work/environment/truck/depth/python:$PYTHONPATH"
date -Is > "$run/start.txt"
git rev-parse HEAD > "$run/git.txt"
sha256sum "$0" scripts/truck/{depth_vggt,depth_inputs,depth_fuse}.py "$prepared"/{manifest.json,selection.json,cameras.npz} "$src/_source.json" > "$run/identity.sha256"
nvidia-smi --query-gpu=uuid,memory.total,memory.free --format=csv > "$run/device.csv"
for schedule in 'W1 16 12 4' 'W2 16 8 8' 'W3 40 30 10'; do
    read -r arm first new overlap <<< "$schedule"
    date -Is
    set -x
    /usr/bin/time -v -o "$run/$arm.time" python -u scripts/truck/depth_vggt.py \
        --input "$prepared" --output "$run/$arm" --source "$src" --weights "$weights" \
        --width 392 --first "$first" --new "$new" --overlap "$overlap" \
        --device cpu --precision fp32 --threads 8 --head-chunk 2
    set +x
    for method in trajectory shared revisit; do
        args=(--scale-mode "$method")
        if [[ "$method" = revisit ]]; then args=(--scale-mode shared --revisit); fi
        /usr/bin/time -v -o "$run/$arm-$method.time" python -u scripts/truck/depth_fuse.py \
            --input "$prepared" --depth "$run/$arm" --output "$run/$arm-$method" \
            --study-diagnostics "${args[@]}"
    done
done
