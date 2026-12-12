#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
output=$(phase10_path "${1:?new output directory for reproduced training}")
mkdir "$output"
arm=$(phase10_get arm)
step=$(phase10_get step)
seed=$(phase10_get seed)
nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv
opts=()
if [[ "$(phase10_get init_count)" == 60000 ]]; then opts+=(--seed-path "$phase10_training/independent_init/H2.npz"); fi
first=$((step>30000 ? 30000 : step))
"$phase10_python" -u -m scripts.phase10.training.fit train "$arm" "$output/fit" --cap 1500000 --seed "$seed" --until "$first" "${opts[@]}"
if ((step > 30000)); then
    "$phase10_python" -u -m scripts.phase10.training.fit train "$arm" "$output/fit" --cap 1500000 --seed "$seed" --until "$step" --extend --resume "$output/fit/restart.pt" "${opts[@]}"
fi
"$phase10_python" -m scripts.phase10.training.fit export "$output/fit/restart.pt" "$output/model"
