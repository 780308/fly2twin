#!/usr/bin/env bash
set -eu
p3_dir=$(cd "$(dirname "$0")" && pwd)
p3_repo=$(cd "$p3_dir/../../../.." && pwd)
p3_work=$(cd "$p3_repo/../fly2twin_work" && pwd)
p3_root="$p3_work/phase3_20261205"
p3_run_id=${1:?pass a unique p3_ run ID}
[[ "$p3_run_id" =~ ^p3_[0-9A-Za-z_-]+$ ]]
p3_out="$p3_root/$p3_run_id"
mkdir "$p3_out"
p3_python="$p3_work/environment/native/bin/python"
export PYTHONPATH="$p3_repo:$p3_work/phase2_20261201/m2_trace_01/plot_packages"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$p3_out/mpl"
export CUDA_VISIBLE_DEVICES=""
printf 'stage,start_utc,end_utc,exit_code,stdout,stderr\n' > "$p3_out/run_receipts.csv"

run_stage() {
    local stage=$1 started ended code
    started=$(date -u +%FT%TZ)
    code=0
    timeout 5400 "$p3_python" -B "$p3_dir/experiment.py" "$stage" "$p3_out" > "$p3_out/$stage.stdout" 2> "$p3_out/$stage.stderr" || code=$?
    ended=$(date -u +%FT%TZ)
    printf '%s,%s,%s,%s,%s,%s\n' "$stage" "$started" "$ended" "$code" "$stage.stdout" "$stage.stderr" >> "$p3_out/run_receipts.csv"
    return "$code"
}

p3_exit=0
p3_primary=${2:-}
if [[ -n "$p3_primary" ]]; then
    [[ "$p3_primary" =~ ^p3_[0-9A-Za-z_-]+$ && "$p3_primary" != "$p3_run_id" ]]
    p3_source="$p3_root/$p3_primary"
    test -f "$p3_source/diagnosis/interventions_locked.json"
    test -f "$p3_source/weighted/export/images.bin"
    ln -s "$p3_source/diagnosis" "$p3_out/diagnosis"
    ln -s "$p3_source/weighted" "$p3_out/weighted"
    {
        git -C "$p3_repo" rev-parse HEAD
        sha256sum "$p3_dir/experiment.py" "$p3_dir/run_cycle.sh" "$p3_source/artifacts.sha256" \
            "$p3_source/diagnosis/interventions_locked.json" "$p3_source/weighted/models.json"
    } > "$p3_out/reused_receipts.txt"
    run_stage pruned || p3_exit=$?
    run_stage evaluate || p3_exit=$?
else
    run_stage diagnose || p3_exit=$?
    if [[ "$p3_exit" == 0 ]]; then
        run_stage neutral || p3_exit=$?
        run_stage weighted || p3_exit=$?
        run_stage pruned || p3_exit=$?
        run_stage evaluate || p3_exit=$?
    fi
fi
printf '%s\n' "$p3_exit" > "$p3_out/exit_code.txt"
(
    cd "$p3_out"
    find . -type f ! -name 'artifacts.sha256' -print0 | sort -z | xargs -0 sha256sum > artifacts.sha256
)
exit "$p3_exit"
