#!/usr/bin/env bash
set -euo pipefail
here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(git -C "$here" rev-parse --show-toplevel)
projects=$(dirname "$repo")
out=$(realpath "${1:?finished p4_* run directory}")
m5="$repo/study/phase2/2026-12-01/M5_mesh"
case "$out" in "$projects/fly2twin_work/phase3_20261205/p4_"*) ;; *) exit 2 ;; esac
rg -qx 'failed_arms=0' "$out/measurement_exit.txt"
export PYTHONPATH="$here:$m5" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$out/mpl"
cpus=${M5_CPUS:-24-27}

run_stage() {
  local label=$1
  local python=$2
  local script=$3
  local file="$out/logs/$label"
  local rc=0
  {
    printf 'started_utc=%s\nsource_commit=%s\ncommand=' "$(date -u +%FT%TZ)" "$(git -C "$repo" rev-parse HEAD)"
    printf '%q ' taskset -c "$cpus" "$python" -B -u "$here/$script" "$out"
    printf '\n'
    sha256sum "$here/$script" "$here/run_analysis.sh" "$here/extension.py" "$m5/measure.py" "$m5/summarize.py"
    "$python" -V
  } > "$file.meta"
  /usr/bin/time -v -o "$file.time" taskset -c "$cpus" "$python" -B -u "$here/$script" "$out" \
    > "$file.stdout" 2> "$file.stderr" || rc=$?
  printf 'finished_utc=%s\nexit_code=%s\n' "$(date -u +%FT%TZ)" "$rc" >> "$file.meta"
  printf '%s exit=%s\n' "$label" "$rc"
  cat "$file.stdout" "$file.stderr"
  return "$rc"
}
run_stage summarize "$projects/s20_work/method_baselines/environments/pgsr_r0/bin/python" summarize_extension.py
run_stage plot "$projects/s20_work/vidmap_s20_pilot/environment/vidmap-py310/bin/python" plot_extension.py
