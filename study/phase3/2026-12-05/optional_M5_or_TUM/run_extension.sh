#!/usr/bin/env bash
set -euo pipefail
here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(git -C "$here" rev-parse --show-toplevel)
projects=$(dirname "$repo")
m5="$repo/study/phase2/2026-12-01/M5_mesh"
phase_work="$projects/fly2twin_work/phase3_20261205"
out=$(realpath -m "${1:?pass a fresh p4_* run directory}")
cpus=${M5_CPUS:-24-27}
case "$out" in "$phase_work"/p4_*) ;; *) exit 2 ;; esac
mkdir "$out" "$out/logs"
export PYTHONPATH="$here:$m5" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python="$projects/s20_work/method_baselines/environments/pgsr_r0/bin/python"
{
  printf 'source_commit=%s\n' "$(git -C "$repo" rev-parse HEAD)"
  git -C "$repo" status --porcelain -- "$here"
  sha256sum "$here"/{run_extension.sh,extension.py} "$m5/measure.py" "$m5/summarize.py"
  printf 'hostname=%s\ncpu_affinity=%s\n' "$(hostname)" "$cpus"
  "$python" -V
  taskset -pc $$
  free -h
  df -h "$out"
} > "$out/run_identity.txt"

run_stage() {
  local label=$1
  shift
  local file="$out/logs/$label"
  local rc=0
  {
    printf 'started_utc=%s\ncommand=' "$(date -u +%FT%TZ)"
    printf '%q ' taskset -c "$cpus" "$python" -B -u "$here/extension.py" "$@"
    printf '\n'
    sha256sum "$here/extension.py" "$m5/measure.py"
  } > "$file.meta"
  /usr/bin/time -v -o "$file.time" taskset -c "$cpus" "$python" -B -u "$here/extension.py" "$@" \
    > "$file.stdout" 2> "$file.stderr" || rc=$?
  printf 'finished_utc=%s\nexit_code=%s\n' "$(date -u +%FT%TZ)" "$rc" >> "$file.meta"
  printf '%s exit=%s\n' "$label" "$rc"
  cat "$file.stdout" "$file.stderr"
  return "$rc"
}

run_stage preflight preflight "$out"
run_stage prepare prepare "$out"
failures=0
for budget in 8000000 16000000; do
  for seed in 42 31415 20261201; do
    for mesh in base_60k base_120k; do
      arm="${mesh}_area_${budget}_${seed}"
      if ! run_stage "$arm" arm "$out" "$mesh" "$budget" "$seed"; then
        failures=$((failures+1))
      fi
    done
  done
done
printf 'failed_arms=%s\nfinished_utc=%s\n' "$failures" "$(date -u +%FT%TZ)" > "$out/measurement_exit.txt"
test "$failures" -eq 0
