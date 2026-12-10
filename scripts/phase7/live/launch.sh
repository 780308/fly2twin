#!/usr/bin/env bash
# Start an independent Isaac Sim process; the current GUI process is untouched.
set -euo pipefail
here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
bundle=$(realpath "$here/../../..")
sim=${PHASE7_LIVE_ISAAC_ROOT:-/isaac-sim}
mode=gui
if [[ "${1:-}" == --cpu-check ]]; then
    mode=cpu
    shift
fi
case_id=${1:-closed_loop}
view=${2:-follow}
case "$case_id" in
    closed_loop|narrow_measured|narrow_reference|control_no_obstacle|dynamic_obstacle) ;;
    *) printf 'Unknown patrol case: %s\n' "$case_id" >&2; exit 2 ;;
esac
case "$view" in
    follow|area) ;;
    *) printf 'View must be follow or area.\n' >&2; exit 2 ;;
esac
if [[ "$mode" == gui && -z "${DISPLAY:-}" ]]; then
    shopt -s nullglob
    screens=(/tmp/.X11-unix/X*)
    if (("${#screens[@]}" != 1)); then
        printf 'Run from a TurboVNC terminal with DISPLAY set.\n' >&2
        exit 2
    fi
    export DISPLAY=":${screens[0]##*/X}"
fi
(cd "$bundle" && sha256sum --check --quiet inputs.sha256)
mkdir -p "$bundle/runs"
run=$(mktemp -d "$bundle/runs/${case_id}_${mode}_XXXXXXXX")
if [[ "$(id -u)" == 0 ]]; then
    chown --reference="$bundle" "$run"
fi
printf 'Isaac Sim run and log: %s\n' "$run"
export PHASE7_LIVE_RUN="$run" PHASE7_LIVE_MODE="$mode" PHASE7_LIVE_CASE="$case_id" PHASE7_LIVE_VIEW="$view"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
cli=()
if [[ "$(id -u)" == 0 ]]; then
    cli+=(--allow-root)
fi
kit="$here/live.kit"
if [[ "$mode" == cpu ]]; then
    kit="$bundle/scripts/phase6/dynamics/cpu_physx.kit"
    cli+=(--no-window)
else
    if command -v nvidia-smi >/dev/null; then
        nvidia-smi --query-gpu=driver_version,memory.free,memory.total --format=csv > "$run/gpu_before.txt" || true
    fi
fi
exec "$sim/kit/kit" "$kit" "${cli[@]}" --portable --portable-root "$run/portable" \
    --exec "$here/live.py" > "$run/kit.log" 2>&1
