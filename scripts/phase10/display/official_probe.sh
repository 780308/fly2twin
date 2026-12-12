#!/usr/bin/env bash
# Run the official converted sample at a calibrated, independently rendered view.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$repo"
run=$(realpath "${1:?run directory}")
view=${2:-0}
official="$run/decisions/official"
output="$run/display/flowers_view_${view}"
if [[ -e "$output" ]]; then echo "Probe output exists: $output" >&2; exit 1; fi
export FLY2TWIN_PROBE_PACKAGE="$official" FLY2TWIN_PROBE_CAMERA="$official/camera_$view.json"
previous=$(realpath ../fly2twin_work/phase9_completion_20261211)
export FLY2TWIN_XVFB_BIN="$previous/native_graphics_tools_001/usr/bin/Xvfb"
export FLY2TWIN_RTX_CACHE="$run/display/rtx_cache" FLY2TWIN_PROBE_TIMEOUT=600
count=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["point_count"])' "$FLY2TWIN_PROBE_CAMERA")
exec scripts/phase9/native_recovery/run_probe.sh "$output" --windowed --viewport --count "$count"
