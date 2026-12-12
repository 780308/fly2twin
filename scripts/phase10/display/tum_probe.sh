#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$repo"
run=$(realpath "${1:?run directory}")
package=$(realpath "${2:?full particle USD package}")
output=$(realpath -m "${3:?new probe directory}")
previous=$(realpath ../fly2twin_work/phase9_completion_20261211)
export FLY2TWIN_PROBE_PACKAGE="$package" FLY2TWIN_PROBE_CAMERA="$run/display/tum_probe_cameras.json"
export FLY2TWIN_XVFB_BIN="$previous/native_graphics_tools_001/usr/bin/Xvfb"
export FLY2TWIN_RTX_CACHE="$run/display/rtx_cache" FLY2TWIN_PROBE_TIMEOUT=600
exec scripts/phase9/native_recovery/run_probe.sh "$output" --windowed --viewport --calibrated-field "${@:4}"
