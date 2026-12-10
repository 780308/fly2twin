#!/usr/bin/env bash
# Run the four CPU PhysX/RTX recordings in sequence and encode the complete delivery.
set -euo pipefail

here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
package=$(realpath "${1:?usage: run_delivery.sh PACKAGE EXPERIMENT NEW_RAW_DIRECTORY NEW_VIDEO_DIRECTORY}")
experiment=$(realpath "${2:?Provide the Phase VII experiment JSON}")
raw=$(realpath -m "${3:?Provide a new directory for the raw recordings}")
delivery=$(realpath -m "${4:?Provide a new directory for the delivery MP4s}")
ffmpeg=${PHASE7_FFMPEG:-ffmpeg}
ffprobe=${PHASE7_FFPROBE:-ffprobe}
python_bin=${PHASE7_VIDEO_PYTHON:-python3}

command -v "$ffmpeg" >/dev/null
command -v "$ffprobe" >/dev/null
command -v "$python_bin" >/dev/null
test ! -e "$delivery"
mkdir "$raw"
export PHASE7_CAPTURE_FPS=${PHASE7_CAPTURE_FPS:-15}
"$here/run_capture.sh" "$package" "$experiment" dynamic_obstacle follow,top "$raw/dynamic_obstacle"
"$here/run_capture.sh" "$package" "$experiment" narrow_measured follow,top "$raw/narrow_measured"
"$here/run_capture.sh" "$package" "$experiment" closed_loop follow,robot,overview "$raw/closed_loop"
"$here/run_capture.sh" "$package" "$experiment" control_no_obstacle follow "$raw/control_no_obstacle"
"$python_bin" "$here/encode.py" "$raw/closed_loop" "$raw/narrow_measured" "$raw/dynamic_obstacle" "$delivery" \
    --control "$raw/control_no_obstacle" --ffmpeg "$ffmpeg" --ffprobe "$ffprobe"
