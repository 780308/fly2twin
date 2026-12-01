#!/usr/bin/env bash
set -euo pipefail
d6_code="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
d6_pass="$(realpath "$1")"
d6_save="$2"
d6_lock="$3"
mkdir "$d6_save"
d6_save="$(realpath "$d6_save")"
cp "$d6_pass/truck_collision.usda" "$d6_save/"
d6_name="fly2twin-d6-viewport-$(date -u +%H%M%S)-$$"
exec 9<>"$d6_lock"
if ! flock -n 9; then
    printf 'project GPU lock busy\n' > "$d6_save/blocked.txt"
    printf '75\n' > "$d6_save/exit_code"
    exit 75
fi
d6_free=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits)
printf 'peak budget %d MiB with 20%% headroom\n' "$((d6_free * 4 / 5))" > "$d6_save/gpu_admission.txt"
if (( d6_free < 5500 )); then
    printf 'available %s MiB is below bounded viewport probe gate\n' "$d6_free" > "$d6_save/blocked.txt"
    exit 75
fi
d6_floor=$(((d6_free + 4) / 5))
timeout 125 docker run --rm --name "$d6_name" --gpus '"device=0"' --network none --user "$(id -u):$(id -g)" \
  --tmpfs "/.cache:rw,uid=$(id -u),gid=$(id -g),mode=0750,size=1g" \
  --tmpfs "/.nvidia-omniverse:rw,uid=$(id -u),gid=$(id -g),mode=0750,size=128m" \
  -e NVIDIA_DRIVER_CAPABILITIES=graphics,utility,compute --mount "type=bind,src=$d6_save,dst=/d6" \
  --mount "type=bind,src=$d6_code,dst=/d6code,readonly" --entrypoint /isaac-sim/kit/kit \
  isaac-sim-5.0.0-turbovnc:local /d6code/screenshot.kit --no-window --portable --portable-root /tmp/ft6shot \
  --exec /d6code/isaac_screenshot.py > "$d6_save/kit.log" 2>&1 &
d6_runner=$!
printf 'timestamp_utc,free_mib,used_mib,utilization_percent,temperature_c\n' > "$d6_save/gpu.csv"
while kill -0 "$d6_runner" 2>/dev/null; do
    d6_stat=$(nvidia-smi --id=0 --query-gpu=memory.free,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits)
    printf '%s,%s\n' "$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ)" "$d6_stat" >> "$d6_save/gpu.csv"
    if (( ${d6_stat%%,*} < d6_floor )); then
        printf 'available memory fell below %d MiB\n' "$d6_floor" > "$d6_save/blocked.txt"
        docker stop --timeout 2 "$d6_name" >/dev/null || true
        break
    fi
    if [[ -s "$d6_save/screenshot.json" ]] && python3 - "$d6_save" <<'PY_CHECK'
import hashlib
import json
from pathlib import Path
import sys

folder = Path(sys.argv[1])
try:
    card = json.loads((folder / "screenshot.json").read_text())
    image = (folder / "isaac_viewport.png").read_bytes()
    stage = (folder / "truck_collision.usda").read_bytes()
    assert card["status"] == "PASS"
    assert card["rgb_shape"] == [500, 800, 3] and card["rgb_standard_deviation"] >= 8
    assert card["screen_sha256"] == hashlib.sha256(image).hexdigest()
    assert card["usd_sha256"] == hashlib.sha256(stage).hexdigest()
except (OSError, ValueError, KeyError, AssertionError):
    sys.exit(1)
PY_CHECK
    then
        printf 'Wrapper verified complete PNG and matching USD before closing the viewport container.\n' > "$d6_save/cleanup.txt"
        docker stop --timeout 5 "$d6_name" >/dev/null || true
        break
    fi
    sleep .35
done
set +e
wait "$d6_runner"
d6_exit=$?
set -e
printf '%s\n' "$d6_exit" > "$d6_save/exit_code"
exit "$d6_exit"
