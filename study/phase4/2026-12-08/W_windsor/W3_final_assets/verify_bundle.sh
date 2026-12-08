#!/usr/bin/env bash
set -euo pipefail
module=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$module" rev-parse --show-toplevel)
cd "$repo"
source scripts/truck/env.sh
selected=$(realpath "${1:?Pass the selected Windsor model directory}")
bundle=$(realpath -m "${2:?Pass a new Phase IV bundle directory}")
port=${3:-8784}
mkdir -p "$bundle"
cpu_python="$repo/../s20_work/method_baselines/environments/pgsr_r0/bin/python"
native="$FLY2TWIN_WORK/environment/native/bin/python"
trap 'exit 143' TERM
trap 'exit 130' INT
start_time=$(date -Is)
echo "$start_time" > "$bundle/verify.start"
trap 'result=$?; echo "$result" > "$bundle/verify.rc"; date -Is > "$bundle/verify.end"' EXIT
CUDA_VISIBLE_DEVICES= /usr/bin/time -v -o "$bundle/package.time" "$cpu_python" -B "$module/package_asset.py" \
  "$selected" "$bundle" > "$bundle/package.log" 2>&1
node study/phase2/2026-12-01/M7_raw_video/browser.cjs "$bundle" "$native" browser_sha > "$bundle/browser-sha.log" 2>&1
"$native" -B -m scripts.reproduction.round2_serve --root "$bundle/showcase" --port "$port" > "$bundle/serve-verification.log" 2>&1 &
verify_server=$!
trap 'result=$?; kill "$verify_server" || true; echo "$result" > "$bundle/verify.rc"; date -Is > "$bundle/verify.end"' EXIT
url="http://127.0.0.1:$port/"
for _ in {1..50}; do
  if curl --silent --fail "$url" -o /dev/null; then break; fi
  sleep 0.2
done
curl --fail --silent --range 0-127 --output "$bundle/range-128.bin" --dump-header "$bundle/range.headers" "${url}video/walkthrough.mp4"
[[ $(wc -c < "$bundle/range-128.bin") == 128 ]]
node scripts/truck/browser_check.cjs "$url" windsor "$bundle/browser_surface" > "$bundle/browser-surface.log" 2>&1
"$native" -B - "$bundle" <<'PY'
from pathlib import Path
import sys, json
p=Path(sys.argv[1]); load=lambda k: json.loads((p/k).read_text())
a,b,c=load("browser_sha/report.json"),load("browser_surface/report.json"),load("readback.json")
assert a["passed"] and len(a["pageErrors"])+len(a["httpErrors"])==0
assert a["fullWebModelSha256"]==c["web_high"]["sha256"] and a["gaussians"]==c["full_sh3"]
assert b["surface"]["queries"]>0 and not b["errors"] and b["surface"]["triangles"]==c["geometry"]["triangles"]
assert a["movedCameraPosition"]!=a["initialCameraPosition"] and b["points"]["points"]>0
assert "206 Partial Content" in (p/"range.headers").read_text()
PY
# The optional release file lets browser verification overlap a reserved training slot.
if [[ -n "${4:-}" ]]; then
  while [[ ! -e "$4" ]]; do sleep 1; done
fi
(
  flock -x 9
  nvidia-smi --query-compute-apps=pid,gpu_uuid,used_gpu_memory --format=csv,noheader > "$bundle/reopen-apps-before.csv"
  nvidia-smi --query-gpu=name,uuid,driver_version,memory.free,temperature.gpu --format=csv > "$bundle/reopen-admission.csv"
  CUDA_VISIBLE_DEVICES=0 /usr/bin/time -v -o "$bundle/ply.time" "$native" -B "$module/render_asset.py" \
    "$bundle/asset/export" "$bundle/reopened" --reference "$selected/evaluation/ply-1024" > "$bundle/ply.log" 2>&1
) 9>"$FLY2TWIN_WORK/environment/continuation/gpu.lock"
