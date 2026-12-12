#!/usr/bin/env bash
# Single GPU. Use the frozen training-only atlas, without a second assignment pass.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/phase10/reproduce/common.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step=${1:?H2 final optimizer step required}
printf -v id '%06d' "$step"
render="$phase10_run/display"
export_dir="$phase10_training/H2-seed42/model_$id/export"
surface="$render/M-GS-new-cloud.ply"
test -s "$export_dir/gaussians.ply"
test ! -e "$render/M-GS-new"
test ! -e "$render/M-GS-new.png"
nvidia-smi --query-gpu=name,memory.free,utilization.gpu,temperature.gpu --format=csv
test "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 3650
"$phase10_python" -m scripts.phase10.display.plates "$export_dir/gaussians.ply" "$render/atlas_final" \
    "$phase10_survey/survey.npz" "$render/M-GS-new.png" --surface-cloud "$surface"
PYTHONPATH="$render/usd_python:$PYTHONPATH" "$phase10_python" -m scripts.phase10.display.package \
    "$phase10_base" "$render/atlas_final/layout.npz" "$render/M-GS-new.png" "$render/M-GS-new/"

"$phase10_python" - <<'PY'
from scripts.phase10.training.inputs import RUN, read, digest
d = RUN / 'display'
layout = read(d / 'atlas_final/layout.json')
packages = [read(d / arm / 'package_receipt.json') for arm in ['M-GS-old','M-GS-new','M-RGB']]
assert all(p['layout_sha256'] == layout['layout_sha256'] for p in packages)
for name in ['measured_collision.usdc','burger_dynamics.usda','robot_visual.usdc','costmap.npz','route.json']:
    assert len({p['sha256'][name] for p in packages})==1
a,b = [read(d / (arm + '.json')) for arm in ['M-GS-old','M-GS-new']]
assert [r['frame'] for r in a['sources']] == [r['frame'] for r in b['sources']]
assert len(set(p['sha256']['appearance.png'] for p in packages))==3
assert digest(d / 'M-GS-new/appearance.png') == b['atlas_sha256']
print('Three packages, identical assignments and physics, different textures.',len(a['sources']),b['count'])
PY
