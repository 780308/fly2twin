#!/usr/bin/env bash
# Rebuild Phase VI in a new output directory, using immutable Phase II/V inputs.
set -euo pipefail
here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(git -C "$here" rev-parse --show-toplevel)
work=$(dirname "$repo")/fly2twin_work
python_bin=${PHASE6_PYTHON:-$work/environment/native/bin/python}
out=$(realpath -m "${1:?specify a new directory for the experiment}")
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
sim="$here/dynamics/run.sh"
check_pass() {
    "$python_bin" - "$1/physx_execution.json" "$2" <<'PY'
import json,sys
from pathlib import Path
x=json.loads(Path(sys.argv[1]).read_text())
if x['pass_count']!=int(sys.argv[2]) or x['runs_n']!=int(sys.argv[2]):
    raise SystemExit(f"Gate failed: {x['pass_count']} / {x['runs_n']} in {sys.argv[1]}")
PY
}
"$sim" flat "$out/flat"
check_pass "$out/flat" 24
"$sim" scene "$out/braking" "$here/dynamics/flat_braking.json"
check_pass "$out/braking" 10
for scene in s20 tum; do
    "$python_bin" "$here/scenes/prepare.py" "$scene" "$out/${scene}_plan"
    "$sim" scene "$out/$scene" "$out/${scene}_plan/experiment.json"
    check_pass "$out/$scene" 5
    "$python_bin" "$here/scenes/route_audit.py" "$out/${scene}_plan" "$out/$scene" "$out/${scene}_sweeps.json"
    "$python_bin" "$here/scenes/present.py" "$out/$scene" "$out/${scene}_view" --plan "$out/${scene}_plan"
done
"$python_bin" "$here/scenes/present.py" "$out/flat" "$out/flat_view"
"$python_bin" "$here/scenes/terrain_case.py" "$out/s20_plan" "$out/grade_plan"
"$sim" scene "$out/grade" "$out/grade_plan/experiment.json"
check_pass "$out/grade" 2
"$python_bin" "$here/scenes/guard_case.py" "$out/s20_plan" "$out/guard_plan"
# The simulator labels deliberately unreachable route goals FAIL. Read the actual
# termination and safety evidence before accepting this negative-control experiment.
if ! "$sim" scene "$out/guard" "$out/guard_plan/experiment.json"; then
    test -s "$out/guard/physx_execution.json"
fi
"$python_bin" - "$out/guard/physx_execution.json" <<'PY'
import json,sys
from pathlib import Path
rows=json.loads(Path(sys.argv[1]).read_text())['executions']
assert len(rows)==2 and all(r['termination']=='virtual_unknown_guard' and r['guard_stops_n']>0 and
    r['collision_events_n']==0 and r['min_map_swept_clearance_m']>=.05+.1/(2**.5) for r in rows)
PY
"$python_bin" "$here/scenes/sensor_case.py" "$out/s20_plan" "$out/l2_plan"
"$sim" scene "$out/l2" "$out/l2_plan/experiment.json"
check_pass "$out/l2" 1
"$python_bin" "$here/scenes/present.py" "$out/l2" "$out/l2_view" --plan "$out/l2_plan"
for scene in flat s20 tum l2; do
    "$sim" replay "$out/${scene}_reopen" "$out/$scene/replay.json"
    "$python_bin" "$here/dynamics/verify_replay.py" "$out/$scene" "$out/${scene}_reopen" > "$out/${scene}_replay.json"
done
