#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
work=$(dirname "$repo")/fly2twin_work
replay=$(realpath "${1:?existing C0/C1/C3 replay directory}")
run=$(realpath -m "${2:?new output directory}")
mkdir "$run"
export PYTHONPATH="$repo/study/phase3/2026-12-05/S20_calibration:$repo/study/phase2/2026-12-01/M6_navigation"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python="$work/environment/native/bin/python"
code="$repo/scripts/phase9/calibration"
{
    date -u +%FT%TZ
    sha256sum "$code/"*.py "$code/run.sh"
    "$python" -B -c 'import numpy, scipy, cv2, pycolmap, sys; print(sys.version); print(numpy.__version__, scipy.__version__, cv2.__version__, pycolmap.__version__)'
} > "$run/identity.txt"
stage() {
    local name=$1
    shift
    set +e
    /usr/bin/time -v -o "$run/$name.time" "$python" -B "$code/$name.py" "$@" > "$run/$name.log" 2>&1
    local rc=$?
    set -e
    echo "$rc" > "$run/$name.rc"
    return "$rc"
}
stage structure --replay "$replay" --out "$run/fit"
stage validate --replay "$replay" --fit "$run/fit/fit.json" --out "$run/holdout"
stage surfaces --replay "$replay" --fit "$run/fit/fit.json" --out "$run/surfaces"
stage compare --fit "$run/fit/fit.json" --heldout "$run/holdout" --out "$run/comparison"
