#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
review_dir=$(mktemp -d)
trap 'rm -f "$review_dir/triangles.so" && rmdir "$review_dir"' EXIT
export CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PHASE15_TRIANGLES_SO="$review_dir/triangles.so"
cd "$review_dir"
c++ -O3 -shared -fPIC "$HERE/triangles.cc" -o "$PHASE15_TRIANGLES_SO"
for check in rankcheck pairs pnp provenance rays
do
  /home/dongxianghong/projects/s20_work/method_baselines/environments/p1_3dgs/bin/python -B "$HERE/$check.py"
done
