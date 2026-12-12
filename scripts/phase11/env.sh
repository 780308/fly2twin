# Source from the research worktree.
repo=$(git rev-parse --show-toplevel)
work=$(realpath "${FLY2TWIN_WORK:-$(dirname "$repo")/fly2twin_work}")
old=$work/phase10_tum_quality_20261212/run_001
run=$work/phase11_tum_pipeline_quality_20261212/run_001
py=$(dirname "$repo")/s20_work/method_baselines/environments/pgsr_r0/bin/python
ff=$(dirname "$repo")/s20_work/method_baselines/tools/ffmpeg_imageio_0_6_0/ffmpeg-linux-x86_64-v7.0.2
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$repo:$old/display/usd_python:$work/environment/truck/metrics"
export PHASE10_WORK_ROOT="$work" PHASE10_ISAAC_CACHE="$run/isaac_cache" PHASE10_DEV_PLAN="$run/plan/dev_plan.json"
export TORCH_HOME="$work/models/torch"
echo "Inputs $work $old ; outputs $run $repo/study/phase11" >&2
