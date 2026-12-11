#!/usr/bin/env bash
set -euo pipefail
here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(realpath "$here/../../..")
project=$(dirname "$repo")
work="$project/fly2twin_work"
runs="$work/phase9_20261211"
run_id=${1:?Provide a fresh engineering run ID}
[[ "$run_id" =~ ^eng_[a-zA-Z0-9_-]+$ ]]
survey="$work/phase2_20261201/m6_public_rgbd_01/survey"
py="$work/environment/native/bin/python"
root="$runs/$run_id"
mkdir "$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$work/phase2_20261201/m2_trace_01/plot_packages"
docker_cpu=(docker run --rm --runtime runc --network none --user "$(id -u):$(id -g)" -e HOME=/tmp
    -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1
    -v "$repo:/repo:ro" -v "$survey:/survey:ro" -v "$work/phase8_20261210/package_001:/source:ro"
    -v "$root:/runs" --entrypoint /bin/bash isaac-sim-5.0.0-turbovnc:local)
usd_args='lib=$(find /isaac-sim/extscache -maxdepth 1 -name "omni.usd.libs-*" -type d | head -1)
    export PYTHONPATH="$lib" LD_LIBRARY_PATH="$lib/bin:$lib/lib"
    exec /isaac-sim/python.sh -B "$@"'
sha256sum "$here/"*.py "$here/run.sh" > "$root/engineering_source.sha256"
"$py" -B "$here/projective_map.py" --survey "$survey" --strict "$runs/nav_tum_map_002" --out "$root/map"
"$py" -B "$repo/scripts/phase9/navigation/route.py" "$root/map/conservative_navigation_map.npz" \
    "$runs/nav_tum_usd_002/model.json" "$root/route" --observed "$root/map/observed_free_map.npz"
"${docker_cpu[@]}" -c "$usd_args" engineering /repo/scripts/phase9/navigation/package.py tum \
    /source /runs/map /runs/route/route.json /runs/t0_assets --tsdf /survey/registered_rgbd_tsdf.ply
"$py" -B "$here/compose_pair.py" "$root/t0_assets" "$runs/visual_t2_tum_usd_002/package" "$root/t2_assets"
"$repo/scripts/phase9/navigation/run.sh" "$root/t0_assets/tum_patrol.usda" dry "$root/t0_physx"
"$repo/scripts/phase9/navigation/run.sh" "$root/t2_assets/tum_gaussian_patrol.usda" dry "$root/t2_physx"
"$py" -B "$here/verify_pair.py" --strict "$runs/nav_tum_map_002/conservative_navigation_map.npz" \
    --map-evidence "$root/map/observed_free_map.npz" --t0-assets "$root/t0_assets" --t2-assets "$root/t2_assets" \
    --t0-run "$root/t0_physx" --t2-run "$root/t2_physx" --out "$root/pair"
"${docker_cpu[@]}" -c "$usd_args" engineering /repo/scripts/phase9/engineering/readback_usd.py \
    /runs/t0_assets/tum_patrol.usda /runs/t2_assets/tum_gaussian_patrol.usda /runs/pair/usd_readback.json
"$py" -B "$here/overview.py" --strict "$runs/nav_tum_map_002/conservative_navigation_map.npz" \
    --engineering "$root/map/conservative_navigation_map.npz" --strict-route "$runs/nav_tum_route_001/route.json" \
    --route "$root/route/route.json" --trajectory "$root/t0_physx/trajectory_tum_patrol.csv" \
    --out "$root/pair/strict_vs_engineering.webp"
