# 工程路线运动复跑

在 Fly2Twin 仓库根目录运行。下面的 `n` 是本次复跑的新目录。模型与训练输入来自原有只读目录。用 `nvidia-smi` 复核 GPU 余量后，顺序执行录像；无头求解用 CPU。

```bash
set -eu
h=$(realpath ../fly2twin_work/phase9_20261211)
r=$(realpath ../fly2twin_work/phase9_completion_20261211)
s=$(realpath ../fly2twin_work/phase2_20261201/m6_public_rgbd_01)
n="$r/motion_reproduction_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$n"
d=study/phase9/2026-12-11/P0_tum_3dgs/configs
py=../fly2twin_work/environment/native/bin/python
pg=../s20_work/method_baselines/environments/pgsr_r0/bin/python
ff=../s20_work/method_baselines/tools/ffmpeg_imageio_0_6_0/ffmpeg-linux-x86_64-v7.0.2
fp=../s20_work/calibration_environment/li_init_ros1/bin/ffprobe
font=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc
shots="$h/visual_t2_eng_camera_002/shot_sequence.json"
mesh="$s/survey/registered_rgbd_tsdf.ply"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python3 scripts/phase9/native_recovery/survey_package.py "$h/eng_t0_assets_002" "$shots" "$n/t0"
bash scripts/phase9/visual/isaac_gaussian.sh "$n/t0" "$r/t3_fit_001/export" "$n/t3"
for rep in 1 2; do
  bash scripts/phase9/navigation/run.sh "$n/t3/package/tum_gaussian_patrol.usda" dry "$n/physx_$rep"
  "$py" scripts/phase9/visual/compare_motion.py "$h/eng_t0_physx_001" "$n/physx_$rep" "$d/tum_motion_gates.json" "$n/pair_$rep" --arm T3
done
bash scripts/phase9/navigation/run.sh "$n/t0/tum_patrol.usda" record "$n/t0_film"
"$py" scripts/phase9/native_recovery/encode_film.py "$n/t0_film" "$h/eng_t0_physx_001" "$n/t0_media" "$ff" "$fp" t0
mkdir "$n/plates"
for f in 275 094; do
  CUDA_VISIBLE_DEVICES='' "$py" -m scripts.phase9.visual.cpu_gaussian_plate "$s/survey" "$h/visual_t2_eng_camera_002/camera_$f.json" "$r/t3_fit_001/export" "$n/plate_$f" "$d/protocol.json"
  ln -s "../plate_$f/background.npz" "$n/plates/$f.npz"
done
for mask in shared-measured-surface own-geometry; do
  CUDA_VISIBLE_DEVICES='' "$pg" -m scripts.phase9.visual.composite_motion "$shots" "$h/visual_t2_cad_002/cad_parts.npz" "$mesh" "$n/plates" "$n/physx_1" "$n/$mask" "$ff" "$fp" "$font" --occlusion "$mask" --matching-t0 "$h/eng_t0_physx_001" --arm T3
done
CUDA_VISIBLE_DEVICES='' "$pg" -m scripts.phase9.native_recovery.bake_surface "$mesh" "$shots" "$n/plates" "$n/bake"
docker run --rm --runtime runc --network none -u "$(id -u):$(id -g)" -e HOME=/tmp -e NVIDIA_VISIBLE_DEVICES=void -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD/scripts:/scripts:ro" -v "$n:/work" --entrypoint bash isaac-sim-5.0.0-turbovnc:local -c 'lib=$(find /isaac-sim/extscache -maxdepth 1 -type d -name "omni.usd.libs-*" | head -1); export PYTHONPATH="$lib" LD_LIBRARY_PATH="$lib/bin:$lib/lib"; /isaac-sim/python.sh -B /scripts/phase9/native_recovery/bake_usd.py /work/t0 /work/bake/surface.npz /work/surface'
bash scripts/phase9/navigation/run.sh "$n/surface/tum_patrol.usda" record "$n/surface_film"
"$py" scripts/phase9/native_recovery/encode_film.py "$n/surface_film" "$h/eng_t0_physx_001" "$n/surface_media" "$ff" "$fp" t3_surface
CUDA_VISIBLE_DEVICES='' "$pg" -m scripts.phase9.native_recovery.compare_native "$n/t0_film" "$n/surface_film" "$s/survey" "$s/input/rgbd_dataset_freiburg1_room" "$n/bake/surface.npz" "$shots" "$n/comparison"
```

Isaac Sim 6 的最后一次同机位对照使用以下命令。它会先取得立方体、同机位实测表面和粒子显隐原始 PNG，达到预定可见性门后才进入动态录制。本机此次在显隐对照退出。

```bash
export FLY2TWIN_PROBE_PACKAGE="$n/t3/package"
export FLY2TWIN_XVFB_BIN="$r/native_graphics_tools_001/usr/bin/Xvfb"
export FLY2TWIN_RTX_CACHE="$n/rtx_cache" FLY2TWIN_PROBE_TIMEOUT=950
scripts/phase9/native_recovery/run_probe.sh "$n/isaac6" --windowed --viewport --renderer PathTracing --explicit-material --count 977383 --film
```
