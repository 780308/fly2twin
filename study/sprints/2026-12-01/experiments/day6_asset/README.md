# Day 6 复跑

从冲刺仓库根目录执行。CPU 网格和评价可在已有 PGSR 独立环境调用 Open3D 0.19；路径中 `depth_m.npy` 的数值在 D 数据里仍为任意工作单位。所有复跑写入新目录，历史相机、深度、图像和配准保持只读。

```bash
d6_code=study/sprints/2026-12-01/experiments/day6_asset
d6_work=../fly2twin_work
d6_run="$d6_work/sprint_20261201/d6_surface_$(date -u +%Y%m%dT%H%M%S)"
d6_python=/home/dongxianghong/projects/s20_work/method_baselines/environments/pgsr_r0/bin/python
mkdir "$d6_run"
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
CUDA_VISIBLE_DEVICES="" "$d6_python" -B -u "$d6_code/mesh_sweep.py" "$d6_work" "$d6_run/assets"
CUDA_VISIBLE_DEVICES="" "$d6_python" -B -u "$d6_code/score_assets.py" "$d6_run/assets" "$d6_run/evaluation"
d6_plot_python=/home/dongxianghong/projects/s20_work/vidmap_s20_pilot/environment/vidmap-py310/bin/python
MPLCONFIGDIR="$d6_run/evaluation/mpl" "$d6_plot_python" -B "$d6_code/plot.py" "$d6_run/evaluation"
```

了解尺度先打开评价目录的 `coordinates.json`，再打开 `comparison.csv` 对照分母。每候选 `raycast.jpg` 左为开发原图、右为正向首个三角面命中的工作深度，黑色像素表示该网格未提供命中。每个候选原始网格的实际路径和哈希在 `assets/run.json` 给出。基线的两个简化率与强化滤波共用一张原始 PLY。 [网格与评价](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_surface_01)

## Isaac Sim

当前镜像是本机 `isaac-sim-5.0.0-turbovnc:local`，实测镜像 ID 写在 CPU 产物。以下命令另起隔离容器，保持镜像之外的项目与已有服务路径独立。CPU 碰撞不暴露 GPU。

```bash
d6_sim="$d6_run/isaac_cpu"
"$d6_python" -B "$d6_code/prepare_sim.py" "$d6_run/assets" "$d6_sim"
d6_sim="$(realpath "$d6_sim")"
d6_code_abs="$(realpath "$d6_code")"
docker run --rm --runtime runc --network none --user "$(id -u):$(id -g)" \
  -e NVIDIA_VISIBLE_DEVICES=void --mount "type=bind,src=$d6_sim,dst=/d6" \
  --mount "type=bind,src=$d6_code_abs,dst=/d6code,readonly" --entrypoint /isaac-sim/kit/kit \
  isaac-sim-5.0.0-turbovnc:local /d6code/physx.kit --no-window --portable --portable-root /tmp/ft6 \
  --exec /d6code/isaac_physics.py
bash "$d6_code/capture.sh" "$d6_sim" "$d6_run/isaac_viewport" "$d6_work/environment/continuation/gpu.lock"
```

`truck_collision.usda` 可独立打开。展开 `/World/Truck` 查看可视网格和 collider，核对 Z-up、每单位 1 m 和扫描局部原点。随后查 `isaac_probe.json` 中命中对象、期望和实际距离。视口命令使用现有 GPU 主锁、有保证的空闲余量与隔离临时缓存。 [本轮 USD 与回执](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_isaac_04) · [研究报告](simulation_asset_study.md)
