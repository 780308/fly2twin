# 从原始 Freiburg1 Room 数据生成机器人场景

[观看实走](https://780308.github.io/fly2twin/showcase/phase12/) · [实际数据流](../../docs/pipeline/phase12_pipeline.md) · [本轮结果与边界](README.md)

## 在已配置服务器运行

进入研究分支的仓库根目录。验收工作树在 `/home/dongxianghong/projects/fly2twin_phase12_20261217`。代码与环境的路径按[服务器配置](../../scripts/phase12/server.json)从仓库根解析。脚本从指定原始数据和环境分配新目录，不需要下载旧实验包。

- `--raw` 指向解压后的 TUM RGB-D Freiburg1 Room，包含 `rgb/`、`depth/`、`rgb.txt`、`depth.txt`、`groundtruth.txt` 和 `accelerometer.txt`。路径中的旧阶段名仅说明这份原始数据所在的磁盘位置。
- `--root` 是可写的运行父目录。首次执行自动分配 `run_001`，再次执行取下一个可用编号。下文 `run_003` 是本轮验收实例。恢复自己的运行时，替换为终端打印的 `Output` 目录。
- 服务器已有 Docker、NVIDIA 驱动、Isaac Sim 5 固定镜像、两套 Python 3.11、CUDA 扩展、FFmpeg、`bwrap`、GNU time 与 `strace`。CAD 和软件依赖放在 `../fly2twin_work/phase12_tum_real2sim_20261217/fixed/`，校验信息见[环境与依赖](environment.json)。固定[机器人和航点](../../scripts/phase12/fixed/robot/)与[镜头](../../scripts/phase12/fixed/cameras.json)随源码维护。
- 单卡串行。4,100 MiB 是启动等待线，实录前空闲 4,451 MiB，建议至少 5 GiB 余量。每个阶段开始前至少保留 50 GiB 可用磁盘，建议再留 15 GiB 给一次常规运行。脚本会在显存不足时最多等 30 分钟，超时或中断后用下方恢复命令。
- 主推一套配置。训练侧 RGB-D 生成视觉面，H2 classic 训练 50,000 步。C0 将训练照片投到网格作为主片，另由同次训练的 H2 渲染源图制作对照片。固定路线、真值反馈、轮关节和接触动力学共用。

**全量只需一条命令**，内含预检、检查点、原生录制、重开验收和离线目录装配。

```bash
python3 -m scripts.phase12 run --config scripts/phase12/server.json --raw /home/dongxianghong/projects/fly2twin_work/phase2_20261201/m6_public_rgbd_01/input/rgbd_dataset_freiburg1_room --root /home/dongxianghong/projects/fly2twin_work/phase12_tum_real2sim_20261217
```

只看环境、原始文件摘要和可用资源时可单独预检。

```bash
python3 -m scripts.phase12 preflight --config scripts/phase12/server.json --raw /home/dongxianghong/projects/fly2twin_work/phase2_20261201/m6_public_rgbd_01/input/rgbd_dataset_freiburg1_room --root /home/dongxianghong/projects/fly2twin_work/phase12_tum_real2sim_20261217
```

## 查进度、恢复和复核

先查 `status.json` 的阶段、PID、日志和下一条命令。进程仍在时等待。退出后查看 `logs/<任务编号>/attempt.json` 和对应阶段日志。GPU 任务及每个运行目录都有排他锁。以下三条按需要单独使用。

```bash
python3 -m scripts.phase12 resume /home/dongxianghong/projects/fly2twin_work/phase12_tum_real2sim_20261217/run_003
python3 -m scripts.phase12 verify /home/dongxianghong/projects/fly2twin_work/phase12_tum_real2sim_20261217/run_003
python3 -m scripts.phase12 resume /home/dongxianghong/projects/fly2twin_work/phase12_tum_real2sim_20261217/run_003 --compare
```

`resume` 校验配置、实际源码、输入及产物 SHA-256，重算失效阶段和受影响的下游。有效训练断点保留优化器和随机状态。正式录像中断时整段从起点重录。过期结果移至 `superseded/`。`verify` 检查当前产物、重开模型与 USD、重新解码影片和验证交付清单，失败时不自动修复。`--compare` 是本轮研究复核选项，在完成 C0 的同一目录追加唯一 C1 比较，保留该选择供后续恢复。日常重建直接用全量命令。

## 先打开哪里

1. 打开 `delivery/index.html`，可离线播放主片、高斯纹理片和同帧对照。点下方阶段图追溯同一表面点。
2. 在 Isaac Sim 5 中加载 `delivery/scene/scene.usda` 查看场景，保留整个目录。要执行巡检控制器，使用上方实跑入口。高斯模型清单在 `delivery/model/export/scene.json`，完整文件为同目录 `gaussians.ply`。
3. 可选三维浏览。在 `delivery/` 或解压后的 `Fly2Twin-Phase12/` 目录运行 `python3 -m http.server 8090 --bind 127.0.0.1`，从刚才本地打开的页面底部进入查看器。按 V 在完整高斯和 60,000 个初始化点间切换，按 H 隐藏界面。首次需要加载约 354 MB，软件 WebGL 可能较慢。仅用这个简易服务器加载三维资源。播放影片仍直接双击本地页面，该服务器预览网页时拖动进度条曾超时。
4. 查 `checks/summary.json` 中的实际来源、物理、影片与模型判定。命令结束且 `status.json` 写明 `complete` 表示流程执行完毕。模型低于数值门时，`checks/summary.json` 会写明 `PARTIAL` 及 `model.failed_metrics`。验收样例保留了覆盖率未达标的结果。缺帧、错误引用、错配的检查点和篡改过的阈值会阻止装配。
5. 详细模型评价见 `evaluate/evaluation.json`，原生固定视角见 `score_C0/appearance.json` 或 `score_C1/appearance.json`。每个阶段的执行命令、代码摘要、输入和产物见 `state/<阶段>.json`。

恢复和验收请保持相同代码检出路径。原生录制脚本的绝对位置参与缓存指纹。迁移展示包时可自由移动整个解压目录。详细的[恢复与移位验证](engineering.md)包含实测命令。

本流程验证了此服务器上的 TUM RGB-D、动捕与仿真真值条件。完整高斯直接在 Isaac 中显示、无动捕建图及其他场景不在本次验收范围。
