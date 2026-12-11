# TUM 3DGS 复现与打开方式

## 冻结数据与环境

从 Fly2Twin 仓库根运行。需要同级 `fly2twin_work/phase2_20261201/m6_public_rgbd_01/` 下的验证 TUM 官方归档、解包目录 `input/rgbd_dataset_freiburg1_room` 和历史 `survey`。输入脚本逐一核对原档、TSDF、冻结相机和帧表的 SHA-256。可在原始数据根用 `sha256sum -c` 检查 906 个像素文件和 4 份原始传感器索引的 [逐文件清单](raw_inputs.sha256)。环境沿用已安装的 Fly2Twin Native/Truck 栈（Python 3.11、Torch 2.7.0+cu128、gsplat 1.5.3、TorchMetrics 1.7.4、fused-ssim、OpenCV 4.11、已缓存 AlexNet 权重），CPU 射线和距离使用现有 PGSR 环境的 Open3D 0.19。显存检查在每组 GPU 启动前执行。

## 完整组和轻量校验

```bash
bash scripts/phase9/visual/reproduce.sh visual_repro_001
source scripts/truck/env.sh
python -m unittest discover -s recon_core/tests -v
```

Run ID 在已存在目录上会失败。完整入口依次登记输入、初始化、双臂烟雾实验和重新载入、三组正式重开、固定留出评分、几何距离、HTML 和 SPZ。GPU 训练的随机 CUDA 运算不能保证逐位重复，比较指标和收敛行为时使用冻结配置、相机顺序和各组优化调用计数。本轮数值核心入口通过 20 项测试。

实验的实际命令、基础提交、每步脚本内容哈希、协议 SHA、输入 SHA、环境和时间戳在 [运行登记](experiment_registry.csv) 与 [运行回执](receipts/) 中，每次运行明细也在各对应的 `*_record/` 目录。

## 查看本轮结果

[离线页面](visual_comparison/index.html) 可由浏览器直接打开。用相机和比较下拉框切换原图、T0、T1、T2 的固定机位，切到深度可检查缺测和浮点。独立 3D 查看器需要 HTTP 和 WebGL2。服务器终端运行：

```bash
python3 -m viewer.tools.serve ../fly2twin_work/phase9_20261211/visual_preview_001 --port 8099
```

浏览器打开 `http://127.0.0.1:8099/viewer/?manifest=/T1/scene.json,/T2/scene.json&guided=1&quality=high`。在项目客户端以同样路径开启本地端口转发即可从其他设备查看。页面的 T1、T2 按钮切换原始 PLY，按 W 移动、V 查看初始化点云，固定 RGB 和 Kinect 深度对照仍使用离线页。Viewer 支持的软件渲染参数只在记录的无头测试内使用。 [三维回执](receipts/browser_receipt.json)

T1/T2 的 `visual_t1_001/export/` 和 `visual_t2_001/export/` 各含 `scene.json`、完整 `gaussians.ply`、`cloud.ply` 和原生相机档案。量化 SPZ 位于 `visual_web_001`；各模型的 `cloud.ply` 是初始化种子，可见深度点距离另外来自重开的高斯和真实 Kinect。T0 使用 Phase VIII 同一份 `registered_rgbd_tsdf.ply`。完整资产、相机、媒体和原始输入的 SHA 校验见 [大资产清单](server_artifacts.sha256)（从同级 `fly2twin_work` 运行 `sha256sum -c`）。

用于复跑无头浏览器验收的入口是 `scripts/phase9/visual/check_browser.cjs`，依次传入本轮预览目录、运行中的 HTTP 地址、新回执目录和含 Playwright、Chrome headless shell 的工具根。对照进度视频的编码入口是 `python -m scripts.phase9.visual.progress_video`，实际 FFmpeg 路径和命令见 [视频回执](receipts/progress_video_receipt.json)。

## Gaussian 与物理碰撞结合

```bash
p9=../fly2twin_work/phase9_20261211
bash scripts/phase9/visual/isaac_gaussian.sh "$p9/nav_tum_usd_002" "$p9/visual_t2_001/export" "$p9/visual_t2_usd_replay"
bash scripts/phase9/navigation/run.sh "$p9/visual_t2_usd_replay/package/tum_gaussian_patrol.usda" dry "$p9/visual_t2_cpu_physx_replay"
```

Isaac Sim 6 原生采集用 `isaac_capture.sh <组合包> <配对 CPU 物理运行> <固定机位目录> <新输出目录>`。脚本检查实际空闲显存、使用匹配的驱动图形库并重开原生 Gaussian USD。离线运动对照使用 `scout_camera.py` 搜索实拍机位、`cpu_gaussian_plate.py` 重开 T2 背景、`export_robot_visual.py` 提取对应刚体 CAD 和颜色，再由 `composite_motion.py` 使用真实 PhysX 轨迹进行深度遮挡。实际调用及输入见 [运行登记](experiment_registry.csv)。 [短路线、扩展路线与底层证据](robot_integration.md)
