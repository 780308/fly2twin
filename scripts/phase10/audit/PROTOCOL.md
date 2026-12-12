# Phase X 输入与运动证据复核

## 固定机位

- 训练沿用冻结的 362 对 RGB-D。旧留出 91 对与 Phase IX T3 的额外 91 对都作为本轮已知开发评价。五个连续等时长时间块沿用 Phase IX 的边界和编号，端点归入最后一块。开发对照不得作为训练像素、初始化、后处理拟合或曝光拟合的输入。 [划分](freeze_splits.py)
- 固定训练诊断为 094、095、275。已知难例使用额外集 029、056、070、078。特征框按 320 × 240 网格的左闭右开 `xyxy` 冻结，原生 640 × 480 坐标乘以二。共同中心窗口是 160 × 120 像素，原生为 320 × 240。 [裁切与标签](diagnostics.json)
- 新的 48 个视觉评价机位由时间戳、文件存在性与动捕元数据选定。选定训练方法、权重文件、评价口径和展示参数并记录哈希后，才可读评价 RGB 与深度。每个模态按原始路径与既有 544 对视觉清单、Phase II VGGT 清单及 Phase IX 视觉记录核对。最近训练帧按 RGB 时差、三维位置、SO(3) 旋转角分别列账。同一次采集的 48 个相邻视角用于复核插值。
- 历史导航图的严格、工程和复验版本均使用 48/48 个对应深度文件。1,359 张有合格动捕的深度中，在已知视觉与导航记录均未用过的深度是 0 张。新评价可用于来源已核实为 362 对训练图的纯视觉结果。碰撞地图、使用该图的取帧和机器人遮挡研究沿用历史地图的证据范围。

## 相机、尺度和像素

- 冻结世界为右手 Z-up，地面参考平面 z=0 m，1 场景单位=1 m。使用 Freiburg1 Room Kinect 的原生米制与动捕平移。所有 RGB、深度和渲染使用光学轴 x 右、y 下、z 前。相机到世界使用 `T_world_from_mocap @ T_mocap_from_optical`。渲染入口按需取逆，并核对归档的相机方向与矩阵。
- 原始 640 × 480 RGB 与深度采用冻结内参 `fx=fy=525, cx=319.5, cy=239.5`，像素坐标为整数中心。320 × 240 为 `fx=fy=262.5, cx=159.5, cy=119.5`。gsplat 光栅入口对主点加半像素。动捕姿态按 RGB 与 Depth 各自时间戳线性插值平移并对旋转 SLERP。原始 PNG 的 Kinect 值除以 5,000 得到光轴 z，保留 0.5–6.0 m，有效点从深度相机变换到 RGB 相机，原生网格取最近 z。小分辨率保留最近源像素中心。固定机位评价沿用原始姿态。
- 颜色用原始 sRGB，整图包含背景，逐帧等权。TSDF 的深度为首命中；Gaussian 的 RGB+ED 是期望光轴 z。每臂自有有效像素需有限正深度且 α≥0.60。自有覆盖以相交的实测 Kinect 有效像素为分母，并逐帧记录测量像素、自有支持与共同支持。深度绝对误差 P50/P90 从共同像素合并后计算，不能平均逐帧分位数。若使用成对或多臂共同掩码，记录参与的臂和分母。裁切结果同时列出固定范围、原分辨率和预测覆盖。

## 动力学和画面

- 历史工程路线采用 5 cm 三态地图和扫掠机器人半径 0.134 m。保持同一世界、碰撞面、路线、机器人、控制器和初始条件。绝对门为 120 Hz、全部航点、正向非支撑碰撞冲量 0、守卫停止 0、扫掠净距 ≥0.12071067811865475 m、终点平面误差 ≤25 mm、终止末 0.5 秒峰值速度 ≤0.02 m/s 且角速度 ≤0.08 rad/s、稳定后支撑 ≥97.5%。
- 双臂配对容限为跟踪 RMSE 及终点误差增加分别 ≤5 mm、实走距离相对差 ≤2%、轮滑绝对比值 P95 增加 ≤0.10。沿历史统计口径逐步复算，并核对实际启动时间、仿真程序、USD 的物理 prim、地图、控制器、逐步刚体／接触记录。此前工程组记录为 2,408 个状态与 1.517112 m 实走，可供本轮复验对照。
- 历史轨迹回放须指向既有日志。若从新一轮 PhysX 保留日志取帧，记录每帧物理 tick、实际车体和轮子姿态、相机、裁切和遮挡来源。共同遮挡使用同一个实测表面深度，自身遮挡另记。原生 Isaac 画面按实际渲染器、直接输出和视频解码复核。表面纹理、离线高斯成像和完整原生高斯显示各自保留直接证据。

[Phase IX 相机与视觉协议](../../../study/phase9/2026-12-11/supplement/t3/protocol.json) · [Phase IX 冻结动力学门](../../../study/phase9/2026-12-11/P0_tum_3dgs/configs/tum_motion_gates.json) · [工程结果与操作](../../../study/phase9/2026-12-11/P1_tum_long_patrol/engineering/results.md) · [T3 求解、离线合成与原生录制](../../../study/phase9/2026-12-11/supplement/motion/results.md)

## 亲手核验

- 在交付页选 056，展开固定裁剪，查看暖气片浅色纵纹与右侧地板交界。选 070 比较窗面与显示器遮挡交界。逐帧表按 640 × 480 网格记录 RGB 指标，固定裁剪记录单独列出。
- 打开三维查看器并选高质量。按 W 沿可见房间前进，按 V 切换为点云。完整模型入口使用保留 16 个 SH 系数／通道的 INRIA PLY。相机包在 `scene.json` 的 `cameras` 字段。
- 播放原生巡检片并切到遥测版。20 秒左右的尾帧显示停车，时间标记可对应逐步轨迹。原生取帧每隔 4 个 120 Hz 求解 tick。对照影片上的两路画面同 tick，比较版合屏缩放，主片保留源 1920 × 1080。
- 从仓库根运行以下 CPU 检查。每次使用新输出文件；路径均可替换为最终交付项。PNG 原帧与原生主片的配对回执要求两者及求解文件在本机可访问。

```bash
source scripts/truck/env.sh
phase10_audit=../fly2twin_work/phase10_tum_quality_20261212/run_001/audit
sha256sum "$phase10_audit"/{split.json,diagnostics.json,blind/frames.csv,blind/survey.npz}
python -m unittest discover -s recon_core/tests -v

ffmpeg -v error -xerror -i path/to/native_clean.mp4 -map 0:v:0 -f null -
ffprobe -v error -count_frames -select_streams v:0 \
  -show_entries stream=width,height,r_frame_rate,nb_read_frames path/to/native_clean.mp4

python -m scripts.phase10.audit.recompute_motion \
  path/to/capture-run path/to/usd-assets \
  study/phase9/2026-12-11/P0_tum_3dgs/configs/tum_motion_gates.json "$phase10_audit/my-motion-check.json" \
  --mp4 path/to/native_clean.mp4 --ffmpeg "$(command -v ffmpeg)" --ffprobe "$(command -v ffprobe)"
```
