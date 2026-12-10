# P0 · 打开九楼场景与复验

### 在 Isaac Sim 查看

在服务器现有 Isaac Sim 5.0.0 TurboVNC 桌面选择 **File → Open**，粘贴下面的容器内路径。场景已放入该桌面挂载的工作区。

```text
/workspace/fly2twin_phase7_p0_s20_001/s20_patrol_scene.usdc
```

宿主机上的原件与运行回执保存在同级 `fly2twin_work/phase7_20261210/p0_s20_001/`。如需迁移场景，把 `s20_patrol_scene.usdc`、`phase6_measured_scene.usdc`、`burger_dynamics.usda` 一起拷至同一文件夹，打开第一个文件。三个 USD 的相对依赖已在实际 GUI 容器的新进程中解析。[桌面挂载重开回执](gui_mount_reopen.json)

1. 在视口相机菜单选择 `/World/Cameras/Global`，查看有限地面、走廊旁的竖直测量表面和缺少回波的空洞。默认剖视隐藏部分高处三角面。要看完整障碍，打开 Stage 树中 `/World/Visual/MeasuredObstacleOverhead` 的可见性。
2. 切到 `/World/Cameras/Patrol` 放大机器人起点、闭环与转角。青绿色是规划线，粉色是 Phase VI 实走轨迹的地面投影。两线分别抬高 25 和 47 mm 便于辨认，原始车身位置保存在 `ActualPhysXPhaseVI/closed_loop_exact_base_link`。橙色虚线标记 Free 与 Unknown 的交界。
3. 切到 `/World/Cameras/RobotAndFloor` 查看机器人外形，再用下方物理回执检查轮地间隙和支撑力。按 **Play** 会从保存的姿态释放机器人，P0 的默认车轮目标速度为零。
4. 在 `/World/NavigationEvidence` 打开 `PhaseVICostmap`，切到 `NearGroundMap`，可分别关闭 Free、Occupied、Unknown 三组标记。切回三维场景时关闭代价图；在 `/World/Visual` 中启用 `SurveyPoints`、隐藏 `MeasuredFloor` 和两组障碍显示面，选择 `Lidar` 相机查看点云。视口操作只改变显示。原始实测碰撞面位于 `/World/Collision`。

### 从源数据重建

在新工作树的根目录运行。无第二个参数时，脚本先构建三维工程，再在新 Isaac 进程做 CPU PhysX 读回，最后使用 RTX 视口截图。传 `--cpu-only` 可单独复验几何与接触；随后对同一目录执行 `--render-only` 可补采图像。运行目录须使用新名字。

```bash
cd /home/dongxianghong/projects/fly2twin_phase7_20261210
out=$(mktemp -d ../fly2twin_work/phase7_20261210/manual_p0_XXXXXXXX)
scripts/phase7/run_p0.sh "$out/scene"
(cd "$out/scene" && sha256sum -c artifacts.sha256)
```

`run_p0.sh` 默认读取同级历史数据、现有 Python 环境、Isaac 镜像与本机驱动库。准确依赖见脚本及基线审计。美术显示材质、模型颜色和静/动摩擦系数均为仿真参数。[复现入口](../../../../scripts/phase7/run_p0.sh) · [环境和输入](../baseline_audit.md)

### 本轮物理结果

四条规划中心线每隔最多 5 mm 对真实三角面取高，在加载后的 Isaac CPU PhysX 场景向下投射查询。闭环、直线、转弯和窄通带分别命中 699、225、350、636 次，1,910 次均命中指定 Floor。PhysX 和三角面插值相差最多 1.07 × 10⁻⁸ m，这是同一几何的两种读取方法之间的数值差。四条路线按半径 0.134 m 的整车规划包络核算，保守净距最小值 0.132201 m，高于既定门槛 0.120711 m。4 个 Unknown、4 个 Occupied 目标均被拒绝。[几何与目标负例](scene_preflight.json)

同一闭环起点在 120 Hz CPU PhysX 中做了两次 2 秒检验，每次 240 个状态。机身、两轮、被动支撑均由求解器解算。两次合计 0 个非地面接触状态。

| 检验 | 直接读数 | 验收解释 |
|---|---|---|
| A · 默认姿态释放后无控制命令 | 第 20–49 步，两轮及后支撑分别有 30/30 步正法向冲量。最后 60 步机身位置范围及速度峰值均为 0，倾角最大 0.4514°，最终基座原点离地 10.002 mm。 | 保留 1 mm/s 严格静置门。第 49 步后停止上报正冲量，末段轮地几何和位姿另由求解器读回。 |
| B · 每步向两轮刷新零速命令 | 末 60 步两轮及后支撑分别 60/60 步有正冲量。地面法向力幅值之和均值 9.825826 N；按各接触法向投影到 Z 的合计为 9.759427 N，静重为 9.825998 N。 | 本项检验承重。相对静重的竖向误差约 0.68%。尾段位置范围 0.7254 mm、速度峰值 2.0808 mm/s，全程 XY 漂移约 3.02 mm。该组未通过 1 mm/s 严格静置诊断。 |

本轮只验收资产、三维场景和闭环起点的落地接触。新场景的动态闭环、窄道实走、在线避障和巡航视频属于后续阶段。场景截图记录打开工程时的姿态，接触数据取自物理时间步。[独立复核](../independent_review.md)

两次试验在与装配进程分开的 Kit 验证进程中执行，每次关闭、复位并重开 Stage。新运行目录再重复同样流程，证明了在新进程重开后的可复现性。[原始回执摘要](scene_validation.json) · [19 项文件 SHA 对照](cpu_reproduction.json)

### 五个实际视口

下列预览从 960 × 600 原生 RTX PNG 转为同尺寸 WebP。完整 PNG、模拟接触 CSV、USD 和辅助数据的 SHA 可在正式运行目录执行 `sha256sum -c artifacts.sha256` 复验。截图由终版场景取得；LiDAR 图在渲染会话把点符号调整为 5.5 cm，并按高度着色，位置逐点保持原始测量值。[相机与原图哈希](render_receipt.json) · [服务器 25 个文件的 SHA](server_artifacts.sha256)

| 观察内容 | 视口图像 |
|---|---|
| 全景与走廊壁面 | [全局相机](views/s20_01_overview.webp) |
| 闭环、起点、实测与未知边缘 | [巡航区域](views/s20_02_patrol_area.webp) |
| 车身、驱动轮与地面 | [底盘近景](views/s20_03_robot_contact_view.webp) |
| 规划格与虚拟边界 | [Free / Occupied / Unknown](views/s20_04_tristate_and_guard.webp) |
| 测量覆盖与高度 | [原始坐标 LiDAR 点](views/s20_05_lidar_survey.webp) |
