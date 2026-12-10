# 真实重建房间与米制碰撞配准

主场景采用 TUM RGB-D Freiburg1 Room。场景坐标统一为米制右手系、Z 向上。视频中木地板、地面方框、桌椅和仪器的着色来自 Kinect 采集的真实 RGB；轮子由历史 PhysX 地面和障碍物网格约束。[场景组合入口](../../../fly2twin_work/phase8_20261210/scene_001/real_room.usda) · [文件身份与范围](../../../fly2twin_work/phase8_20261210/scene_001/scene_build.json)

## 候选实读

| 来源 | 实际读回的视觉、碰撞与尺度 | 可行驶区域、外观及 Isaac Sim 5.0 适用性 |
| --- | --- | --- |
| S20 九楼 | Phase VII 的外参表中 `T_map_from_RGB_Gaussian` 为空。LiDAR 地面与障碍具有米制坐标，留出投影复查在两个时间窗口、各六种时基与手眼对照下均超过 10 cm 深度误差。 | 既有机器人通道和 5.0 的 LiDAR 碰撞展示可复用；RGB 到此地图的独立验证未通过，拼接缺乏依据。[实读坐标表](../../../fly2twin_work/phase7_20261210/p0_s20_001/coordinates.json) · [时基与外参投影留出](../phase3/2026-12-05/S20_calibration/interpolation_comparison.md) |
| S20 outdoor1 | S80 导出中 717,813 个 SH3 Gaussian、228,413 个 RGB 点，全体中心坐标有限。三轴中心 1–99 百分位范围约 0.58 × 0.48 × 0.88 个 SfM 工作单位。 | 有照片细节；当前训练坐标缺少已验收的机器人米制碰撞、重力和三态可行驶区。本轮未进入 5.0 场景组合。[S80 导出](../../../fly2twin_work/phase4_20261208/s_ablation_01/S80/export) · [原始传感器和时钟复核](../phase6/2026-12-08/P3_outdoor1_readiness/outdoor1_calibration_status.md) |
| Windsor | 终版 Gaussian PLY 669,540 个中心，RGB 融合点 235,189 个；同批 OBJ 逐行实读 62,852 顶点、116,346 面。严格回放资产的另一版 Gaussian 有 657,782 个中心。 | SfM 相机、视觉、表面之间有同源关系，历史网页能看到实景。缺少独立米制尺度、重力基准与轮式车可行驶地图；因此未进行该组合的 5.0 渲染。[终版资产记录](../phase4/2026-12-08/W_windsor/W3_final_assets/README.md) · [实读 OBJ](../../../fly2twin_work/phase4_20261208/w3_final_512_42_01/showcase/windsor/surface/collision.obj) |
| TUM Freiburg1 Room | 实读注册 RGB-D 三角网格的全部顶点、面、法线与颜色，独立读取 survey、原始射线、三态体素图及 PhysX USD 的坐标。原位置可关联原始彩色照片和深度。 | 冻结规划地图内有一处 126 格、中心跨度 0.22 × 0.48 m 的通行分量。Isaac Sim 5.0 实际打开并渲染房间。局部木地板、线缆、柜脚、实验台和仪器均可辨认；反向观察可能看到重建缺口。[原地图与区域](../phase6/2026-12-08/P2_tum_public/scene_audit.md) · [本次原生视口读回](../../../fly2twin_work/phase8_20261210/film_robot_preview_001/preview_receipt.json) · [组合后的起点](previews/route_start.webp) · [真实碰撞线框叠加](previews/collision_overlay.webp) |

同一 TUM 记录还归档了 877,965 个 SH3 Gaussian 的 PLY 与 208 MiB 的视觉 USDC。历史独立坐标重开用的是 Isaac Sim 6.0，留出相机的原生截图回调未产出 PNG。本次 5.0 正片选择已能直接渲染并在轮位逐面量测的彩色 TSDF。[历史 Gaussian 和 RTX 范围](../phase2/2026-12-01/M6_navigation/tum_metric_scene.md)

## 坐标和分层

1. TUM 原始 640 × 480 Kinect 光学深度除以 5,000 得米，相机轴为右、下、前。历史融合选 362 对 RGB-D 训练、预留 91 对。RGB/深度时间差 P95 为 16.99 ms。地面拟合由 36,355 个训练点支持，保留集水平表面深度残差 P95 为 3.99 cm；全场配对投影的帧级误差中位数为 P50 1.59 cm、P90 7.31 cm，深度覆盖 98.77%。[数据与 CC BY 3.0 来源](../phase2/2026-12-01/M6_navigation/tum_metric_scene.md) · [融合参数及留出检查](../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/survey/survey.json)
2. `T_world_from_mocap` 把动捕世界变换到本场景的右手米制地面系；相同 4 × 4 矩阵分别从 survey、射线和 occupancy 逐元素读回，USD 按行向量约定转置后核对。注册 PLY 至 USD 世界的变换是单位矩阵。模型原始范围为 (−6.924, −6.138, −0.262) 至 (4.296, 3.237, 3.112) m；此范围包括零散观察，不能据此扩大导航区域。[矩阵与逐层读回](../../../fly2twin_work/phase8_20261210/scene_001/alignment_short.json)
3. `/World/RealRoom/Surface` 的 345,681 个顶点、601,282 个三角形源自 2.5 cm 体素、8 cm 截断距离的彩色 TSDF。将源 sRGB 转为线性 `displayColor`，绑定逐顶点漫反射材质，双面显示。XYZ/法线按 USD float32 存储，面索引逐项相同；RGB8 从 USD 反变换后每通道最大误差为零。未赋予视觉表面碰撞语义，也未修补缺失几何。[视觉层构建代码](../../scripts/phase8/scene/build_room.py)
4. `/World/Collision/Floor` 有 4,098 顶点/8,184 面，`/World/Collision/MeasuredObstacles` 有 22,521 顶点/45,756 面。最终组合中这两层的顶点和面分别与冻结的 `collision.npz` 核对；视觉隐藏、Collision API 保持有效。原始 10 cm 体素中未知、自由和占据格分别为 182,310、30,756、17,334。冻结 `costmap.npz` 文件保持原始 SHA-256。逐姿态巡航使用半径 0.134 m 的既有机器人包络和 0.12071 m 冻结余量。[独立组合读回](../../../fly2twin_work/phase8_20261210/audit_assets_001/assets.json)

## 路线、真实支撑面与家具

在连续路段每 5 mm 取样，在中间转点每 0.04 rad 取样。检查车心、左右轮心投影（轮距 0.16 m）及偏后 0.081 m 的支撑处。对物理地面和视觉 TSDF 三角形分别进行精确重心坐标竖射，取与平面零高差最近的 ±8 cm 内表面，再相减。负值表示视觉地面在碰撞地面下方。此法同时保留缺洞计数。[可复跑配准审计](../../scripts/phase8/scene/check_alignment.py)

| 路线 | 每类探针及覆盖 | 视觉地面相对碰撞地面极值 | 冻结地图最小规划净距 |
| --- | --- | --- | --- |
| 历史小矩形 | 235，四类全部命中 | −11.80 至 +2.37 mm | 0.1300 m |
| 延长候选，三角顶点 y = −0.51 m | 301，四类全部命中 | −21.26 至 +2.31 mm，右轮低至 −20.73 mm | 0.1412 m |
| 缩短候选，三角顶点 y = −0.76 m | 196，四类全部命中 | 最低 −12.59 mm，最差探针 P05 为 −11.99 mm | 0.1503 m |

两次候选均使用同一份原始地面，没有局部平移或贴片。表中规划净距来自冻结导航地图。另将全部视觉三角形直接裁切到 z = 0.010–0.205 m 及 0.030–0.205 m 高度带，求分段路径到 XY 投影的最短距离，减去 0.134 m 车体圆半径，再扣相邻采样点半间隔。短三角的两带保守净距分别为 0.2030、0.2512 m，历史小矩形为 0.2108、0.2562 m。该下界适用于已观测三角面和受检路径；厘米以下线缆和缺测部位仍有不确定性。源图可核对现场外观，机器人的实接触另查求解器日志。[初始候选回执](../../../fly2twin_work/phase8_20261210/scene_001/alignment_preflight.json) · [缩短候选及家具净距](../../../fly2twin_work/phase8_20261210/scene_001/alignment_short.json) · [按高度带净距实现](../../scripts/phase8/scene/visual_clearance.py)

四圈正式拍摄和独立排练采用上述短三角。重新打开正式记录逐行求距，其 6,680 行轨迹 CSV 与刚体位姿 JSONL 各自与排练文件 SHA-256 完全一致。在正式求解器的 6,680 个时间步，四类支撑位置的 26,720 次射线均落在实测视觉和物理地面上。另将刚体日志中每只轮的三维姿态和实际自转轴应用到有限圆柱的最低点，检查理想胎面底边与 TSDF 的高度差（正值为空隙）；后支撑采用球底。左轮范围 +1.06 至 +7.29 mm，右轮 −2.41 至 +12.51 mm（中位 +2.39 mm、P95 +10.92 mm），后支撑 −1.75 至 +11.20 mm。完整采样实际轨迹的上述两带家具净距分别至少 0.2047、0.2524 m。[正式拍摄配准回执及两份原始记录哈希](../../../fly2twin_work/phase8_20261210/scene_001/alignment_record_001.json) · [独立排练对照](../../../fly2twin_work/phase8_20261210/scene_001/alignment_rehearsal.json)

另以 91 个冻结的留出相机、零高平面上 140 个间距 25 mm 的格点复核原始 Kinect 深度。首先按视场与 TSDF 遮挡筛选（首交点光学深度距零高平面小于 60 mm），再读取留出 PNG。可见的 3 帧 #167/#172/#177 各有 136/140/139 个样点，415 个测量全有效。各帧 TSDF 相对留出 Kinect 深度的绝对误差中位数为 2.47/3.54/4.36 mm，P95 为 7.05/9.58/10.48 mm。这些是局部支撑区的光学深度误差。[按帧原始文件与量测回执](../../../fly2twin_work/phase8_20261210/scene_camera_scout_003/heldout_floor.json)

## 机位的测量依据

原生预览的东南侧近景曾看到较多柜体背面和灰色缺面。本轮从 453 个现有相机位姿提取实拍，按原相机参数和深度筛出 12 个能看见 (1.15, −0.84, 0.01) m 地面的视角。第 173 帧在 (275, 352) 像素附近量测与这点投影的深度差为 12 mm，可肉眼核对木地板、仪器底座、电线、三脚架和柜体。用 CPU 对真实三角网格作 192 × 108 光线检查，原始 #311、#221 建立机位及 #173 起点视角在 16:9 区域内的命中率均超过 99%。从轨迹中心的西北侧向东南拍摄，可找到 96–100% 命中的近景机位。CPU 图仅用于筛机位；正式画面由 Isaac 原生视口生成。[原始彩色单帧](../../../fly2twin_work/phase8_20261210/scene_001/camera_rgb_reference.jpg) · [机位覆盖诊断](../../../fly2twin_work/phase8_20261210/scene_camera_scout_003/cpu_coverage.jpg) · [逐机位参数及命中率](../../../fly2twin_work/phase8_20261210/scene_camera_scout_003/rays.json)

## 重建和复读

从项目根目录执行，替换 `scene_repro_01` 为一个新目录。仅需 CPU 和既有 OpenUSD / NumPy / SciPy 环境。

```bash
work=../fly2twin_work
bundle="$work/phase8_20261210/scene_repro_01"
usd_python=../s20_work/floor9_minimal_scene_pilot/environment/bin/python
"$usd_python" -B scripts/phase8/scene/build_room.py "$work" "$bundle"
"$usd_python" -B scripts/phase8/scene/check_alignment.py "$work" "$bundle" \
  "$bundle/geometry_check.json" \
  --candidate '[[1.10,-0.92],[1.22,-0.895],[1.217,-0.76],[1.10,-0.92]]'
scout_python=../s20_work/method_baselines/environments/pgsr_r0/bin/python
OMP_NUM_THREADS=2 "$scout_python" -B scripts/phase8/scene/camera_coverage.py \
  "$work/phase2_20261201/m6_public_rgbd_01/survey" \
  "$work/phase8_20261210/scene_scout_repro_01"
```

在配准复读命令中同时传入 `--trajectory /path/to/trajectory_tum_local_patrol.csv --rigid-poses /path/to/rigid_link_poses.jsonl`，可复测实际行程每步的地面高度差、刚体轮和支撑底端至可见地面的距离，以及两个测得表面高度带的净距。
