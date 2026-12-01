# TUM Freiburg1 Room 真实办公室米制验证

此实验使用独立公开的室内 RGB-D 录制。原始尺度来自 Kinect 和动捕，保留原始未知。留出 RGB-D 与训练 TSDF 的米制投影通过。真实训练的 SH3 Gaussian 与碰撞 Mesh 在同一个 Isaac Sim 6 USD 中重开，29 条几何路径再次通过。 [场景来源](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/) · [研究论文与传感器约定](https://cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf) · [九楼对应实验](M6_metric_navigation_scene.md)

## 档案与实测 RGB-D

TUM 官方 `freiburg1_room` 档案共 782,381,450 字节。修正重定向目录后，7 个范围响应逐段核对同一 ETag 和 Content-Range，合并后通过 gzip CRC 并完整解包。原始归档 SHA-256 为 `5ace47a1d2e53696bc939a84999293a04a7226958e848a609666691fd3cc38da`。原始录制为 CC BY 3.0。 [原包指纹](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/archive.sha256) · [官方档案](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_room.tgz)

使用公开包 OpenNI 预配准 RGB-D 对，原解像度 640 × 480。按发布方对预配准图像的说明，本轮用 ROS 默认针孔模型 `fx=fy=525, cx=319.5, cy=239.5`。Freiburg1 模型单独标定表的 `fx=517.3, fy=516.5` 等参数服务原彩色相机标定。深度 16 位 PNG 按原发布值除以 5000 得光轴 z 米制，0 为缺测。发布的 Freiburg1 深度已完成厂商配准与本数据集尺度校正，本轮未再应用深度比例修正或二次畸变矫正。 [文件、注册和标定规范](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats) · [标定内参表](https://cvg.cit.tum.de/_media/teaching/ss2023/mvg2023/material/chapter04_camera_calibration.pdf#page=13)

RGB 每隔三帧下采样，逐帧选择最近且未使用的深度帧，要求最大 25 ms，分别用 RGB/深度自带时间在相机动捕位姿中平移插值和 SLERP。各分母保持训练 362 张和留出 91 张，留出由每五帧固定一帧形成。实际 RGB/深度时间差 P50/P95/最大 10.06/16.99/18.45 ms，动捕包夹间隔 P50/P95/最大 10.00/10.10/20.00 ms。坐标链使用正交 `T_world_from_mocap`，深度或 RGB 的相机轴均为 x 右、y 下、z 前。 [冻结帧表](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/survey/frames.csv) · [坐标与留出回执](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/survey/survey.json)

`survey.npz` 的 `T_world_from_mocap` 和 USD 的 `TWorldFromMocap` 记录实际坐标源。复用占据工具写出的旧键 `T_world_from_lio` 在 TUM 文件中存放同一动捕变换。

## 地面、重力和融合

动捕世界 xy 拓扑跨度 2.54 × 2.21 m，高度范围 0.506 m。使用 36,355 个训练点拟合地面，地面法向距动捕 +Z 0.397°，相机中位高度 1.456 m。首测中，近地面 ±12 cm 带内 17,500 个留出点的 P95 为 8.29 cm。复验保持预设 8 cm 验收线和原整带结果，以单帧 RGB-D 邻域 ±4 像素的局部法向给近地面点分类。法向要求距动捕上向 ≤15°，五点最大深度跳变 ≤20 cm，去掉墙脚和深度不连续面。8,057 个水平表面留出点的残差 P50/P90/P95 是 1.05/3.16/3.99 cm。地面碰撞还要求每张格有两帧真实 ±8 cm 表面支持。 [首测失败](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/survey_attempt_01.log) · [地面与引擎占据配置](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/occupancy_retry/occupancy.json)

原录制 Kinect 加速度计由动捕姿态转至同一世界坐标。取加速度模长距 9.81 不超过 0.60 m/s² 的读数，24 个右手轴置换在前半窗口 1,447 个样本中拟合，再用后半同数样本验证。选中 `diag(-1,-1,1)`，前半角差中位 5.04°，次优 26.55°。后半相对动捕上向角差 P50/P90 为 4.68°/8.82°。后半重力中位转到地面 Z-up 后是 `(+0.047,+0.240,-9.756) m/s²`，距地面法向反向 1.43°。Isaac 阶段使用该计算向量。

训练帧用 40/30/10 入口组织，以传感器已标定的米制比例 1.0 在统一动捕坐标中融合。窗口重叠和真实回访同时使用该坐标，融合每个深度量测一次。Open3D TSDF 体素 2.5 cm、截断 8 cm。导出 601,282 个三角面和 144,923 个带颜色的融合点，同一模型在 91 张未参与重建的深度帧上检查。每帧按规则抽样原生图像像素，对 TSDF 网格第一命中与真实光学 z 比较，真实有效像素的配对覆盖 98.77%，视角聚合后的 P50/P90 为 1.59/7.31 cm。 [窗口清单](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/survey/windows.json) · [真实 RGB-D TSDF Mesh](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/survey/registered_rgbd_tsdf.ply) · [预锁留出逐帧数据](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/survey/heldout_depth.csv)

对应的学习深度实验运行了 30 个 VGGT-1B 窗口，18 个窗口以轨迹锚定尺度，29 条重叠边连接全部窗口。加入学习深度回访时，91 个固定留出视角的三路共同像素深度中位误差从 149.0 降至 144.5 mm，回投覆盖从 32.32% 降至 30.22%。场景碰撞采用 Kinect 实测支持。 [学习深度对照与误差分布](learned_depth/M6_tum_learned_depth.md)

## 实测三态和 PhysX 路径

从训练侧的 3,374,777 条 Kinect 原点至真实回波射线建立 10 cm 三态占据，未知零深度、遮挡及覆盖外仍为未知。规划高度为 10–40 cm，体素 80 × 80 × 36，`unknown/free/occupied` 分别为 182,310/30,756/17,334。经全体机器人高度投影后，该三态为 5,137/583/680。22 × 18 × 30 cm 的小型箱体加 4 cm 安全余量和单元半对角保护，可用中心格 116 个，最大两个连通分量为 61 和 45 个格。面积与连接性只支持被扫到的局部区域。 [栅格数组](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/occupancy_retry/occupancy.npz) · [坐标与 A* 路径](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/path_tests/routes.json)

按开阔 8、绕实测障碍膨胀带 8、窄支持 8、未知边界 5 抽取 29 个不同起终点。装载实测碰撞三角体和占据支持地面后，CPU PhysX 6.0.0 共 382 段连续箱体扫掠、411 个 waypoint 重叠检测、1,644 个箱角地面探针全部通过。4 个额外拒绝用例包括两个未知目标和两个占据目标，后两者均真实命中碰撞体。实测重力正控将 1 kg 箱体从 0.50 m 中心高度释放，150 次步进后在支持地面停住。这 29 条几何路径长度 0.7–2.0 m。真实物理控制器、地面对轮胎摩擦与执行误差未测试。 [扫描 USD](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/isaac_scan_geometry/tum_scan_metric_navigation.usda) · [逐路径 PhysX回执](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/isaac_scan_geometry/physx_paths.csv) · [实测重力与碰撞查询](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/isaac_scan_geometry/physx_results.json)

## Gaussian、碰撞绑定与复验

以训练 TSDF 的 60,000 个抽样实测表面点初始化 Fly2Twin gsplat，真实优化 2,000 步。RGB 和 Kinect 光学深度使用同一批 362 张训练图，训练分辨率 320 × 240；相机使用动捕外部位姿且保持固定。6 个 Gaussian 参数组各有 2,000 次 optimizer 调用。导出 877,965 个全部 SH3 系数、轴尺度、四元数和透明度的 Gaussian，并从 INRIA PLY 文件独立重开，使用原固定 91 留出位姿评分。该固定相机平均 PSNR 为 19.19 dB，真实有效深度与具有 ≥0.60 渲染透明度支持的像素配对率为 97.92%，视角深度绝对误差聚合 P50/P90 为 6.84/17.48 cm。五组对照中主要桌面、显示器和窗框保留，细线和小物品仍有明显模糊。 [训练进度及身份](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/gaussian_result/train/train_stats.json) · [PLY 重开逐帧](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/gaussian_result/eval/heldout.csv) · [五个 RGB 原图和重开的固定相机](figures/tum_reopened_holdout.jpg) · [三态与路径图](figures/tum_occupancy_paths.png)

Isaac Sim 6.0.0 的 NVIDIA Gaussian 转换器直接读取该 PLY，生成原生 `ParticleField3DGaussianSplat` USDC 子层。场景 USD 引用同目录子层。重开时检查 SH degree 3、877,965 个 Gaussian 中心和两个 collider 顶点世界坐标，三者经 USD 层组合后的最大坐标偏移均为 **0 m**，同用 1 m/unit、右手 Z-up 和位姿矩阵。该数值衡量导入坐标是否改变；视觉表面与拍摄深度的几何误差见上一段。重开后的同场景重新执行 29 条 CPU PhysX 路径，382 段、411 个路径点和 1,644 个地面探针全部通过，保留 2 个未知和 2 个占据拒绝，另见逐项正对照。 [组合 USD](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/isaac_gaussian/tum_metric_navigation.usda) · [真实 SH3 视觉层](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/isaac_gaussian/gaussian_visual.usdc) · [重开偏移和碰撞回执](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/isaac_gaussian/physx_results.json) · [原生 Gaussian USD 格式](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/particle-fields.html)

RTX 补充验证在隔离容器中加载了 580.142 图形和 OptiX 用户态库，识别 RTX PRO 6000、打开上述完整场景并切到留出相机 227。截图回调在 55 秒内未产生 PNG。可用的固定相机图由独立重开的 PLY 实际生成。 [RTX 日志](../../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/viewport_retry3/kit.log)

## 复跑

在提取官方包并确认 `input/rgbd_dataset_freiburg1_room` 后，用 [复跑脚本](reproduce_tum.sh) 按 `survey`、`train`、`isaac` 启动。原始数据、大型模型和日志保存在同级 `fly2twin_work`。
