# 从原始文件到下游契约

凡文件名、路径或字段使用 `W`，表示仓库同级 `../fly2twin_work`。方括号内为数组形状，图像索引用 (列 u, 行 v)，数组取值为 `[v,u]`。 `T_destination_from_source` 作用于齐次列向量，`c2w=T_world_from_camera`。

| 节点 | 输入、坐标系与单位 | 中间结构与输出 | 下游读法、检查及失败 |
| --- | --- | --- | --- |
| 视频或 RGB | `W/phase2_20261201/m7_video_01/windsor.mp4` 3840×2160 H.264，PTS 1/12288 s；D 源图 JPEG 979×546×3 | `extract/candidates.csv` 的源帧号、PTS、Laplacian；176 张 1280×720 Windsor JPEG；Truck 251 张输入 ID | SfM 读每张 JPEG，按 PTS 和哈希核对；FFmpeg 选中帧与记录器索引均要一致 |
| 相机和点 | `W/truck/D_sfm/database.db`，特征 `[N_i,2]` 是像素；几何两视图内点、SIFT 描述子。 可选 `c2w_L[N,4,4]` 外部先验 | `shared/{images,points3D,cameras}.bin`，`prepared/D/cameras.npz` 含 `c2w[N,4,4]`、`K[N,3,3]`；D 251 相机、36,473 稀疏点 | 深度按 frame ID 读。正投影中观测位置与 K 同栅格，原 COLMAP 半整数像素中心转为图像整数中心。复算重投影并检查跳变 |
| 学习深度 | 同帧 RGB、`selection.json`、VGGT 权重 | `W/truck/D/depth/vggt-1b/K*/prediction.npz` 的 `depth[S,H,W,1]`、`depth_conf[S,H,W]`、`extrinsic[S,3,4]`、`intrinsic[S,3,3]`。camera-z 为窗内光轴向单位，置信度无量纲 | `load_windows` 验证预测哈希和帧序。Truck D 18 窗，留出无深度，PGSR 教师用另一个冻结的视角列表 |
| 窗尺度 | VGGT 原深度、局部预测相机、已注册 `c2w` 及共享帧 | `scale.json` 窗尺度与共享约束，`cache/depth_m.npy` float32 和 `good.npy` bool，各 `[N,H,W]`。Windsor `[176,224,392]` 中留出 22 槽清空 | `fusion/initial.npz` 与训练先验读同帧 z。名称带 `_m` 的 D/Windsor 数值是工作单位；断开窗口报错 |
| Revisit | 已经对齐尺度的 z、拥有窗、K/c2w 与有效域 | 异窗三维近邻和法向、逐帧 `log_scale_delta[N_train]`、`scales.npz`；启用时覆盖本运行缓存 z | 多视图融合使用修正后 z；不启用时增量为零，比较固定相机和独立几何 |
| 反投影和融合 | 勾选的 `(u,v,z)`、邻帧和 `K,c2w`，逐像素 z 为工作单位 | 候选与获支持的点 `[M,3]`，体素均值 `points[P,3],colors[P,3]`；D 225,802 点、Windsor 235,189 点 | `appearance.inputs` 读取初始云、归一化并采样。检查 `report.json` 的候选分母、每帧支持和负深度 |
| Gaussian 初始化、优化 | 点云、采样行、彩色目标和有效域，均值空间另作训练归一化 | `means/scales/quats/opacities/sh0/shN`，`init_indices.npy`、`train/curve.csv`、检查点 `final.pt`；四元数 wxyz，轴尺度为 log，透明度为 logit | `render` 在输入图所对应的 K/c2w 上处理 RGB 和期望 optical z。最后在固定相机见分裂、裁剪或浮团问题 |
| 固定相机和资产重开 | 完整 Gaussian、相机、留出图和遮罩；D 31 图 640×357 | `evaluation/final/summary.json`、逐帧、`export/{scene.json,gaussians.ply,cloud.ply,cameras.npz,scene-web.json,high.spz}` | Web 用 SPZ，离线独立评价可用全 SH PLY。确认单位、全数、固定机位渲染和视频跳播 |
| 静态 Mesh | 通过邻帧门的 camera-z、RGB 和逆 c2w | TSDF、`surface/{asset.json,collision.obj,surface.ply,rays.csv}`，工作单位；激光对照另有固定米制 Sim(3) | 查询 OBJ 命中和开放边，寻找低覆盖区域；独立公制 F-score 的采样预算和分母单列 |
| LiDAR、IMU 和点位姿 | 九楼 `raw.bag` 载荷为结构化 `{offset:u4,xyz:f4[3],reflectivity:u1,tag:u1,line:u1}`；`/Odometry` 平移米、xyzw；绝对 Header 用 int ns | `recording/rays.npz` 中逐点 `origins[M,3],endpoints[M,3],packet_index[M]`，另存原 LIO 位姿、重力估计和 level 矩阵 | 沿录制身份与位姿 Header 配对，转 Z-up 并平移到地面坐标。TUM 走 RGB-D 实测 z/5000 和动捕链接 |
| 三态占据和地形 | 米制 posed rays、地面拟合和机器人高度 | `occupancy_retry/occupancy.npz` 九楼 `state,hit_frames,free_frames[210,180,40]`，`state_2d[210,180]`，分辨率 .10 m。Phase V `traversability.npz` 还保存地面高差、局部坡度、粗糙度与净空 | Unknown −1 / Free 0 / Occupied 1。近地缺测仍未通过，体素位置按 origin+resolution×(index+.5) |
| Footprint 和 A* | `costmap.npz` 同 XY 原点，Phase VI 近地 z 分层 0.025 m | `planner_center_pass[1050,900]`（九楼），2 cm 中心细格，`experiment.json:cases[].waypoints_xy_m[M,2]` 路径线段 | 同时读机器人外接半径、量测保护和连续段验收余量。阻塞、隔断和未知目标应拒绝 |
| 场景和控制 | `experiment.json`、米制 USD、机器人模型、物理/控制参数。世界状态为 x/y/z 米、yaw 弧度 | 控制每步 `v,w` 转左右驱动关节目标。USD 驱动角速度按 deg/s 接口转换，关节/轮地接触由 PhysX 求解 | 观测转向、加速度、摩擦、目标轮速与实测轮速偏差。留意变换顺序、驱动上限和仿真时步 |
| PhysX 和评价 | 动态关节与刚体状态、接触对、里程计、规划线路 | 逐时步状态、`v,w`、轮速、滑移、净距、接触与碰撞记录；误差按每次运行的轨迹样本或全部物理步统计 | 可视化时把目标、真实轨迹和碰撞分开。回读无运动、触发保护、地面接触缺失或撞击均登记在运行回执 |

[视觉主教程](FLY2TWIN_PIPELINE_MASTER_TUTORIAL.md) · [实际场景路径](artifact_lineage.csv) · [代码定位](source_code_map.md)
