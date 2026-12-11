# 第九阶段运行记录 · 2026-12-11

| 顺序 | 本轮执行与决策 | 读回证据 |
|---|---|---|
| 1 | fetch 后确认本地与远端 main 同为 2be342d，建立计划指定分支。复查第八阶段离线包、场景层、原生帧和所有发布文件。 | [基线审计](baseline_audit.md) |
| 2 | 复用 Phase II TUM 的加载、gsplat 训练和导出路径。T1 只用冻结训练 RGB 特征作种子，T2 用同量级 RGB-D 点与几何监督。两臂均先 64 步，再各 2000 步。 | [实验设计](P0_tum_3dgs/experiment_design.md) · [固定相机结果](P0_tum_3dgs/results.md) |
| 3 | 用 1268 张 Kinect 深度重建全场三态地图。严格分量上的最长四邻最短路 1.25 m，连续取直 0.973 m，PhysX 低速实走 0.960 m。决策层批准在公开 Kings Hall 扫描中完成独立长程实验。 | [TUM 栅格与路线](../../../../fly2twin_work/phase9_20261211/nav_tum_route_001/route.json) |
| 4 | Kings Hall 的 12.503 m 规划路线低速通过。首次正式试验因后程预测制动净距触发停车；将末段速度限制为 0.10 m/s，经三次正式重启重复运行。 | [首次正式运行](../../../../fly2twin_work/phase9_20261211/nav_castle_physx_formal_001/physics_validation.json) · [通过的重复运行](../../../../fly2twin_work/phase9_20261211/nav_castle_physx_formal_004/physics_validation.json) |
| 5 | 九楼两个独立原始窗重跑时钟、插值和手眼。随后运行原版 VGGT、40 个结构拟合和分窗留出评分，保留所有起点与未通过对照。 | [九楼标定](P2_s20_calibration/calibration_conclusion.md) |
| 6 | outdoor1 在同一包中发现左相机、同步 RTK 固定解、LiDAR 和 IMU。普通全体中心拟合误差达米级，追加 FAST-LIO 同窗实跑和双源稳健拟合。重建 10 cm 三态诊断图、地面候选与障碍网格，复跑整条 CPU 路径。 | [局部米制尺度](P3_outdoor1_metric/metric_scale_report.md) · [导航就绪性](P3_outdoor1_metric/navigation_readiness.md) |
| 7 | 根据用户追加要求设置同路线 T0/T2 运动对照，先冻结门槛再用独立新进程复跑。严格图上逐 tick 结果一致，另用原始深度复查可补通行缺口，增加工程地图实跑组。 | [严格图配对结果](../../../../fly2twin_work/phase9_20261211/visual_t2_motion_pair_002/motion_pair.json) · [工程组事前门槛](P1_tum_long_patrol/engineering/gate.md) |
| 8 | 工程图增加 33 个有实测证据的自由格，保持 2358 个占据格。T0 与 T2 各实走 1.517112 m；独立复核再运行两次，四次车体轨迹、接触、四刚体位姿分别同 SHA。 | [工程结果](P1_tum_long_patrol/engineering/results.md) · [独立求解器记录](independent_receipts/engineering_repeated_solver_sha256.json) |
| 9 | 在 11 个固定相机切换原图/局部/深度，独立重开两份完整 SH3。TUM 工程运动片以 24 fps 合成，482 张生产 PNG 全部通过逐帧核对。 | [独立核查](independent_review.md) · [工程运动影片](../../../../fly2twin_work/phase9_20261211/visual_t2_eng_composite_001/tum_t0_t2_physx_composite.mp4) |
| 10 | 第五次 King’s Hall Hydra 原生录制完成，3053 张 1080p 图像跨越第 0–12208 个物理 tick。四个较早的启动和前缀帧保留。 | [原生录制回执](../../../../fly2twin_work/phase9_20261211/nav_castle_record_005/capture_receipt.json) · [历次尝试](P1_tum_long_patrol/recording_status.md) |
| 11 | 原生、俯视、技术叠加三片各解码 3053 帧。Chrome 重开本地展示的三段同步长片、TUM 运动对照与两个完整高斯，可切换点云。 | [解码、复跑与展示验收](independent_review.md) |
| 12 | 长程录像退出后依次试验 Isaac 6 的 TUM 原生高斯视口。修正导入、缩小分辨率并直接请求捕获后，仍在第一帧超时，保留三次尝试。 | [附加原生试验](P0_tum_3dgs/robot_integration.md) · [科学签署](scientific_signoff.md) |

源码与轻量证据保存在研究分支，大型资产保存在同级 `fly2twin_work/phase9_20261211/`。试验启动时的基础提交、工作中源文件指纹、适用配置和设备回执按运行编号查询。早期未记录完整启动字段的诊断保留空值或使用注明来源的文件创建/修改时间；同一目录下的失败与成功样本均列入登记。[长路线启动清单](P1_tum_long_patrol/run_registry.csv) · [视觉运行清单](P0_tum_3dgs/experiment_registry.csv) · [运行登记](experiment_registry.csv)
