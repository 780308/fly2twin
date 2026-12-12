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

## 12 月 11 日中断与 12 月 12 日续作

| 本地时间（UTC+8） | 输入、执行与结果 |
|---|---|
| 12-11 23:36–23:45 | 旧会话创建原生探针、冻结额外 91 个 TUM 机位、训练 T3 2,000 步，写出完整 PLY。保留两次 Git 冻结 ed20362、465a4c9，评价阈值在本次正式评分前已固定。原生立方体首两次均缺有效 RGB，九楼及 outdoor1 预留目录为空。 |
| 12-12 08:29–08:34 | 使用原研究分支与同级工作盘恢复，原分支远端 95b164e，main 2be342d。重新读取 GPU、Docker 和磁盘。T3 评测前可用显存 4,455 MiB；工作盘约 393 GiB 可用。GPU 串行，独立审阅与传感器实验用 CPU。原提交保留；补充源码第一批在 e54cec6 登记。旧服务器清单 141/141、原展示包 150/150、Phase VIII 压缩包 SHA 与数值单测 20/20 通过。 |
| 08:32–08:40 | 冻结协议下重开 T3 并评测，新 91 帧 5/5 门通过；浏览器读取完整模型及两种点云。九楼两个同步窗各 45 对，在两个新运行目录重复逐点去畸变和评分。outdoor1 从独立绑定/时钟记录恢复桥段，中途一次序列化失败，后以两个新 ID 重跑。 |
| 08:34–08:46 | 生成米制 T3 USD，核验 20 个物理 prim，两个独立 Isaac 进程分别完成工程图轮驱；按新旧轨迹及逐步接触回读配对。T0 实测及 T3 表面赋色原生录像各 482 帧，完整 T3 同步合成另两部。保留自身深度遮挡下的可见性失败个例。 |
| 08:36–08:53 | Isaac 6 探针 003 空数组、004 私有显示缺 GLX、005 驱动缓存预热超时。005 的壳脚本在执行中改动使收尾解析失败，缺完整退出回执，保留引擎日志。006–008 在单独的私有 Xvfb 上得到立方体阳性；007/008 同机位 TSDF 均可见，粒子显隐未达原门。无主机级图形安装或其他进程干预。 |
| 08:40–终验 | 独立角色从原始 PNG、bag、位姿、网格、碰撞与帧账本重读。SPZ 全量解压，逐项审查两处 S20，补记 outdoor1 每个评分帧原始扫描实际为 7–8 个（共 82）。综合包 001 的嵌套 URL 修正于 002；003 加上完整 T3 USD/SPZ、实走轨迹与 LiDAR 地图/网格。独立浏览器实测通过，ZIP 完整 CRC 通过。决策角色签署 Gate 0–6 及 §0.1 七项。 |

本次实际会话元数据核对为决策 gpt-6.2-astra/xhigh、实施与独立复核 gpt-6.2-sol/high。独立角色仅写自己的复核目录；各实施角色分时使用 GPU，九楼与 outdoor1 分开目录。每一项声明可从[实验注册表](experiment_registry.csv)、[逐运行输入身份](supplement/run_inputs.json)与[服务器文件清单](supplement/server_artifacts.sha256)追到实物。

注册表 ID 的 completion/ 前缀标识 phase9_completion_20261211。路径以首轮服务器目录 phase9_20261211 为基准；合并 _record 目录和其主运行，以单独回执保存命令/代码 SHA。空目录、启动失败、完成部分中间文件、被替代的包均登记。开始或退出时间无直接回执时留空，并列出证据文件时间；无实录 HEAD 的行注明按目录时间和分支历史推断，未提交源文件以工作副本指纹及分项回执为准。图形缓存、会话私有转录和可变 HTTP 访问日志留在本机，静态实验可从 ZIP 重开。

从仓库根目录，用环境的 Python 3.11 构建新目录并校验。完整离线 ZIP 1,295,615,595 字节，SHA-256 为 `c5b259344d3dffcf45482a0651448e2917624f17a1e62bd849ff8e53d234e80f`。

```bash
r=$(realpath ../fly2twin_work/phase9_completion_20261211)
h=$(realpath ../fly2twin_work/phase9_20261211)
../fly2twin_work/environment/native/bin/python -m scripts.phase9.delivery.completion "$h" "$r" "$r/completion_delivery_reproduce_$(date -u +%Y%m%dT%H%M%SZ)"
cd "$r/completion_delivery_003"
sha256sum --quiet -c artifacts.sha256
python3 -m http.server 8129 --bind 127.0.0.1
```

[逐项报告](final_report.md) · [综合包 SHA](supplement/archive.sha256) · [独立复核](independent_review.md) · [决策签署](supplement/decision/acceptance.md)

本次按未跟踪原件 plan9.md 执行，文件 SHA-256 为 `4539e2cc5297a159101fa9e1844a1ddc4734b8412306de922655fa7eed7834ab`。新代码可从 e54cec6、daa5c7c、9d59217、d63a3bb 依次查看。最终包有一项 24 小时的用户级临时预览，服务器本机地址为 http://127.0.0.1:8129/；端口只绑定回环地址。临时预览结束后仍可使用本页静态包和上面的启动命令。
