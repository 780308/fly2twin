# Fly2Twin 第九阶段实验报告

**TUM 的高斯视觉改进已经用于真实轮驱仿真。** 在同一份工程通行图上，T0 彩色 TSDF 与 T2 RGB-D 高斯各自实走 **1.517 m**，两次求解器输出的轨迹和接触逐字节一致。相比严格图，工程图增加了 33 个有深度观测支持的自由格，实走距离增加 **58.0%**。另在 King’s Hall 公开扫描场景完成 **12.499 m** 连续巡航。S20 九楼的 RGB–LiDAR 绑定仍未通过，outdoor1 获得了经 RTK 与 FAST-LIO 交叉测量的局部尺度。

[打开本地展示](../../../../fly2twin_work/phase9_20261211/delivery_001/index.html) · [King’s Hall 原生巡航](../../../../fly2twin_work/phase9_20261211/delivery_001/kings_hall_long_range_robot_patrol.mp4) · [TUM 工程组运动对照](../../../../fly2twin_work/phase9_20261211/delivery_001/tum_engineering_compare.mp4) · [独立复核](independent_review.md)

## TUM 视觉与物理基线

Phase II 已有 TUM 原始 RGB、光轴深度、内参、动捕相机、TSDF 播种、gsplat 短训、Gaussian PLY 导出与 Isaac 场景转换脚本。第九阶段新增训练 RGB 特征三角化、两臂共预算配置、全 SH3 资产重开、TSDF 深度光栅化、同像素评价与运动对照。在冻结的 453 对 RGB-D 中，362 对用于训练或初始化，91 对用于固定相机评分。未对测试图做位姿对齐。

| 91 个留出视角，320 × 240 | T0 第八阶段 TSDF | T1 纯 RGB 高斯 | T2 RGB-D 高斯 |
|---|---:|---:|---:|
| PSNR ↑ | 15.002 dB | 18.383 dB | **18.952 dB** |
| SSIM ↑ | 0.524 | 0.628 | **0.670** |
| LPIPS ↓ | 0.454 | 0.345 | **0.282** |
| 共同有效像素深度绝对误差 P50 / P90 ↓ | **1.57 / 8.74 cm** | 16.89 / 86.93 cm | 8.59 / 23.42 cm |
| 法线夹角 P50 ↓ | **23.07°** | 59.83° | 51.47° |
| 训练预算、最终规模 | 冻结资产，601282 三角面 | 2000 步，694948 个高斯 | 2000 步，906517 个高斯 |
| 本轮优化耗时、峰值预留显存 | 重开评分 | 18.93 s，1.90 GiB | 52.40 s，2.42 GiB |

深度统计共同覆盖 5,096,875 / 5,277,019 个实测有效像素。T1、T2 各以 18,768 个训练种子启动，T2 同时变更种子来源与深度监督，组间差不能单独归因于一种正则项。T2 的桌面和机架纹理更清楚，薄线、近地漂浮和重影仍可见。训练各用一个随机种子，T3 留待新的独立检验集。两份完整 SH3 PLY 可在独立浏览器交互重开，也有量化 SPZ。T2 的 906517 个中心已转为 Isaac 6 原生粒子场并重读。[视觉流程与参数](P0_tum_3dgs/workflow_audit.md) · [固定相机对照](P0_tum_3dgs/visual_comparison/index.html) · [逐帧和几何指标](P0_tum_3dgs/results.md) · [打开完整高斯与点云](P0_tum_3dgs/reproduce.md)

## TUM 工程补通与实跑

第八阶段局部四圈实走 1.693 m。新阶段选用严格图上的单程做物理基线，使用同版官方 CAD、冻结车体包络 0.134 m、净距门槛 0.120710678 m 和 120 Hz CPU PhysX。重建地图的 1268 帧原始深度排除了 91 帧冻结深度和 1 帧动捕间隔不合格的数据。相机中心覆盖约 2.54 × 2.21 m；深度端点的水平外包框约 11.34 × 11.71 m，包含远处墙体和零散观测。历史的 126 格来自 2 cm 规划网格上的地面支撑、车身膨胀、安全与规划预留。严格地图的自由格均落在旧图范围内，单纯放大裁剪框没有恢复通道。

| 同路线 T0/T2 分别运行 | 严格图 | 工程图 |
|---|---:|---:|
| 地图分辨率、最大可行车心分量 | 5 cm，69 格 | 5 cm，95 格 |
| 最长四邻最短路 / 连续取直路线 | 1.250 / 0.973 m | 1.850 / 1.534 m |
| 实走 / 终点误差 | 0.960 m / 13.70 mm | **1.517 m / 13.80 mm** |
| 跟踪 RMSE / 轮滑移绝对值 P95 | 4.29 mm / 0.259 | 6.06 mm / 0.225 |
| 扫掠净距下界 | 136.08 mm | 145.09 mm |
| 稳态有支撑的求解状态 | 1572/1572 | 2287/2287 |
| 非支撑正冲量 / 主动守卫停车 | 0 / 0 | 0 / 0 |

工程图复查原始 640 × 480 深度对整个车身高度柱的投影与地面支撑，保留全部 2358 个原占据格。实际车身行驶中有 0.356 m 经过严格图原本净距不足的区域，14 个新地面碰撞格有原始观测。该路线没有依赖假设补片。两个地图上的 T0/T2 都使用相同碰撞几何，各对轨迹、接触完全一致，各自通过事先冻结的绝对门与不退化容限。两分量的路径长度反映当前地图和搜索规则，不能解释为连续空间中所有可能曲线的上界。[严格图](P1_tum_long_patrol/full_scene_map_audit.md) · [工程组逐步验收与地图对照图](P1_tum_long_patrol/engineering/results.md) · [同路线绝对和配对容限](P0_tum_3dgs/configs/tum_motion_gates.json)

工程组画面使用实拍相机 275 与 094、完整高斯和同一运行的刚体姿态。各自视觉深度遮挡的严格图诊断中，T2 浮点导致 27/339 帧车身完全被遮住。展示版使用实测 TSDF 提供共同遮挡，工程组 482/482 帧可见机器人。这段同步合成与 King’s Hall 原生 Hydra 录像分别标注。[工程组运动对照](../../../../fly2twin_work/phase9_20261211/visual_t2_eng_composite_001/tum_t0_t2_physx_composite.mp4) · [合成回执](../../../../fly2twin_work/phase9_20261211/visual_t2_eng_composite_001/composite_receipt.json)

**TUM 附加原生录像 BLOCKED。** 在严格图的第 095 个 TUM 实拍机位，Isaac Sim 6 已重开高斯组合场景。第一次启动缺少历史脚本导入，修复后两次分别尝试 640 × 480 等待渲染通知、320 × 240 直接请求视口图像，两次均在首帧超时，共生成 0 张原生 PNG。现有日志把阻塞定位到无头视口捕获，尚不能确定驱动或渲染器的具体根因。TUM 的运动视频来自实际 PhysX 轨迹与高斯同步合成，King’s Hall 主片则来自 Isaac Sim 5 原生视口。[TUM 展示与录像证据](P0_tum_3dgs/robot_integration.md) · [640 × 480 超时](../../../../fly2twin_work/phase9_20261211/visual_t2_native_002/gaussian_native_exception.txt) · [320 × 240 超时](../../../../fly2twin_work/phase9_20261211/visual_t2_native_003/gaussian_native_exception.txt)

## 超过 10 m 的跨区巡航

TUM 的工程通道仍局限在一个 2 m 分区，因此按计划切换至公开的 Skokloster Castle King’s Hall。扫描跨度约 18.33 × 24.62 × 7.22 m。计划路径跨越八个 2 × 2 m 空间格，共 14 个路点、7 次超过 25° 的转向，起终点分离 5.33 m。车身实际扫过的 XY 外包框约 6.21 × 4.29 m。

低速预演实走 12.500 m。第一次正式执行在窄段触发制动守卫，实走 11.429 m，未抵达终点。末三段限速改为 0.10 m/s 后，三次正式重复各实走 **12.499 m**，其中 drive 相位 12.439 m。真实时间轴均为 101.733 s、12208 个物理步；跟踪 RMSE 7.37 mm，终点误差 10.64 mm，最小扫掠净距 124.82 mm，超过门槛 4.11 mm。稳态支撑 11608/11608，非支撑碰撞 0。三次逐步轨迹 SHA 一致；它们证明在冻结条件下可复现。此实验针对静态扫描地图。[运行对照与失败记录](P1_tum_long_patrol/route_design.md) · [重开 USD](../../../../fly2twin_work/phase9_20261211/nav_castle_usd_001/castle_patrol.usda)

原生 Hydra RTX 录像从 tick 0 到 12208 每四步输出一张画面，共 3053 张原生 1920 × 1080 图像。录制运行的轨迹 SHA 与三次正式重复相同，逐帧车身姿态最大差为零。独立重算全部视线，3053/3053 帧的车体中心在画面内，且未被场景网格挡住。主片、俯视和技术叠加三个成片各 101.767 秒，均已完整解码 3053/3053 帧。最后一帧 PTS 为 101.733 秒，它显示物理时间轴的终点。起始俯视中，地砖纹理在前约 0.5 秒逐渐变清晰，部分跟拍阴影中的车身较暗。[原生回执](../../../../fly2twin_work/phase9_20261211/nav_castle_record_005/capture_receipt.json)

[原生 MP4](../../../../fly2twin_work/phase9_20261211/delivery_001/kings_hall_long_range_robot_patrol.mp4) · [俯视路线](../../../../fly2twin_work/phase9_20261211/delivery_001/top_down_long_route.mp4) · [技术叠加片](../../../../fly2twin_work/phase9_20261211/delivery_001/technical_route_overlay.mp4) · [物理与录像验收](P1_tum_long_patrol/recording_status.md)

## S20 九楼与 outdoor1

**九楼配准 BLOCKED。** 两窗分别有 1799、1798 个相机设备时间戳与 MCU 事件逐帧相等，仍缺曝光中心、读出与延迟的实测语义。原版 VGGT 在低激励窗提供了可比较的相对轨迹，高激励窗后段三个参考中心误差达 1.39–2.43 m。新结构标定按窗口、拟合段、时钟策略与初值做了 40 次拟合，四个自由时差候选最大相差 27.34 cm、7.44°。固定 PnP 的历史控制臂深度误差中位数为高窗 21.61 cm（94/120）、低窗 16.23 cm（86/120）；另在独立时间和像素双留出上，本窗结构候选均未稳定胜过厂商对照。设备时标相等只定位了日志中的事件，无法判定真实曝光延迟。当前证据将跨窗不稳定性、运动激励不足和曝光时序不确定列为主要限制，各因素的单独占比尚无法辨识。优先补采曝光硬件时标、不同距离的静止多平面靶以及多轴运动，留出另一段门框或墙地交界重新投影验证。[分窗留出、结构证据与补采协议](P2_s20_calibration/calibration_conclusion.md)

**outdoor1 尺度 PARTIAL，RGB 联合导航 BLOCKED。** 同窗原始包中有 RTK、LiDAR 和 IMU。两条米制参考分别给出 118.75 和 119.16 m/S80 单位，两者均排除 934–941 的八个异常中心。使用未参加时序拟合的 17 个中心，FAST-LIO 对齐 RMSE 为 9.87 cm，RTK 对齐为 51.36 cm。17 帧共有 163977 对 LiDAR–PGSR 深度，逐帧深度绝对误差中位数的中位数为 0.617 m；向上方向两种估计相差 4.36°。本轮导出独立 LiDAR 坐标下的三态图、地面候选与 389828 面低矮障碍包络。这些资产可作几何诊断，其中 957 帧用于建图、240 帧留作检查；FAST-LIO 位姿本身使用全序列。S80 与轮式车的碰撞绑定仍缺验证。下一步先查 941→962 的原始绑定跳变，再用跨距离独立控制点和实际曝光信息核对表面与姿态。[传感器库存](P3_outdoor1_metric/sensor_inventory.csv) · [尺度测量](P3_outdoor1_metric/metric_scale_report.md) · [地图资产](P3_outdoor1_metric/gravity_ground_report.md) · [导航结论](P3_outdoor1_metric/navigation_readiness.md)

**验收结论。** Gate 0、1、2、3 与主交付独立复核 Gate 6 通过，Gate 2 的 TUM 覆盖判定触发了预设场景回退。Gate 4 诊断通过、九楼绑定仍阻塞。Gate 5 的局部尺度部分通过，RGB 联合导航仍阻塞。[逐门签署（Gate 0–6）](scientific_signoff.md) · [阶段日志](PHASE9_EXECUTION_LOG.md) · [运行登记](experiment_registry.csv) · [第八阶段对照](cross_stage_comparison.md)

## 打开与复验

直接打开服务器展示目录的 index.html 可查看长程三片、TUM 工程运动片和固定相机对照。在该目录运行本地 HTTP 服务可用交互浏览器载入完整 T1/T2 高斯，按 V 切换初始化点云。展示包包含 150 个带哈希的文件，占约 552 MiB。[展示目录与本地服务说明](../../../../fly2twin_work/phase9_20261211/delivery_001/sources.md)

在项目根目录执行下列命令，依次核对 Git 中的轻量交付、服务器关键资产和本地展示包。各场景的完整复跑入口见分项报告，King’s Hall 每一帧原生 PNG 的身份列于帧账本。

```bash
report_dir="$PWD/study/phase9/2026-12-11"
run_dir="$(realpath ../fly2twin_work/phase9_20261211)"
sha256sum --quiet -c "$report_dir/artifacts.sha256"
(cd "$run_dir" && sha256sum --quiet -c "$report_dir/server_artifacts.sha256")
(cd "$run_dir/delivery_001" && sha256sum --quiet -c artifacts.sha256)
```

[视觉与训练](P0_tum_3dgs/reproduce.md) · [工程图和成对仿真](P1_tum_long_patrol/engineering/reproduce.md) · [长程地图与影片](P1_tum_long_patrol/reproduce.md) · [九楼标定](P2_s20_calibration/reproduce.md) · [室外尺度和诊断地图](P3_outdoor1_metric/reproduce.md)
