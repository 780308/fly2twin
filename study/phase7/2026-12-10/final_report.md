# S20 九楼 · Isaac Sim 三维动力学巡航

已在 S20 九楼三维场景中用真实轮关节完成闭环、掉头和在线避障；TUM 次场景两个局部用例也已复现。可直接观看 79.7 秒主片，或在 TurboVNC 独立窗口跑同一套控制器。当前待人工完成影片评审和教程末尾的参数实践。[观看主片](../../../../fly2twin_work/phase7_20261210/video_delivery_003/s20_isaacsim_patrol_demo.mp4) · [七段影片](../../../../fly2twin_work/phase7_20261210/video_delivery_003/review.html) · [打开实时窗口](P1_robot_patrol/live_view.md) · [学员实践](teaching/ISAACSIM_SCENE_TO_ROBOT_TUTORIAL.md)

### 实测资产、坐标与碰撞面

本轮在同一个 S20 九楼米制 Stage 上运行正常闭环、两组通道试验和有／无动态障碍的配对试验。上游是自采 Livox 回波、FAST-LIO 位姿与 IMU 重力；2,841,690 条配准射线支撑三态体素和有限地面。碰撞层使用经过哈希校验的实测地面与 240,036 个障碍三角面，显示层可叠加 139,710 个实测点。RGB 与 LiDAR 的时空对齐仍待标定。颜色、剖视和橙色 Unknown 边界是显示辅助，障碍表面没有墙或柱的逐物体语义标签。[资产与代码来源](P0_s20_scene/historical_assets.json) · [坐标与变换](P0_s20_scene/coordinates.md)

USD 采用每单位 1 m、Z-up，Map 到 World 的变换为恒等，场景重力沿 −Z、大小约 9.809 m/s²。历史四条路线的 1,910/1,910 次向下 PhysX 射线都命中对应地面；网格插值与实际命中高度最大差 1.07 × 10⁻⁸ m。原网格保留局部非流形棱和材料索引警告，本报告的导航验收仅覆盖经过测量的路线。0.10 m 栅格里的 Unknown 和地图外界均参加净距计算。[局部地面、拓扑和负例](P0_s20_scene/scene_audit.md) · [物理查询回执](P0_s20_scene/scene_validation.json)

### 机器人、控制与接触

同一 Burger 派生 USD 有四个动态刚体，两个沿 +Y 转动的驱动轮关节和一个被动后支撑。在每次试验起点放置后，控制器依据仿真真值姿态发出左右轮目标；CPU PhysX 以 120 Hz 求解重力、有限力矩驱动与接触并读回位姿。底盘平移与转动均来自求解器。P0 的无命令被动放置通过严格静置；持续刷新零轮速的承重试验末段有 2.081 mm/s 小幅运动，超过该静置诊断的 1 mm/s 阈值。正式路线的到点停车沿用 Phase VI 的 0.02 m/s 速度条件。[落地读回](P0_s20_scene/scene_validation.md) · [本轮控制及现场采集](../../../scripts/phase7/patrol/patrol.py)

### 五次 S20 实走

距离和时间由逐步 PhysX 位姿和仿真时钟计算。RMSE 是对当前航段投影的横向／端点跟踪误差，包含航段有定义的样本；净距为整车扣除半径 0.134 m 全朝向包络后的区间下界。冻结的安全门槛为 0.120711 m。[原始指标摘要及逐项 SHA](P1_robot_patrol/metrics/patrol.csv) · [逐间隔独立复算](P1_robot_patrol/metrics/swept_clearance.json)

| S20 用例 | 初始计划 / 实走 m | 时间 s | 跟踪 RMSE mm（分母） | 终点 mm | 最小净距 m | 非地面接触 |
|---|---:|---:|---:|---:|---:|---:|
| A 正常闭环 | 3.480 / 3.44572 | 29.583 | 9.383（3,352） | 12.781 | 0.14525 | 0 |
| B 双侧有实测截面的掉头 | 1.170 / 1.14070 | 11.858 | 4.319（1,225） | 15.596 | 0.19666 | 0 |
| B 紧通带对照 | 3.171 / 3.15830 | 19.625 | 3.215（2,157） | 14.030 | 0.13405 | 0 |
| C 无障碍直达 | 1.120 / 1.10721 | 7.875 | 0.032（747） | 13.039 | 0.15515 | 0 |
| C 运动中加入障碍 | 1.120 / 1.77629 | 20.967 | 7.712（2,318） | 14.010 | 0.13384 | 0 |

A 完成矩形的四段并回到起点附近，终点航向误差 0.382°。B 在同一 Stage 的第 3 个已知 Free 连通分量独立起步，两段之间转向 160°，终点航向误差 1.137°。每隔 1 cm 按横向检查实测障碍：转角附近，计划路线进段 24/73、出段 11/46 个截面，在地上 0.16、0.35、0.75、1.05 m 四个高度两侧均命中障碍三角面；沿实走复算分别为 22/70、11/42，宽约 1.967 m、2.564 m。其余截面保留缺测状态。选用较宽通道是为了保留双侧测量证据和既定安全余量。紧通带对照局部宽约 0.734–0.736 m，其中一侧属于 Unknown。[冻结路线](P1_robot_patrol/experiment.json) · [独立原始数据审查](P1_robot_patrol/independent_audit.md)

C 的两次试验共用初始地图、起终点和传感器。动态组在第 136 步以 0.18913 m/s 行驶时插入测试块；插入前 Stage 和物理查询均无此块。第 168 步五束射线触发，实测 0.20065 m/s，立即请求制动。75 ms 后首次低于 0.02 m/s，这段实走 4.903 mm；到第 236 步持续静置确认时，距触发点约 5.524 mm。实测命中两格，含邻域共增加 12 格，占据更新使原直路失效。六航点新路线规划净距约 0.13707 m，第 426 步转向后恢复前进。无障碍对照在 79 次扫描中无回波、无警报、无地图改动，支持本处净空对照；使用的是模拟射线和真值定位。[逐步事件及新路线](P1_robot_patrol/metrics/dynamic_events.json) · [原始扫描、轨迹和地图的读法](P1_robot_patrol/reproduce.md)

五组共 108,158 条接触点记录（包括重复时间步及多点接触），全部来自指定地板。最深求解器地面接触距离约 −0.090 mm。落地后各组每步均有支撑；动态组制动等阶段出现最大约 3.27° 俯仰。存在轮滑，按有轮速目标的单轮样本，A 的绝对滑移比 P95 为 0.712，B 为 0.632，C 动态组为 0.876。该量对小前进速度和原地转向敏感。A 的纯轮里程计终点误差约 0.344 m，实际控制用求解器定位，不能据此推出纯轮里程计或现实机器人定位性能。[滑移、姿态与接触指标](P1_robot_patrol/metrics/patrol.csv) · [指标实现](../../../scripts/phase6/dynamics/telemetry.py)

### 从全新进程复现与学员实践

除正式实验外，另从原有 Phase VI 控制入口新开 Kit，重新加载 P0 场景完成 A；又从 Phase VII 入口在逐帧回调开启时重新跑 A。两种入口得到的原始轨迹和接触 CSV 与正式运行逐字节一致。P0 另外从历史输入重组工程，19/19 项 SHA 与首次构建相同。脚本与场景独立于会话运行。[复跑命令](P1_robot_patrol/reproduce.md) · [基准闭环](P1_robot_patrol/metrics/reference_closed_loop.csv) · [场景重组](P0_s20_scene/cpu_reproduction.json)

教程沿同一条实际航段解释从 LiDAR、网格、USD、关节轮速、求解器、状态回读直到视口录像的调用关系。维护者将闭环速度上限从 0.20 调至 0.16 m/s 后复跑，耗时从 29.583 s 变为 33.417 s，实际路径从 3.44572 m 变为 3.44654 m。学员亲自修改参数、运行和解释结果的项目保留 **pending**。[教程与实践步骤](teaching/ISAACSIM_SCENE_TO_ROBOT_TUTORIAL.md)

### Isaac Sim 三维画面与实时入口

主片 79.700 s，共 2,391 帧。有跟拍、全局、俯视、车载前视和中文事件字幕；另有六段单项视频，包括 B 全段和 C 的无障碍对照。每张源图在当次 PhysX 步后直接从 Hydra RTX 获取，原生 1280 × 720、15 fps，交付为 1920 × 1080、30 fps。四次录屏的原始物理轨迹与接触 CSV 和相同用例的独立 CPU 运行逐字节相同。终版 B 跟随机位全程固定偏置，179 个采样零切换，最大相邻机位位移 13.37 mm。主片有明确标出的定格、1.25 倍和四分之一速段落；所有 6,029 张输出帧均可追溯至原始图像和物理时刻。[主片和附片](P2_video/reproduce.md) · [逐帧验证](P2_video/media_readback.json) · [关键画面](P2_video/main_review.webp)

需要现场运行时，可在服务器 TurboVNC 桌面另开独立 Isaac Sim 窗口观察实际求解；选择 `dynamic_obstacle` 能看见测试块出现、传感器返回和更新后的路线。图形入口真实运行 C 并取得与正式 CPU 相同的逐步物理记录。[在 TurboVNC 实时运行](P1_robot_patrol/live_view.md)

### TUM Freiburg1 Room

在 S20 的三维展示完成后，以相同的机器人 USD、动力学和控制器配置运行 TUM 两条局部路线。0.14 × 0.12 m 矩形闭环实走 0.49460 m，终点误差 17.419 mm；紧通带实走 0.48754 m，终点误差 18.240 mm。分别有 1,771、585 个物理状态，二者均为零非地面接触。每条路线另从新进程复跑，原始轨迹、接触和校验回执逐字节相同。覆盖范围为已测小分量。[本轮指标与证据边界](P3_tum_optional/scene_audit.md) · [一键重跑](P3_tum_optional/reproduce.md)

### 验收与人工操作

| 计划验收项 | 状态 | 读回位置 |
|---|---|---|
| Gate 0–1　输入、环境、坐标、三维场景 | 通过 | [P0 物理与视口读回](P0_s20_scene/scene_validation.md) |
| Gate 2–3　动态底盘、闭环、通道 | 通过 | [S20 原始数据独立核查](P1_robot_patrol/independent_audit.md) |
| Gate 4　动态障碍 | 通过 | [物理事件](P1_robot_patrol/metrics/dynamic_events.json) · [屏幕可见的对应帧](P2_video/event_times.csv) |
| Gate 5　三维影片 | 通过 | [影片独立审查](P2_video/independent_visual_review.md) |
| Gate 6　从新进程复现 | 通过 | [独立运行 SHA](P1_robot_patrol/metrics/implementation_a_reopen.json) · [TurboVNC 运行](P1_robot_patrol/live_view.md) |
| Gate 7　TUM 小范围迁移 | 通过 | [TUM 重复运行读回](P3_tum_optional/verification.json) |
| 教程末项目　学员改参数、跑一次、解释结果 | 等待本人 | [实践入口](teaching/ISAACSIM_SCENE_TO_ROBOT_TUTORIAL.md) |

人工评审时可打开主片，从 31.73 s 看 B 转弯，45.67 s 看障碍首次入画，48.87 s 看改道。教学实践请在配置副本修改一项速度，提交自己的运行目录、用时、峰值速度和终点误差，并解释观察到的变化。

从本工作树根目录运行 `sha256sum -c study/phase7/2026-12-10/artifacts.sha256` 核实仓库交付文件，运行 `sha256sum -c study/phase7/2026-12-10/server_evidence.sha256` 核实本机 207 份运行实物，含视频、帧账本、重跑证据、场景及 GUI 输入清单。[仓库文件 SHA](artifacts.sha256) · [服务器证据 SHA](server_evidence.sha256) · [独立审查](independent_review.md)
