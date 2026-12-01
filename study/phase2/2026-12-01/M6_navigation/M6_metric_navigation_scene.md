# M6 米制导航与视觉资产验收

S20 九楼的扫描碰撞子项通过。CPU PhysX 在同一米制 USD 中验过 13 条规划路径。九楼两段开发录制均未通过 RGB 与扫描几何的留出绑定门，正式 Gaussian 训练与视觉碰撞绑定保留未通过。独立的 TUM 真实办公室 RGB-D 通过米制、视觉 USD 导入与碰撞验证。两项结论均限定在各自采集和可通行区域。 [TUM 米制报告](tum_metric_scene.md)

## S20 九楼输入和坐标

采用冻结的 `cal_dev_high_excitation` 约 90 秒 ROS1 bag，与历史固定参数 FAST-LIO B 结果按原 bag SHA 匹配。记录 897 帧设备时基的 IMU 位姿，发布约定是 `T_camera_init_from_body`，姿态为 xyzw，时间为 LiDAR Header 加有效末点偏移。配置固定 `R_imu_from_lidar=I`、`t_imu_from_lidar=(-0.011, -0.02329, 0.04412) m`，LiDAR/IMU 偏移设 0 s。这是开发窗上已有的条件后备参数。输入坐标直接来自 Livox 米制量测，配准与位姿质量仍依赖该 LIO 解算和条件外参。历史 vendor 文本位姿使用另一时钟，只保留为盘点证据。包内 timebase 与 Header 偏差不超过 245 ns。在去掉首尾各 5 包后，原始末点与最近 LIO 位姿的时间差 P50/P95/最大值为 0.005/0.391/1.781 ms。逐点在设备时基作线性平移和 SLERP，超过 120 ms 包夹间隔或超出边界的点退出。 [原始清单](scene_selection.md) · [袋身份与条件外参](../../../../../fly2twin_work/phase2_20261201/m6_floor9_02/inputs.sha256) · [逐点时钟与坐标](../../../../../fly2twin_work/phase2_20261201/m6_floor9_02/recording/recording.json)

Livox 原始流 900 包和 17,985,792 点。取 0.50–20 m 有限量程、`tag=0` 正常回波，同一时刻和线号保留最近有效物理回波候选再做置信过滤。本次有 14,254,934 个通过原始筛选的点，按包错位每 5 取 1 后得到 2,841,690 条成功配位姿的射线，覆盖 896 包。射线从 LiDAR 原点计算，前 0.50 m 和终点前 0.05 m 保留测量缓冲。DDA 遇到已有多包实测占据即停止。占据需要至少 2 个不同包命中，自由需要至少 3 个不同包穿越且该体素零回波。单包命中、有遮挡及无传感器视野均保留未知。 [Mid-360 数据与 Tag 规范](https://livox-wiki-en.readthedocs.io/en/latest/tutorials/new_product/mid360/livox_eth_protocol_mid360.html) · [射线实现](build_occupancy.py)

IMU 重力取 LIO 源坐标末 200 个解算值的向量中位，方向散布 P95 为 0.109°。把该方向旋转到世界负 Z 并保留估计地面斜率。地面平面和 IMU 上向相差 0.481°。地面模型使用训练时间块，85,001 个近地面候选中保留 22,914 个独立时间块候选用于检查，残差 P50/P95 为 0.86/8.15 cm。网格中 8,991 个地面格至少有 2 包 ±8 cm 地面支持，物理地面三角片只覆盖这些格。USD 配置重力为 9.809 m/s²，该数值源于 LIO 归一化常量和解算方向。组合矩阵 `T_world_from_lio`、平面和 stage 米制存于运行证据。 [重力与地面](../../../../../fly2twin_work/phase2_20261201/m6_floor9_02/occupancy_retry/occupancy.json)

| 输出 | 未知 | 自由 | 占据 |
| --- | ---: | ---: | ---: |
| 10 cm 体素，210 × 180 × 40 | 1,194,995 | 244,958 | 72,047 |
| 全体箱身高度的 10 cm 平面格，210 × 180 | 28,902 | 5,186 | 3,712 |

箱体为 32 × 28 × 42 cm，扫掠的体积下边界高于拟合地面 10 cm。规划以 21.26 cm 平面外接圆作为 footprint，外加 5 cm 安全边界和栅格半对角保护。高度带中有占据即占据判定，未知和缺地面均阻断运动。膨胀后可用 1,859 格，最大的四个 4-连通分量为 865/496/288/202 格。当前证据支持分带局部路段，跨分量的整层通行仍需测量。障碍三角面 240,036 个，实测支持地面三角面 42,848 个。 [地图与路径图](figures/floor9_occupancy_paths.png) · [三态数组](../../../../../fly2twin_work/phase2_20261201/m6_floor9_02/occupancy_retry/occupancy.npz)

## Isaac Sim 实测

`m6_floor9_02/isaac_05` 以隔离 CPU PhysX 运行，Kit 107.3.1，Isaac Sim 5.0.0 构建。USD 重开后读取实测扫描预览 139,710 点及 collider。统一坐标系为右手 Z-up、每单位 1 m。A* 用同一个膨胀地图规划，PhysX 沿每一段对实际尺寸箱体做连续扫掠并检查路径点重叠。四条开阔路径、四条窄支持路径、两条绕实测障碍的膨胀带路径、三条靠近未知边界的路径全部通过。绕行用例绕开含安全余量的占据膨胀带。实体直达的阳性控制单独设计并全部撞上真实障碍 mesh。 [USD](../../../../../fly2twin_work/phase2_20261201/m6_floor9_02/isaac_05/floor9_metric_navigation.usda) · [路径与坐标](../../../../../fly2twin_work/phase2_20261201/m6_floor9_02/path_tests/routes.json) · [CPU PhysX 逐条回执](../../../../../fly2twin_work/phase2_20261201/m6_floor9_02/isaac_05/physx_paths.csv) · [PhysX Scene Query 接口](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/runtime/source/omni.physx/docs/api/python.html)

13 条路径合计 495 段连续扫掠、508 个路径点重叠查询，结果均无碰撞，2,032/2,032 个路径点箱角向下查询命中拟合地面。4 个已占据目标都拒绝且直达 PhysX 全命中。4 个未知目标都拒绝，其中以原地图为准，PhysX 无命中时也不会将未知区域升级为自由。独立动态正控用 1 kg 箱体，150 步后箱底距离USD 拟合地面约 7.39 µm。该值量的是引擎落地和 USD 一致性，现场地面误差以厘米级的留出残差为准。交付覆盖几何路径验证和单独重力落地正控，机器人运动控制、执行误差与动态避障未在这批运行中验证。 [完整引擎结果](../../../../../fly2twin_work/phase2_20261201/m6_floor9_02/isaac_05/physx_results.json) · [启动与退出](../../../../../fly2twin_work/phase2_20261201/m6_floor9_02/isaac_05/kit.log)

## S20 RGB、时钟和视觉绑定

每个开发窗按原 RGB 每三帧抽取一帧，冻结连续 600 张，在删除任何姿态或重建不良帧前留出 120 张。视觉角运动拟合独立保留后段 180 张；使用 SIFT 相互匹配、标定内参下拟合本质矩阵，再与设备时基中的 LIO 相对转角比较。时钟偏移搜索步长 5 ms，选择界限为拟合中位角误差 ≤最优值 +0.20° 的带宽不超过 20 ms。对比 YAML 外参和取逆时，两个窗口均显著支持 `T_camera_from_lidar` 方向。两个窗口的近优时间带分别宽 30 和 50 ms，物理曝光时刻仍未被验收。 [每帧冻结表](../../../../../fly2twin_work/phase2_20261201/m6_floor9_02/visual/frames.csv) · [高激励时钟](../../../../../fly2twin_work/phase2_20261201/m6_floor9_02/visual_clock/camera_clock.json) · [低激励时钟](../../../../../fly2twin_work/phase2_20261201/m6_floor9_low_01/visual_clock/camera_clock.json)

纯图像模型使用固定针孔内参和 480 张训练图，COLMAP 只在训练图优化。高激励最大分量 99/480，10 个分量。最大分量用训练姿态拟合 Sim(3) 后，25 张独立留出 PnP 的位置 P90 为 6.50 m，转角 P90 为 52.3°，存在明显片段跳接。使用实际 Fly2Twin 三轮外部位置先验 BA，直接在 LIO 米制坐标中优化，无事后 Sim(3) 修正。以独立留出图像在训练 landmarks 上 PnP，之后投影独立 Livox 深度到同一画面，对每帧至少 20 个可信局部配对求绝对深度差中位；以至少 30 张图且视角中位值 ≤10 cm 为碰撞绑定门。相机/深度绝对误差来自不同来源，仍受条件标定、深度采样及同场景遮挡影响。 [SfM 分量和留出](../../../../../fly2twin_work/phase2_20261201/m6_floor9_02/visual_alignment/binding.json) · [BA 实现](external_ba.py) · [留出投影实现](score_visual_alignment.py)

| 捕获窗 | 角运动拟合/留出配对 | 优选 RGB Header 偏移和近优区间 | BA 留出 PnP | 位置/角度 P90 | 留出 LiDAR 深度视角 | 深度绝对误差视角中位 | 平移负对照 |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: |
| 高激励 | 242/65 | +10 ms，−10 至 +20 ms | 102/120 | 12.8 cm / 2.68° | 94 | **21.2 cm** | 67.0 cm |
| 低激励 | 149/102 | +5 ms，−20 至 +30 ms | 91/120 | 6.53 cm / 5.14° | 86 | **16.0 cm** | 44.5 cm |

高激励重新优化 478 个姿态，其中 435 个有视觉 landmark 支持，模型 8,874 点、训练平均重投影 0.576 px。低激励 BA 保留了 Ceres 第三轮达到 101 次迭代上限的可用解。两窗的独立深度均未通过，九楼的视觉估计已有可用局部，但不足以在整个 USD 中声明 Gaussian 与实测碰撞对齐。九楼未运行基于该相机包的深度模型、窗口/回访融合和 Gaussian 训练。已交付的 Mesh 构建使用真实 LiDAR 回波占据与受支持地面，不调用视觉深度。 [高激励 BA 回执](../../../../../fly2twin_work/phase2_20261201/m6_floor9_02/visual_ba_alignment/binding.json) · [低激励 BA 回执](../../../../../fly2twin_work/phase2_20261201/m6_floor9_low_01/visual_ba_alignment/binding.json) · [失败分布](figures/floor9_rgb_binding.png)

原盘点中的 `office_gs_03/04` 仅发现历史记录。九楼旧 `floor9_minimal_scene_pilot` 属于另一重访窗口，拥有旧稀疏视觉、USD 和网格探针。文档中的 PhysX 当时缺失；本次未将旧栅格、旧场景或外部测试窗口作为验收证据。若要补采九楼的全链路，采一段同一设备时钟或硬触发的 300–800 关键帧 RGB/LiDAR/IMU；在采集前固定独立标靶外参，保留触发脉冲、曝光中心和重放日志；低速双向走过两个转角和窄区，保证离地 10–52 cm 同时可见真实地面和障碍，再按固定留出通过投影深度与未知拒绝。

[TUM 真实独立 RGB-D 对照详见其验收报告](tum_metric_scene.md)。

## 复跑

[九楼复跑入口](reproduce_s20.sh)。工作目录全部位于同级 `fly2twin_work/phase2_20261201/`，大文件保持在 Git 外。`m6_floor9_01` 和 `m6_floor9_02` 含 JSON 类型首测失败和已保留的更正。Kit 早期行为包含 detached 后无渲染进程清退阻塞。最终实测 `isaac_05` 在 PhysX detach、工件完整收盘后退出，进程返回码 0。
