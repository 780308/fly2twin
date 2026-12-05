# S20 九楼时钟与坐标审计

高激励窗 1,799/1,799 帧和低激励窗 1,798/1,798 帧的 cam0 Header，与 `metadata/info.bag` 中 `/sharevins/shot` 的 MCU 日历加微秒时间一一对应，时间戳差逐帧为 **0 ns**。这条证据确定了 RGB 的设备时钟标签。现有消息无法恢复 cam0 曝光积分的起止、中心、滚动读出参数和 MCU 事件到实际曝光的延迟。 [旁路消息原文和统计](evidence/capture_metadata.json)

## 原始链路

| 项目 | 高激励 | 低激励 |
| --- | ---: | ---: |
| CAL_DEV 原始 bag 字节 | 689,593,281 | 699,107,456 |
| cam0 RGB / MID-360 LiDAR / MID-360 IMU | 1,799 / 900 / 18,000 | 1,798 / 900 / 18,000 |
| 同源历史固定 B FAST-LIO Odometry | 897 | 897 |
| RGB Header 零偏移可插值，窗外 | 1,791/1,799，前 7 后 1 | 1,790/1,798，前 8 后 0 |
| Phase II 偏移与可插值分母 | +10 ms，1,791/1,799 | +5 ms，1,790/1,798 |
| 位置括号 P50 / P95 / 最大 | 99.945 / 100.439 / 101.730 ms | 99.865 / 100.363 / 101.677 ms |
| IMU Header 间隔 P50 / 最大 | 4.987 / 6.033 ms | 4.972 / 6.030 ms |
| `LiDAR timebase − Header` 最小 / 最大 | −239 / +245 ns | −236 / +241 ns |
| `FAST-LIO 末点 − 原始末点` 中位 / 最小 | −0.005 / −1.781 ms | −0.005 / −1.742 ms |
| 原始点 → 可信首回波 → 固定抽样 → 可配位姿 | 17,985,792 → 14,254,934 → 2,850,973 → 2,841,690 | 17,996,448 → 15,197,795 → 3,039,545 → 3,025,986 |

原始 ROS1 bag 逐条复读。Odometry 来自各自历史固定参数 B 的 `consumer_topics.bag`，平移、四元数与 Phase II `rays.npz` 完全一致。两窗 `per_frame_stats.csv` 开始帧与原始包 Header 一一对应且相差 0 ns，位置日志平移也与 Odometry 一致。FAST-LIO 前三包没有结果。源码将 Odometry Header 设为经预处理的扫描末点，用 LiDAR Header 作扫描起点。逐点继续用原始 `timebase + offset_time`。两窗有 9,283/13,559 个已抽样首回波落在 Odometry 支持范围外，区间内没有超过 120 ms 的括号。 [高窗时钟](evidence/high_clock_summary.json) · [低窗时钟](evidence/low_clock_summary.json) · [源码与输入身份](evidence/run_identity.json)

记录时间与设备时间相差约 49,595,058 秒。旧 vendor `frame_pose.txt` 与录制时基同量级，在高/低窗其时戳与最邻近 RGB bag 写入之差中位 14.91/16.73 ms。它的空间和时钟链未独立验收，本轮保留为审计证据。

## MCU 事件、PPS 与曝光

- `/sharevins/shot` 有 41,003 条，消息定义包含 MCU 事件 ID、photo_num、日历与微秒。高/低窗 cam0 首末时间间分别有 1,800/1,800 条 MCU 事件，有 1/2 条未找到 RGB。缺帧后 cam0 ROS `seq` 相对 MCU ID 的差跳变。关联依据是精确时间戳的唯一性，两个计数器的间断均保留。
- cam0 及其对应 MCU 事件的 bag 记录时间中位差是 19.34/19.59 ms。两条软件消息写入的先后不具备光学曝光的定义。
- 两窗各有 90 条 `/ssync/sync_time`，给出 MCU 同步时戳与 Linux PPS，RTK 时戳全为 0。各有 90 条 `/livox/base_info`，记录最近同步时刻、本机时间、offset 原值与模式。所有 `time_sync_type` 为 2，原消息未定义其枚举或 offset 单位，审计以原值呈现。
- 各 45 条 `/camera_agent/shot_trigger`，记有全部视角、全局快门设置、2 秒间隔。该消息 Header 使用 Linux 时间，未见与 20 Hz cam0 每帧绑定的物理边沿波形、曝光中心或时长。另存 20 Hz MCU 事件证据。
- 新增 `mcu_event_fixed` 的 **Δt=0** 对照，保持 vendor 外参与训练选出的 IMU 插值，直接以 RGB Header 查询 Livox 设备时基。角运动拟合所得是有效时差。 [MCU/PPS 实测与消息定义](evidence/capture_metadata.json) · [插值与深度对照](interpolation_comparison.md)

## 坐标、内参和偏移正号

统一用右手坐标、米与列向量，外参记为 `T_dst_from_src`。cam0 640×480 光学坐标 +X 向右、+Y 向下、+Z 向前。`calibration.yaml` 的 `fisheye_middle` 提供 Brown–Conrady 五参数，原 K 的 `(fx,fy,cx,cy)` 为 `(550.640,550.424,325.242,251.626)`。Phase II 去畸变用 OpenCV alpha=0，针孔 K 为 `(540.929,542.297,323.971,250.884)`。重新从 YAML 计算并核对两窗 `camera.json`。600 抽样 RGB 的来源序号、Header、bag 写入时间均和原始消息一致。

| 转换 | 来源与作用 |
| --- | --- |
| `t_device = t_RGB_header + Δt` | 时差正号固定。先减去本窗 Odometry 首帧整数 ns 原点再转秒。 |
| `t_point = timebase + offset_time` | 原始包 timebase 与点 offset_time，单位均为 ns。 |
| `T_B_from_L` | 固定 B 的 `T_imu_from_lidar`，R=I，t=(−0.011, −0.02329, 0.04412) m，与 YAML 条件几何一致。YAML 写 `IMU_time_offset=-0.01`，历史 B 的解析偏移为 0，禁用软件自同步和外参在线优化。源码对 IMU Header 应用 `header − time_offset_lidar_to_imu`。本轮沿用 B，YAML 的 −10 ms 未被独立确认。 |
| `T_C_from_L` | YAML `lidar_middlecamera` 解释为 `T_camera_from_lidar`。高/低窗正向时钟扫描最小角误差中位 0.464°/0.468°，反向解释为 8.734°/8.520°。原矩阵和计算所用 SO(3) 投影均保留。 |
| `T_W_from_B(t)` | Odometry `camera_init ← body`，body 是 FAST-LIO IMU，xyzw。D 直接在历史 BA 的 `camera_init` 中评分。 |
| `T_W_from_C(t) = T_W_from_B(t) · T_B_from_L · inverse(T_C_from_L)` | cam0 光学坐标转世界。Livox 点在 cam0 画面重投影取 `inverse(T_W_from_C(t_camera))`，再用无畸变 K 作齐次归一化。 |

```mermaid
flowchart LR
  L["原始 Livox 点（米）"] -->|"T_B_from_L"| B["IMU body，时刻 t_point"]
  B -->|"T_W_from_B(t_point)"| W["FAST-LIO camera_init"]
  C["cam0 光学坐标"] -->|"inverse(T_C_from_L)"| L2["刚性 LiDAR 坐标"]
  L2 -->|"T_B_from_L"| B2["IMU body，时刻 t_RGB_header + Δt"]
  B2 -->|"T_W_from_B(t_camera)"| W
  W -->|"inverse(T_W_from_C) 后用 K"| P["cam0 去畸变像素和 Z 深度"]
```

逐帧文件含两种时间策略、包夹纳秒、越界原因、最近 IMU 与 LiDAR 末点有符号差。逐包文件含两种末点定义、对应 Odometry 和各过滤分母。邻近差只用于检查覆盖。 [高窗矩阵](evidence/high_transforms.json) · [低窗矩阵](evidence/low_transforms.json) · [复跑与原始记录目录](reproduce.md)
