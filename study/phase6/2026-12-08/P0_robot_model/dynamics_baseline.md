# 平地动力学基线

Isaac Sim 5.0.0 CPU PhysX 执行 **24/24** 项平地测试。直行、左转、右转与矩形均为每组五次从同一初始状态独立求解，结果各 **5/5**。另一容器仅挂载导出的平地场景、机器人和配置，矩形重跑的轨迹与原始接触 CSV 均完全一致。 [逐次指标](dynamics_metrics.csv) · [独立重开匹配回执](independent_match.json)

| 用例 | 成功数 | 物理时间 | 状态回读 |
| --- | ---: | ---: | --- |
| 重力跌落至静止 | 1/1 | 3.000 s | 初次读回后累计下降 119.32 mm。末 0.5 s 位移范围 0.105 mm，地面法向支持力均值 9.85 N |
| 直行 2 m | 5/5 | 12.333 s | 实测路程 1.986 m，终位偏差 14.62 mm，横向 RMSE 0.55 mm |
| 左转 90° | 5/5 | 3.617 s | 终航向误差 0.0140 rad，中心终位偏移 0.890 mm |
| 右转 90° | 5/5 | 3.625 s | 终航向误差 0.0211 rad，中心终位偏移 1.707 mm |
| 1.2 × 0.8 m 矩形 | 5/5 | 32.267 s | 4/4 段到点，实测路径 3.960 m，跟踪 RMSE 8.91 mm，末位置 17.91 mm、末航向 0.0187 rad |
| 0.10 m/s 制动 | 1/1 | 4.150 s | 制动前实测 0.09963 m/s，零轮速指令到停车的净位移 2.15 mm，低于 0.02 m/s 持续 0.975 s |
| 0.20 m/s 制动 | 1/1 | 4.150 s | 制动前实测 0.19954 m/s，零轮速指令到停车的净位移 4.78 mm，低于 0.02 m/s 持续 0.942 s |
| 0.10 m/s 预期轻碰后制动 | 1/1 | 6.142 s | 前部接触独立测试墙，2/738 个采样有正接触，合计 1 个连续事件，冲量折算峰值约 15.57 N，制动尾段停稳 |

仿真先导出再重开场景，所有用例采用 120 Hz 物理步进。控制只写两个轮关节的速度目标。底盘位姿、速度、轮角和轮速来自 PhysX Tensor 查询。接触 CSV 来自 PhysX 接触报告，含碰撞体路径、接触点、法向、冲量和分离量。每个样本按接触法向投影的绝对冲量除以 1/120 s 后汇总。矩形峰值投影关节力矩 0.0397 N·m。速度误差乘已设阻尼、再按最大驱动力矩截断所得的驱动估计最高为 0.070 N·m。驱动机械能代理采用每步两轮估计驱动力矩与转速乘积的绝对值积分。 [控制器](../../../../scripts/phase6/dynamics/controller.py) · [物理执行](../../../../scripts/phase6/dynamics/runner.py) · [采样与指标](../../../../scripts/phase6/dynamics/telemetry.py)

矩形 RMSE 覆盖逐段行驶和转弯时距当前参考线段的水平距离。轮里程计仅从实测轮速积分。直行末与真值相差 4.37 mm，矩形末相差 198.67 mm，矩形里程计 RMSE 122.11 mm。矩形的轮端滑移代理绝对值 P95 为 0.635。误差在含多次原地转向的用例显著积累。该代理比较轮面速度与车身前向速度加转角速度后的轮位投影，转向时可大于 1。停稳、碰撞事件和支持采样各自保存分母。

另一批制动复验两种目标速度各重复 5 次，合计 **10/10** 通过，所有运行均零碰撞。每组重置初值，净制动距离与正式矩阵的对应记录相同。 [复验指标](braking_repeats_metrics.csv) · [逐次停车速度、距离与停稳时间](../../../../../fly2twin_work/phase6_20261208/p0_braking_01/physx_execution.json)

## 打开与复验

从工作树根目录执行。运行目录必须新建。CPU 环境沿用本机镜像 `isaac-sim-5.0.0-turbovnc:local`，标识 `sha256:09619306e2f2ac8ab7f8ee9ebd2e4182e7cbf122148f706e9e8aa5caa3980da9`。容器使用 runc、无网络及无 NVIDIA 设备。读取显存是启动环境盘点。各次实验和轨迹都在本机同级工作目录。 [正式日志](../../../../../fly2twin_work/phase6_20261208/p0_matrix_02/kit.log) · [正式回执](../../../../../fly2twin_work/phase6_20261208/p0_matrix_02/physx_execution.json) · [平地场景](../../../../../fly2twin_work/phase6_20261208/p0_matrix_02/flat_ground_scene.usdc)

```bash
path_phase6=../fly2twin_work/phase6_20261208
scripts/phase6/dynamics/run.sh flat "$path_phase6/p0_new"
DYNAMICS_CASE=rectangle_r01 scripts/phase6/dynamics/run.sh \
  replay "$path_phase6/p0_new_reopen" "$path_phase6/p0_new/replay.json"
python3 -B scripts/phase6/dynamics/verify_replay.py \
  "$path_phase6/p0_new" "$path_phase6/p0_new_reopen"
scripts/phase6/dynamics/run.sh scene "$path_phase6/p0_new_braking" \
  scripts/phase6/dynamics/flat_braking.json
```

先打开矩形轨迹和同名接触日志，用 `tick` 对照转角、暂停和连续转弯处的误差。碰撞用例从 `wall_contact` 的 `first_contact_tick` 追踪到 `contacts_wall_contact.csv`。平地通过后，用相同机器人和控制配置启动 S20 九楼与 TUM Freiburg1 Room。 [矩形轨迹](../../../../../fly2twin_work/phase6_20261208/p0_matrix_02/trajectory_rectangle_r01.csv) · [矩形接触](../../../../../fly2twin_work/phase6_20261208/p0_matrix_02/contacts_rectangle_r01.csv) · [墙体接触](../../../../../fly2twin_work/phase6_20261208/p0_matrix_02/contacts_wall_contact.csv)

## 调试记录

第一次使用 USD 直接打开模型时，Tensor 后端要求在 Kit USD context 中提供活动场景。调整为通过该 context 打开后，跌落实测通过。下一次试行中复用同一个 Stage 导致上次物理状态残留。实现改为每个用例重新打开导出场景、在新的 Session 设定初值、结束后显式重置并关闭。正式矩阵所有结果均来自此次修正后的运行。Kit 在 CPU 镜像检测到 CUDA 库但缺少可用 CUDA 设备时写入驱动提示。Tensor 视图和场景读回均证实 CPU 模拟。 [启动失败日志](../../../../../fly2twin_work/phase6_20261208/p0_debug_01/kit.log) · [状态残留诊断](../../../../../fly2twin_work/phase6_20261208/p0_matrix_01/kit.log)

正式平地的离线页面可在 24 次执行中选择；视频覆盖各类用例的代表重复。完整 24 项已用同一批控制参数在新进程重开。[平地交互](../../../../../fly2twin_work/phase6_20261208/p0_view_02/index.html) · [平地视频](../../../../../fly2twin_work/phase6_20261208/p0_view_02/patrol_demo.mp4) · [完整重开哈希](full_replay.json)
