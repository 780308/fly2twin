# 从 S20 九楼的一块地面到机器人的第一段直行

打开本工程后，底盘起点的地图坐标是 (4.89, −7.51) m，第一段直线的末端是 (6.01, −7.51) m。下面跟踪这 1.12 m 从原始回波、地面碰撞、轮速命令直到求解器读回的过程。上游相机、LiDAR 点时与重建的完整背景沿用 Phase VI 主教程。[Phase VI 主教程](../../../phase6/2026-12-08/P4_teaching/FLY2TWIN_PIPELINE_MASTER_TUTORIAL.md) · [打开本轮场景](../P0_s20_scene/scene_validation.md)

### 一次 LiDAR 回波如何支撑一块地板

扫描时，`read_recording.py` 用 LiDAR 点时关联 FAST-LIO 位姿，先按固定外参变到 IMU，再旋转到重力对齐的 level 系，得到 `rays.npz` 里的射线起点和终点。2,841,690 条配准射线在进入 Map 时再沿 Z 平移 +1.5313849354 m。每个端点说明光束碰到了物体，沿途经足够多包实测穿过的区间提供自由空间证据。缺少这两种证据的位置保留 Unknown。[按点时配准](../../../phase2/2026-12-01/M6_navigation/read_recording.py) · [矩阵与单位](../P0_s20_scene/coordinates.md)

`build_occupancy.run` 在 0.10 m 三维格上累计不同包的命中与穿过票数，随后用 `boundary_mesh` 提取障碍体素的外表面。地面另按拟合面和重复回波支持构建，覆盖 8,991 个 XY 格。输出 `floor_v, floor_f, obstacle_v, obstacle_f` 分别是顶点和三角索引。第一段两端从实际支撑三角面读得 z=−0.059891 和 −0.068735 m，直行时有约 8.84 mm 高差；遇到支撑缺口，`prepare_s20` 的地面求交会报错。[体素与网格生成](../../../phase2/2026-12-01/M6_navigation/build_occupancy.py) · [地面求交](../../../../scripts/phase7/prepare_s20.py)

### 为什么同一场景需要两份几何

3DGS 高斯由中心、尺度、方向、透明度和外观参数决定，按相机视线做投影与透明度合成。车轮接地需要定义可求交的边界、表面法线和接触材质。九楼以实测 LiDAR 三角面提供这些数据；RGB 与 LiDAR 的时空标定尚待验收。视觉层用显示用的地面、障碍与 139,710 个回波点，可以隐藏屋顶以看清底盘。显示面上的颜色只影响相机画面。[输入资产表](../P0_s20_scene/historical_assets.json) · [视觉层与相机代码](../../../../scripts/phase7/build_scene.py)

历史场景创建静态地面和障碍 Mesh 时写入点和三角面，应用 `UsdPhysics.CollisionAPI` 和 `MeshCollisionAPI`；两者的世界位置在物理步之间固定。P0 的 `build_scene.run` 把 `phase6_measured_scene.usdc` 作为子层，保留原有碰撞面，另在 `/World/Visual` 中构建显示几何。根层设每单位 1 m、Z-up，Map 到 World 是单位矩阵。重力向量由 FAST-LIO 的 IMU 状态得到，PhysX 使用约 (0, 0, −9.809) m/s²。在 Stage 树打开或关闭 SurveyPoints，可以观察到同一碰撞层上的不同外观。[碰撞资产创建](../../../phase2/2026-12-01/M6_navigation/isaac_navigation.py) · [USD 场景组装](../../../../scripts/phase7/build_scene.py)

### 两个驱动关节如何移动车身

`robot.write_model` 把车身、左右驱动轮和后支撑写为四个动态刚体。`rigid` 为每一体写入质量、重心、主惯量和惯性轴，启用重力与动态求解。左右轮心分别在底盘中心两侧 0.080 m，半径 0.033 m。`attach` 把两个 Revolute Joint 的 body0 接到底盘、body1 接到对应轮子，规定两边沿局部 +Y 旋转。Drive 施加与轮速误差有关的力矩，受 0.07 N·m 上限约束。后支撑是被动球形关节。[刚体、关节、Drive 的创建](../../../../scripts/phase6/dynamics/robot.py) · [参数来源](../../../phase6/2026-12-08/P0_robot_model/license_and_source.md)

在每个 1/120 s 物理步，`Controller.drive` 根据实际位置、角度与当前航点计算线速度和角速度。线速度受剩余距离和朝向误差约束，朝向偏差增大时会减速。`Controller.turn` 在换段时转向；位置容差为 0.025 m，速度降至 0.02 m/s 以内才确认到点。`issue` 再限制加速度，把车身命令换成两轮角速度。轮距为 b，轮半径为 r，左轮目标为 (v − ωb/2)/r，右轮为 (v + ωb/2)/r。[控制器](../../../../scripts/phase6/dynamics/controller.py) · [参数与限幅](../../../../scripts/phase6/dynamics/controls.json)

`set_dof_velocity_targets` 把两轮目标交给 PhysX。求解器用重力、质量、关节约束、轮胎和地板间摩擦以及接触冲量更新状态。地面静/动摩擦系数为 0.85/0.70，轮胎为 1.10/0.90，均为仿真取值。`simulate → fetch_results` 后从底盘张量读位置、四元数和速度，从 articulation 张量读左右轮速。CSV 中的 `cmd_v_m_s`、`left_target_rad_s` 为命令，`speed_m_s`、`left_wheel_rad_s`、`x_m` 为读回值。接触回调另给出触点、两物体、法线和冲量；冲量法向分量除以步长可得到该步地面法向力。[物理主循环和状态读回](../../../../scripts/phase6/dynamics/runner.py) · [接触分类与 CSV 列](../../../../scripts/phase6/dynamics/telemetry.py)

在本轮独立进程 `independent_patrol_001/reference_closed_loop` 中找第 204 步（1.700 s）。机器人在 (5.04960, −7.51005) m，控制器命令 0.20000 m/s，左右目标分别为 6.05799 和 6.06322 rad/s，求解器读回 6.08261 和 6.07995 rad/s。机身实际平面速度为 0.20093 m/s，地面法向力合计 9.83287 N。该读数可在原始日志重查；在同一张表中找 `phase=turn` 的时段，就能看到左右轮为转向接受不同命令。[本轮独立闭环结果](../P1_robot_patrol/metrics/reference_closed_loop.csv)

### 一条射线如何改变行驶路线

在 `patrol.prepare` 生成的 `dynamic_obstacle` 用例中，传感器相对基座前移 0.065 m、上移 0.085 m。运行时每秒扫描 10 次，61 条射线覆盖前方 −60° 到 +60°，测距上限 0.90 m。初始两点路线从 (4.89, −7.51) 到 (6.01, −7.51) m。机器人已前进 0.04626 m 时脚本加入一个 8 × 10 × 15 cm 的测试块；加入前地图、Stage 和物理射线都经过检查。之后的感知判定使用实际返回距离与已知 Free 的差异，要求至少两束支持，定位来自仿真真值。[传感器和初始计划](../P1_robot_patrol/experiment.json) · [在线扫描与规划](../../../../scripts/phase6/scenes/live_sensor.py)

第 168 个物理步有五束触发，最近返回 0.52284 m，控制器立即把左右轮目标设为零。第 177 步机身速度首次低于 0.02 m/s；持续静置确认在第 236 步完成。此时用实测命中及邻域更新地图，12 格从 Free 变为 Occupied。重规划的六个航点含当前位姿和原目标，下一步先转向，至第 426 步重新给出前进命令。可对照无障碍组的地图和事件，核对变化来自本次观测。[实际逐事件时间线](../P1_robot_patrol/metrics/dynamic_events.json) · [动态场景、刹车与控制器入口](../../../../scripts/phase7/patrol/patrol.py)

计划航点和实际位置都使用 Map 米制 XY。`PatrolRun.frame` 从已完成的 PhysX 步取得状态，视口代码将当前计划与累计实走折线投影到显示层，在同一 Stage 上移动跟随相机并捕获画面。接触判定可查同 tick 的接触 CSV。验收再把每个实测 XY 放到三态地图上，计算距所有非 Free 方格边缘和地图外界的距离，扣除 0.134 m 全朝向整车包络，对相邻两样本间的位移留出余量。由此可以看出机器人转向时距离边界还剩多少。[逐步采集与相机](../../../../scripts/phase7/video/viewport.py) · [独立扫掠实现](../../../../scripts/phase7/review/trajectory.py) · [运行录像的方法](../P2_video/reproduce.md)

### 请亲自改变一次速度，再解释变化

练习状态为 **pending，待学员实际操作**。在以下私有配置的 `cases` 数组中找到 `"id": "closed_loop"` 的对象，添加 `"max_speed_m_s": 0.16` 数值字段后保存。也可自选一个介于 0 和原上限 0.20 m/s 之间的较低值。

```bash
cd /home/dongxianghong/projects/fly2twin_phase7_20261210
r=../fly2twin_work/phase7_20261210
exercise=$(mktemp -d "$r/student_XXXXXXXX")
cp study/phase7/2026-12-10/P1_robot_patrol/experiment.json "$exercise/my_plan.json"
nano "$exercise/my_plan.json"
scripts/phase7/patrol/run.sh "$r/p0_s20_001" "$exercise/my_plan.json" "$exercise/my_run" closed_loop
```

打开 `my_run/closed_loop/metrics.json`，读出 `effective_controller.max_speed_m_s` 及 `native_metrics` 中的 `duration_s`、`max_speed_m_s`、`path_length_m`、`end_error_m`、`collision_events_n`。与基准的 29.583 s、0.20116 m/s、3.44572 m、12.781 mm、0 次对比。请把自己设置的上限、实际运行目录、读数及对用时和路径变化的解释交回。轮速命令受到力矩限制，车身速度是物理读回量，二者在加减速时可以有差异。维护者已运行同一入口检查练习可执行，学员记录由本人填写。[基准原始指标](../P1_robot_patrol/metrics/reference_closed_loop.csv) · [维护者对照读数](speed_example.csv)
