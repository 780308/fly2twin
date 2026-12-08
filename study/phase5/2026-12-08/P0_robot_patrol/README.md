# S20 九楼机器狗巡检

本轮在 S20 九楼实测 LiDAR 米制地图中，用 Isaac Sim 5.0.0 的 CPU PhysX 执行了 **1 条闭环、4 条改道和 1 条实测窄道**。闭环经过 5 个 waypoint，运行 46.77 秒、行进 9.188 m，结束位置距起点 0.445 mm，航向误差 0.000735 rad。6/6 次执行无碰撞。占据目标 4/4、未知目标 4/4 均被拒绝。亚毫米结果来自模拟器状态回读，场地、高度和实机定位精度需要独立测量。 [机器可读验收](acceptance.json)

## 查看结果

本轮大文件在服务器同级工作目录 `fly2twin_work/phase5_20261208/p0_patrol_01/`。在本机打开 HTML，选择用例后播放或拖动时间轴。左侧可以切换三态地图与可行中心格，右侧显示同一坐标下的 LiDAR 斜视预览与执行位置。黄色是规划参考线，绿色是 PhysX 实际状态，红色显示测试障碍和被否决的原路线。原始相机 RGB 在独立折叠区。 [离线 HTML](../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/index.html) · [巡检 MP4](../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/patrol.mp4) · [全场三态图](../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/tristate_full.png) · [闭环浏览器截图](../../../../../fly2twin_work/phase5_20261208/p0_browser_01/closed_loop.png)

检出仓库即可打开坐标审计、机器人资产审计、三态地图、路线表、仿真截图与失败测试。大量逐步记录和二进制场景保存在本机实验目录。 [场景坐标](scene_coordinate_audit.md) · [机器人资产](robot_asset_audit.md) · [地图与碰撞](map_and_collision/README.md) · [导航配置](navigation/README.md) · [巡检路线](patrol_routes/README.md) · [仿真回执](sim/README.md) · [失败测试](failure_tests/README.md) · [复现入口](reproduce.md)

| 产物 | 文件 |
| --- | --- |
| 场景、已测地面和障碍碰撞面 | [scene.usdc](../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/package/scene.usdc) · [floor_collision.ply](../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/package/floor_collision.ply) · [obstacle_collision.ply](../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/package/obstacle_collision.ply) |
| 三态证据、可通行性和完整坐标表 | [occupancy.npz](../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/package/occupancy.npz) · [traversability.npz](../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/package/traversability.npz) · [coordinates.json](../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/package/coordinates.json) · [逐时刻测量位姿](../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/package/survey_poses.csv) |
| 代理、规划参数和路径 | [navigation.json](navigation.json) · [waypoints.csv](../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/package/waypoints.csv) · [routes.json](../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/package/routes.json) |
| 实际状态逐步回读和碰撞记录 | [闭环轨迹](../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/execution/trajectory_closed_loop.csv) · [闭环逐步净距](../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/execution/clearance_closed_loop.csv) · [六次执行及碰撞回执](../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/execution/physx_execution.json) · [轨迹独立读回审计](../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/execution/collision_report.json) |
| 启动与复验 | [run.sh](run.sh) · [独立场景重开回执](../../../../../fly2twin_work/phase5_20261208/p0_reopen_01/receipt.json) · [浏览器回执](../../../../../fly2twin_work/phase5_20261208/p0_browser_01/browser_receipt.json) · [视频解码回执](../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/video_receipt.json) |

## 尺度、地图与代理

导航沿用 Phase II 的 `cal_dev_high_excitation` 同源窗口。Livox MID-360 距离与 FAST-LIO 平移以米计。已有 897 个位姿和 2,841,690 条配准 LiDAR 射线。坐标用列向量、右手系和 `T_dst_from_src`。LiDAR 用历史固定 B 的 `T_IMU_from_LiDAR`，旋转为单位矩阵，平移（−0.011、−0.02329、0.04412）m。测量时刻的 IMU 坐标由 `camera_init ← body` 位姿转换到 FAST-LIO 坐标。末 200 个 FAST-LIO 的 IMU 重力解中位向量为（6.42152、0.16365、−7.41309）m/s²，方向散布 P95 为 0.1095°。本轮重新计算后验证其在 Map 中为（约 0、约 0、−9.80901）m/s²。World 与 Map 重合。对齐重力后沿 Z 平移 1.53138 m，保留 LiDAR 拟合的斜率。拟合面法线与 IMU 向上相差 0.4807°，22914 个历史留出候选地面回波的残差 P50/P95 为 8.62/81.54 mm。 [Phase II 几何与重力来源](../../../phase2/2026-12-01/M6_navigation/M6_metric_navigation_scene.md) · [Phase III 时钟和坐标审计](../../../phase3/2026-12-05/S20_calibration/clock_and_frame_audit.md)

历史 10 cm 的 3D 栅格有 1,512,000 体素。自由、占据、未知分别为 244,958、72,047、1,194,995。Phase II 的射线阈值是占据至少 2 个包、自由至少 3 个包，另有回波前 5 cm 保护。Phase V 把各格内斜面高度极差纳入机身高度带投影，31 个投影格变化。37,800 个二维格中自由 5,159、占据 3,735、未知 28,906。膨胀后 1,837 个格可以放置代理中心。A* 复用 Phase II 四连通搜索，对线段采样核实安全边界和短接。未知跟占据一起挡规划。

机身箱体 0.32 × 0.28 × 0.42 m，箱底离拟合地面 0.10 m，保守外接足迹半径 0.21260 m，另加 0.05 m 水平安全余量。Base Link 原点位于代理中心下方的拟合地面，X 轴朝向机身前方，Y 左、Z 上。代理执行以 PhysX 的位姿回读闭环更新，30 Hz 步进，速度指令上限 0.25 m/s，转向上限 1 rad/s。姿态为平面航向，原地转向后平移。四个虚拟足端以局部（±0.11、±0.09）m 进行垂直支持探测。真实机器狗型号、关节和支撑约束尚无确认，也没有传感器闭环、步态、动态避障或实机评估。

Phase III 留出绑定未通过。服务器清点未发现可交付的同窗九楼 RGB Gaussian，取 3 张历史 cam0 照片独立显示，`T_map_from_RGB_Gaussian` 保持未知。USD 与导航的几何和颜色预览全部来自 LiDAR。 [标定结论](../../../phase3/2026-12-05/S20_calibration/recapture_protocol.md) · [运行环境和机器人盘点](environment_receipt.json)

### 可通行性数值的定义

- 重复地面支持 8,991/37,800 格。局部地面高度中值和粗糙度使用拟合面 ±8 cm 内至少 5 个回波及至少 2 包的支持，覆盖 6,863/37,800 格。粗糙度采用该格回波高度残差 P90−P10。
- 局部坡度由 3×3 邻域中至少 6 个有效高度中值拟合，覆盖 5,954/37,800 格。四邻高度差代理覆盖 4,356/37,800 格。10 cm 采样和地面带约束只支持粗地形筛查，真实台阶高度保持未知。
- 通道可用宽度给出以格中心为圆心的已证自由圆直径下界，覆盖 5,159/37,800 格。净空以机身下缘起，沿同一列到首个未知或占据体素的保守下界表示。首个限制状态另存，覆盖 5,159/37,800 格。障碍高度按可见占据体素顶面计算，低于 5 cm 的近地单元不能可靠分离，缺失编码为 NaN。 [可通行性实现](prepare.py)

## 测试与净距

| 用例 | 结果 | 轨迹采样 | 全程最小包络净距下界 |
| --- | --- | ---: | ---: |
| 闭环和复位 | 5/5 个到点，回到 W0 并复位航向 | 1,404 | 0.2593 m |
| 改道 1 | 原线路违反规划安全边界，执行绕行 | 615 | 0.0511 m |
| 改道 2 | 原线路扫掠命中人工挡块，执行绕行 | 382 | 0.0525 m |
| 改道 3 | 原线路扫掠命中人工挡块，执行绕行 | 302 | 0.0737 m |
| 改道 4 | 原线路违反规划安全边界，执行绕行 | 717 | 0.0525 m |
| 实测窄道 | 原 Proxy 执行通过。半径 0.42 m 对照两端均可放置，中间不可达 | 361 | 0.0666 m |
| 局部封路与死胡同 | 人工挡板封闭后起侧剩 83 个连通中心格，两端单独可放置，全局拒绝。强制扫掠命中挡板 | 1/1 场景 | 不适用 |
| 实测占据目标 | 4/4 拒绝 | 4 个 | 不适用 |
| 实测未知目标 | 4/4 拒绝 | 4 个 | 不适用 |

总计 **0/3,781** 个机身重叠采样和 **0/3,401** 次连续平移扫掠触及 scene collider。四足虚拟地面探针 **15,124/15,124** 次命中拟合地面。四条改道在任务启动前把独立人工挡块写入各自的三态投影层，比较原计划和替代方案，替代方案进入实际 PhysX 控制循环；没有在线感知障碍。净距下界对整段相邻状态区间计算，从机身外接圆到机身高程带投影上的占据或未知格；占据单独的下界在各路线报告中另列。0.05 m 安全膨胀对该下界只比较一次。越接近下限，地图分辨率、测距和标定误差的影响越重要，当前数值适合作为仿真门槛。 [规划和结果](acceptance.json) · [连续净距审计](audit.py)

## 复现

从该工作树根目录执行以下命令。脚本使用现有 CPU Python、FFmpeg 与本地 Isaac 5.0.0 容器，运行目录必须新建。可用 `PATROL_SOURCE`、`PATROL_PYTHON`、`PATROL_FFMPEG` 和 `PATROL_ISAAC_IMAGE` 指定已存在的等价路径。CPU 进程在 Docker runc、网络关闭、NVIDIA 设备隐藏的环境里执行。两个早期 API 失败及修正在盘点回执中保留。 [启动脚本](run.sh) · [环境回执](environment_receipt.json)

```bash
phase5_work=../fly2twin_work/phase5_20261208
p0_code=study/phase5/2026-12-08/P0_robot_patrol
"$p0_code/run.sh" "$phase5_work/p0_patrol_repeat"
"$p0_code/run.sh" replay "$phase5_work/p0_patrol_repeat/package" "$phase5_work/p0_patrol_reopen"
../fly2twin_work/environment/native/bin/node "$p0_code/verify_view.cjs" \
  "$phase5_work/p0_patrol_repeat" ../fly2twin_work/progress/.browser "$phase5_work/p0_patrol_browser"
```

新进程把导出的 6 文件子集单独挂载，历史 USD 和历史实验目录均不挂载，场景读回得到 139,710 个 LiDAR 显示点、42,848 个地面三角面、240,036 个障碍三角面。两项碰撞网格的顶点最大读回偏移均为 0 m，重复执行的 6/6 个轨迹 CSV 的 SHA-256 与首次运行完全相同。本地 Chromium 离线打开页面，验证了 15 个用例、滑块、播放、地图切换和三张 RGB，期间外部请求及脚本错误均为零。MP4 为 1,280 × 720、20 fps、673 帧、33.65 秒，FFmpeg 完整解码，Chromium 实际播放。 [回执与哈希](acceptance.json)
