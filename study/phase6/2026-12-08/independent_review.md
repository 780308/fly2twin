# Phase VI 独立复核

我在新的 CPU PhysX 进程重开平地矩形、S20 九楼闭环和 TUM Freiburg1 Room 闭环，重新读取三套 USD、模型、地图、120 Hz 轨迹与接触 CSV。三条轨迹和三份接触 CSV 的 SHA-256 均与原跑相同，6/6。复核仅在 `review_independent_01` 写新文件。场景原始数据、实验包和提交均按只读打开。

## 动力学和跨场景

Phase VI 从签收过的 Phase V `1f53257` 分支建立，冻结条件 `ed76dcf` 记录于 15:06:06，正式平地启动记录为 15:06:44（上海时间）。本地冻结的 Burger URDF、Apache-2.0 文本 SHA 与模型来源清单一致。公开机型参数提供质量与惯量来源，轮胎和支撑接触属于本轮仿真建模，现场采集机器型号未知。

| 用例 | 复核结果 | 分母与界限 |
| --- | --- | --- |
| 平地核心 | 24/24 通过。下落 119.32 mm，末段地面法向力中位 9.82 N。直行实际 1.98563 m，终点误差 14.62 mm。正负 90° 的朝向误差 0.801° 和 1.209°。矩形闭环误差 17.91 mm | 2 m、两向 90°、矩形各 5/5。另有下落、两次停车和一次有意撞墙后停车 |
| 平地补充制动 | 0.10、0.20 m/s 各 5/5。净停距 2.152 / 4.784 mm，低于 0.02 m/s 持续 0.975 / 0.942 s | 每次 499 个状态，撞墙阳性独立统计 |
| S20 九楼 L1 | 5/5。闭环行程 3.44572 m，RMSE 9.383 mm，终点误差 12.781 mm。含试验挡块的所有实轨最紧净距 0.130827 m | 0/10,558 状态出现非地面碰撞。闭环 RMSE 分母 3,352，去掉外接半径 0.134 m 后，要求净距 ≥0.120711 m |
| TUM 局部 L1 | 4/4 安全路径，另 1/1 接触停车阳性。闭环行程 0.49460 m，RMSE 10.592 mm，终点误差 17.419 mm。四个途经点最大误差 15.137 mm，小于本环 40 mm 门槛。含挡块的所有实轨最紧净距 0.134354 m | 安全路线 0/3,494 状态出现非地面碰撞，阳性 2/384 状态接触一个实验挡块。闭环 RMSE 分母 1,572，轨迹覆盖 0.14 × 0.12 m 局部矩形 |

两景保存的 USD 相对历史碰撞网格逐顶点、逐面索引、世界变换一致，最大位置变化 0 m。三个交付包的机器人 USD SHA-256 同为 `929e0180f277ca0950b03cad22796fbb888065157166cf93825e5430b1f732bc`。模型共四个动态刚体，质量 1.001733 kg，两只轮子有力驱动，后支撑为被动球形关节。仿真使用 120 Hz、TGS 与各场景实测重力。TUM 的向量约为 (0.04699, 0.23963, −9.75574) m/s²，距世界 −Z 1.43°。两景 USD 都以米为单位、Z 向上。地面材质静、动系数为 0.85、0.70，属于仿真假设。实测网格存在非流形边，运行时 PhysX 输出大量三角形内部面索引材料查询警告。现有证据覆盖这些路线和接触响应，微地形与实机摩擦仍待验证。 [USD 重开回执](review/stage_readback.json) · [平地逐行复算](review/p0_matrix_02_dynamics_readback.json) · [制动补测](review/p0_braking_01_dynamics_readback.json) · [九楼逐行复算](review/p1_exec_01_dynamics_readback.json) · [TUM 逐行复算](review/p2_exec_01_dynamics_readback.json)

两景各七个已登记历史文件的 SHA-256 全部匹配。S20 旧三维 1,512,000 体素中 244,958 Free、72,047 Occupied、1,194,995 Unknown。Phase VI 二维格为九楼 3,877 Free、4,094 Occupied、29,829 Unknown，TUM 380 Free、1,077 Occupied、4,943 Unknown，均为 10 cm XY 分辨率。历史 Unknown 和 Occupied 转为 Free 为 0 格。独立用解析线段与矩形距离复算计划边与逐帧实轨，绕置入挡块时按已知障碍和格网求较紧者。九楼五条和 TUM 四条安全路线均在通过完整扫掠的局部连通区域运行。公制 TUM 归档另重算 SHA-256，与 Phase II 指纹一致。 [几何复算](review/geometry_readback.json) · [TUM 原归档指纹](../../../../fly2twin_work/phase2_20261201/m6_public_rgbd_01/archive.sha256)

独立进程复跑平地 `rectangle_r03`、九楼 `closed_loop`、TUM `closed_loop` 均通过。两景闭环复跑分别为 3,551、1,771 个状态。复验记录包含源内模型、配置、场景和 CSV 指纹。 [平地复跑](review/flat_reopened.json) · [九楼复跑](review/s20_reopened.json) · [TUM 复跑](review/tum_reopened.json)

## 九楼的运行保护与车载射线

用原地面拟合坡面对 1.12 m 同路往返复算，下降、上升约 8.84 mm，两向均过线，0/1,904 状态有非地面碰撞。该小坡度测试保留真实扫描支撑域，尚需独立场地和测量检验可通阶梯高度。 [坡度逐行复算](review/p1_grade_exec_01_dynamics_readback.json)

故意跳过路径规划发出朝 Unknown、Occupied 目标的命令。两条均恰触发一次 `virtual_unknown_guard`，没有撞击。继续到目标的原任务按预期失败。净位移为 5.321、5.332 mm，终端速度为 0.000669、0.000912 m/s。实轨最紧净距为 0.178931、0.179057 m，均大于预设门槛。 [接触与连续净距复算](review/p1_guard_exec_01_dynamics_readback.json)

独立核对 210 扫描、12,810 束射线的时间和坐标。首次检出在 tick 168，1.4 s 的五束实际命中原代价图中没有的箱体。停车后 tick 236 重规划，净停距 5.524 mm。两格实测命中加邻接缓冲使原有 12 个 Free 格失效。重规划后实轨含挡块最紧净距 0.134665 m，终点误差 14.01 mm，非地面碰撞为 0。这项复核支持一个受控障碍下的 L2 演示，车身定位取模拟器真值。 [L2 独立回执](review/live_sensor_readback.json)

## 教学和 outdoor1

Windsor 原 MP4 的 PTS 9216 直接解码得 RGB (194, 110, 104)。从冻结深度、相机矩阵与融合缓存复算出 7/8 邻视角支持、25 个同体素像素、点云行 121912 与初始化高斯行 5647。尺度值为 SfM 工作单位。九楼直接读取原 ROS 包和 FAST-LIO 里程计插值，独立重得 64 个历史 Free 票与首个阻挡体素 [96, 53, 3]。原始端点体素的 Occupied 与本轮近地分层的 Free 列体现高度投影的区别。射线在新闭环第一条腿的包络边缘提供测量依据，实际路线由全部多包证据共同确定。三项学员实操保持 pending。 [教学真值读回](review/teaching_readback.json)

Outdoor1 独立重读三个 CAL_BUILD 窗的五路消息与 JPEG。中目三窗为 2,273 / 2,244 / 2,255 帧，邻接重复 Header 为 5 / 7 / 5，分辨率 640 × 480。左右目各窗各 240 帧，为 3504 × 4672。三窗各有 1200 条 LiDAR，IMU 为 23,999 / 24,000 / 24,000 条。现有审计支持按视觉资产使用 outdoor1。米制导航还需要独立尺度、跨传感器时空配准及通行留出复验。 [原包与时间戳读回](review/outdoor1_readback.json)

## 用户可亲手检查

1. 在浏览器打开平地的[矩形与制动回放](../../../../fly2twin_work/phase6_20261208/p0_view_02/index.html)，切到 `rectangle_r01`，拖到 25.8 s 比对青色实轨和黄色计划。在三维视图按住拖动或滚轮缩放。
2. 在[九楼回放](../../../../fly2twin_work/phase6_20261208/p1_view_02/index.html)和 [TUM 回放](../../../../fly2twin_work/phase6_20261208/p2_view_02/index.html)切换闭环、紧通带与预置障碍绕行。点击页底的轨迹 CSV、验收 JSON 或场景 USD 查看回读。打开 TUM 接触停车阳性可看到与成功路径分开记录的挡块接触。
3. 在[车载射线回放](../../../../fly2twin_work/phase6_20261208/p1_l2_view_02/index.html)把滑块先拖到 1.4 s 再到 2.0 s 以后。后者显示紫色改道与新增阻塞格。四份页面已离线浏览器验证，0 页面错误及外部请求。对应四份视频全解码 417、530、196、126 帧。 [浏览器回执](review/browser_readback.json)
4. 独立校验三条轨迹和三份接触日志。可在服务器 fly2twin_work/phase6_20261208/review_independent_01 执行 `sha256sum ../p0_matrix_02/{trajectory,contacts}_rectangle_r03.csv flat_reopen/{trajectory,contacts}_rectangle_r03.csv ../p1_exec_01/{trajectory,contacts}_closed_loop.csv s20_reopen/{trajectory,contacts}_closed_loop.csv ../p2_exec_01/{trajectory,contacts}_closed_loop.csv tum_reopen/{trajectory,contacts}_closed_loop.csv`，六个原件各自与复跑文件匹配。
