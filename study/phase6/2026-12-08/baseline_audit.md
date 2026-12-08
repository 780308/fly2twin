# 输入、分支与机器审计

2026-12-08 在上海时间核对了根目录配置、README、Phase V 最终报告、决策与独立签收，九楼资产及 outdoor1 A2、教学索引，以及 Phase II TUM 和 Phase III 标定报告。主工作区位于 weekly/2026-11-29，五项用户未跟踪资料保留。执行了 git fetch --all --tags，并通过独立 SSH 读取远端 heads。Phase V 比 main 新，Phase VI 以 Phase V 完整 HEAD 单独建立工作树。

| 初始远端 ref | SHA |
|---|---|
| main | 4466a0255ed2ba3484ced01814605ab62a5d8757 |
| research/phase5-data-coverage-robot-patrol-2026-12-08 | 1f532573a5f9e715f11f3945fc2ce9579604dee4 |
| weekly/2026-11-29 | 69a38c381083ea61867e6cf852be31ff2521485a |
| gh-pages | 7c57ca5fe5cbe613f5d2cc654bba6f8af70b515d |

本轮工作树为同级 fly2twin_phase6_20261208，重件根目录为 fly2twin_work/phase6_20261208。Isaac 5.0.0-rc.45+release.23960.184afb15.gl，镜像 isaac-sim-5.0.0-turbovnc:local，ID 09619306e2f2。历史 Isaac 6 镜像 68735a60b6c1 仍在。主机 RTX PRO 6000 Blackwell，驱动 580.142，初检 97,887 MiB 中空闲 28,183 MiB。主机可用内存 75 GiB、磁盘空余 131 GiB。CPU PhysX 通过隔离 Kit 容器使用。GPU PhysX 的库可见，本实验实际采用 CPU。环境没有安装新的大型机器人框架。

| 实验输入 | 上游依据 | 本轮处理 |
|---|---|---|
| 九楼高激励米制扫描 | 897 个 FAST-LIO 位姿，2,841,690 条点时刻射线，0.1 m 三态、碰撞网格、Phase V USD | 逐文件复算指纹，对地板以上低层重新计算射线证据，保留已有测量地面、障碍与重力。历史六条运动学成功路径逐条审计。 |
| TUM Freiburg1 Room | Kinect 原档 SHA 5ace47a1d2e53696bc939a84999293a04a7226958e848a609666691fd3cc38da；453 张配对，362 训练、91 留出，3,374,777 条训练射线，动捕尺度 | 复用扫描 USD 和占据，核对 visual/collision 不同角色；历史 29 条几何通过的路径单独检查。 |
| outdoor1 | RGB+PGSR、A0/S80 与 A2 证据；原始 bag 和独立里程计资产 | 查传感器、时钟、标定和米制绑定，沿用 A0 |
| 视觉教学 | Truck D/G0，Windsor 真实像素，S20 两条数据链 | 重开样本与源码调用链 |
| 动态底盘 | ROBOTIS TurtleBot3 Burger URDF，Apache-2.0，源 SHA bc453d08d6a3f2da1530201a15807edafffa5158c291dc40f5edb19ae35ca603 | 保留源参数，单列派生接触、驱动与支撑 |

动力学对比采用米制 LiDAR 或 RGB-D 地面。九楼 RGB 外参的高、低激励留出深度中位误差分别为 21.61、16.23 cm；Windsor 的公制尺度未经独立确认。[Phase III 原报告](../../phase3/2026-12-05/final_report.md) · [Phase V 最终报告](../../phase5/2026-12-08/final_report.md) · [TUM 场景原报告](../../phase2/2026-12-01/M6_navigation/tum_metric_scene.md) · [九楼本轮输入哈希](P1_s20_floor9/planning_receipt.json) · [TUM 本轮输入哈希](P2_tum_public/planning_receipt.json)
