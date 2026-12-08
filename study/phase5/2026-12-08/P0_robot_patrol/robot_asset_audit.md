# 机器人资产与仿真工具审计

用户机器狗型号未知。服务器发现 VR-Robo 的 Go2 配置，其 USD 指向远端 Isaac Nucleus，缺少该配置与用户设备的一致性依据。本轮使用自建、显式标记为 `provisional` 的刚体 Proxy。 [运行配置快照](navigation/run_config.json) · [环境盘点](environment_receipt.json)

| 项目 | 本轮取值 |
| --- | --- |
| 机身碰撞箱 | 0.32 × 0.28 × 0.42 m，箱底高于拟合地面 0.10 m |
| 足迹与余量 | 外接圆半径 0.21260 m，水平安全余量 0.05 m |
| 足端位置 | Base Link 下方地面对应的四个虚拟探点 (±0.11, ±0.09) m |
| 控制 | 30 Hz 位姿反馈，平移指令上限 0.25 m/s，转向指令上限 1 rad/s |
| 碰撞与传感器 | 机身由 USD 盒体建模。虚拟足端做地面射线探测。关节限制、真实足端几何和代理机载传感器未配置 |

Isaac Sim 5.0.0 + CPU PhysX 提供 USD 重开、刚体运动学目标、状态回读和几何扫掠。主机有隔离的 ROS Noetic 环境，Isaac 镜像内有 ROS 2 桥接扩展。未发现已可用于本场景的 Nav2、Gazebo/Ignition、Webots 或 Open3D 入口。规划复用 Phase II 四连通 A*。 [仿真回执](sim/README.md)

验收覆盖位姿反馈巡检、机身几何碰撞与拟合地面支持。四足动力学、实机足端接触、传感器在线闭环和现场定位精度仍未验证。
