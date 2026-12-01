# ROS Noetic 构建与 S20 真实窗口回放

运行 `m8_ros_02` 使用隔离 catkin 工作区，`m8_bag_01` 从原始 RGB 包和同段 FAST-LIO 输出读取消息。原始包 SHA 以 `92378984` 开头，里程计包以 `d4557c87` 开头。完整指纹、时钟分母、插值位姿与窗口成员在 [回放记录](../../../../../fly2twin_work/phase2_20261201/m8_bag_01/replay.json)。

| 输入或观察 | 实测值 |
|---|---:|
| 压缩 RGB 消息 | 1,799 |
| FAST-LIO /Odometry | 897 |
| 能在里程计支持区间内插值的 RGB | 1,791 |
| 插值括号宽度 P50 / P95 / 最大 | 99.95 / 100.44 / 101.73 ms |
| 用于验证滚动窗口的真实帧 | 110 |
| 机载 40 帧共享 5 帧 | 3 窗，120 图次 |
| 离线首窗 40、新增 30、共享 10 | 4 窗，150 图次 |
| Truck 首窗 16、新增 12、共享 4 | 9 窗，142 图次 |

机载采集层保存带时间戳的图像、标定、机体位姿及 TF；窗口冻结成员和参数后排队交给重建工作进程。正常 STOP 允许队列排空。队列占满使采集端暂停，因此队列语义和每窗推理速度共同决定覆盖。相机中心与朝向来自里程计插值及设备自己的外参。对图像时刻 t，若里程计时间为 a ≤ t ≤ b，位置按 (t−a)/(b−a) 线性插值，姿态使用四元数最短弧 SLERP。等待位姿的延迟、相机曝光与设备时间偏差、外参误差均可能产生可见错位。

本次对每一条压缩消息计算 SHA，以消息头的设备时钟查询里程计，记录 bag 写入时间作对照；8 张图位于插值区间之外。用原生 interpolate_payload、FramePool 和 ContinuousSession 的新增帧计数重建窗口成员，并与离线 plan_windows 逐帧比较。110 帧从可插值序列等距选择。这里只重放成员和位姿，未在飞行器上启动在线采集或重建工作进程。每条插值的分数与筛除原因见 [brackets.csv](../../../../../fly2twin_work/phase2_20261201/m8_bag_01/brackets.csv)，完整调用见 [replay_bag.py](replay_bag.py)。

上游机载基线用 VGGT-Omega，每窗给出局部几何与置信度，G4 利用外部位姿放置窗口；逐帧尺度和多视图融合使用共享数值核心。离线先冻结完整数据、相机及留出列表，然后可批量解对数尺度和回访。ROS 的原生后端需要获得 Omega 权重授权。此次 Noetic 测试与 bag 回放覆盖 CPU 接口，未测 Omega 推理、NX 实机吞吐或飞控。S380 相机静态 TF 的标定不能移植到自采 S20。机载设备参数以 [外参记录](../../../../ROS_Compatibility_layer/docs/CAMERA_EXTRINSIC.md) 和 [NX bringup](../../../../ROS_Compatibility_layer/src/drone3d_reconstruction_core/docs/NX_BRINGUP.md) 为准。

构建源为提交 2e81a5a 的完整归档，归档内 catkin 顶层链接指向已安装的 Noetic underlay。第一份裁剪工作区缺少共享依赖，完整工作区第一次测试也受 Python 3.12 的旧 nose 和运行时依赖影响。恢复使用工作区私有的 pynose、SciPy、OpenCV 与 Pillow，实际执行 catkin_make、run_tests 和 catkin_test_results。36 份 XML 的 catkin 汇总计数为 640，含 2 条已分别计入 rosunit 的动作服务包装记录。独立复核得到 638 个底层测试用例，0 error、0 failure、0 skipped。[构建日志](../../../../../fly2twin_work/phase2_20261201/m8_ros_02/build.log) · [测试日志](../../../../../fly2twin_work/phase2_20261201/m8_ros_02/tests.log) · [结果](../../../../../fly2twin_work/phase2_20261201/m8_ros_02/results.log)

复现时在完整归档根目录放置本目录的 build_and_test.sh 和 nose_runner，使用脚本内记录的隔离环境和原运行目录的三个 Python 依赖目录，然后运行 bash build_and_test.sh。启动同一 underlay 和生成的 devel/setup.bash 后，给 replay_bag.py 依次传入 replay.json 两个数据路径和新的输出目录。ROS 产物依赖缓存保存在实验目录中。

[110 个插值位姿及三个窗口的真实成员图](recorded_windows.png)
