# 九楼时间戳和坐标核对

C0、C1、C3 在 Phase IX 从两段 CAL_DEV 原始 bag 重跑，11/11 个阶段命令成功。高/低窗有 cam0 1,799/1,798 帧、MID-360 900/900 包和 IMU 18,000/18,000 条。相机 Header 与相应 MCU 事件逐帧相等，差 0 ns。缺帧对应 MCU 事件在原窗口内还有 1/2 条。录制时间比设备时基晚约 49,595,058 秒。硬件事件标签可确认，实际曝光中心和触发到曝光的时延仍待测。 [传感器登记](sensor_inventory.csv) · [MCU 旁路记录](handeye/capture_metadata.json) · [高窗时钟](handeye/high_clock_summary.json) · [低窗](handeye/low_clock_summary.json)

包 Header 与 timebase 相差约 ±250 ns。LiDAR 每点使用 timebase + offset_time（ns），FAST-LIO 位姿时刻对应经预处理的扫描末点。原始末点与 FAST-LIO 末点中位差约 −5 µs。双窗各有 897 个 FAST-LIO camera_init ← body 锚点，body 为 IMU，四元数 xyzw。相机用 Header + Δt 查询姿态，正号表示在设备时间轴晚取。 [完整转换与消息语义](../../../phase3/2026-12-05/S20_calibration/clock_and_frame_audit.md)

cam0 为 OpenCV 光学轴（右、下、前），厂商 Brown–Conrady 内参去畸变至 640×480。针孔 fx/fy/cx/cy = 540.929/542.297/323.971/250.884 px。厂商矩阵 lidar_middlecamera 解释为 T_camera_from_lidar。C3 的正向解释最佳训练角 P50 为 0.464°/0.468°，反向为 8.734°/8.520°。历史 FAST-LIO 固定的 T_imu_from_lidar 旋转为 I，平移 (−0.011, −0.02329, 0.04412) m。固定 B 使用 0 s 的 LiDAR–IMU 求解器时差，厂商 YAML 的 −10 ms 尚待独立核验。 [高窗手眼拟合](handeye/high_fit.json) · [低窗](handeye/low_fit.json)
