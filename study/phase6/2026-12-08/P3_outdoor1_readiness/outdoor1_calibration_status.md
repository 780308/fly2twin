# outdoor1 传感器、时钟与标定

## 输入身份

完整原始采集是 `/data/jiangpeiyu/data/s20_realworld/室外1（原始数据）.tar`，本轮文件实读属性为 24,794,544,640 字节。Phase V 已流式核验 tar 内 `2026-07-30_14-30-39_3DGS/all_2026-07-30-14-31-05.bag` 的视觉源消息，bag 成员 24,609,672,398 字节。本轮逐条读取三个 CAL_BUILD 的五个话题 Header，只解码每话题每窗首张 JPEG 验证像素栅格，没有解码受保护的评价图。每个话题的索引消息数与实际读取数相同。设备台账显示 SHARE SLAM S20 搭载 Livox MID-360。采集机器人型号仍未知。

| 信号 | 原始主题、实际输入 | 标定状态 |
| --- | --- | --- |
| 左 / 右相机 | `/camera_agent/img_{left,right}/compressed`，各 240 张/窗。样本 3504×4672×3，厂商 POLYFISHEYE，左右主点与多项式系数分别登记 | 内参和候选外参文件存在，光学投影实现和统一曝光时标在 outdoor1 仍需留出证据 |
| 中相机 | `/usb_cam/image_raw/compressed`，样本 640×480×3。B01/B02/B03 为 2,273 / 2,244 / 2,255 张。既有 180 秒开发抽样报告中 24 张均零色度 | 候选针孔 K 的 fx/fy=550.6399/550.4239 px，文件存 5 个畸变系数，实测记录存在相邻同 Header |
| LiDAR | `/livox/lidar`，`livox_ros_driver2/CustomMsg`，约 10 包/s，XYZ 米，点偏移 ns，frame `livox_frame` | 三窗 Header 无倒退或相邻时间重复，最大 Header 包间隔约 100.325 ms。包 `timebase` 与 Header 的最大绝对差依次 245、232、241 ns |
| IMU | `/livox/imu`，`sensor_msgs/Imu`，约 200 条/s，frame `livox_frame` | 三窗 Header 无倒退或相邻重复，最大 Header 间隔 6.040 ms。历史前处理观察加速度接近 1 g，进入 SI 求解器前须核验单位与转换次数 |
| 厂商位姿及 RTK 元数据 | 三个窗口各有 `frame_pose.txt`，项目元数据有 RTK 计数 | 可给匹配和覆盖提供候选。实测尺度、时钟、独立轨迹真值须分别立证 |

[本轮逐话题 CSV](outdoor1_sensor_identity.csv) · [厂商标定 YAML](/data/dongxianghong/datasets/s20/s20_core_v0.1/captures/s20_outdoor1_20260730/metadata/calibration.yaml) · [历史开发窗图像诊断](/home/dongxianghong/projects/s20_work/production_runs/s20_local_multimodal_admission_20260916T083152Z/report.md) · [IMU SI 预处理记录](/home/dongxianghong/projects/s20_work/calibration_runs/s20_s3_inputprep_20260912T030306Z/report.md)

厂商文件 SHA-256 `4d38350f522cc8a708530f311308c0e3e4d1976aa618b305d4d0828260c3cb19`，有三套 `lidar_*camera` 矩阵、`LIDAR_IMU_R=I`、`LIDAR_IMU_T=(-0.011,-0.02329,0.04412)`、`IMU_time_offset=-0.010`。最后一个是厂商文件候选值。应用前须验证以谁为参考、符号、量纲和实际生效的求解器配置。历史九楼 FAST-LIO B 使用固定外参、配置偏移 0 s，这两个数值来自不同证据。九楼 Phase III 的 RGB 绑定仍未通过，不能作为 outdoor1 摄像头的物理标定证书。[Phase III 九楼复核](../../../phase3/2026-12-05/S20_calibration/clock_and_frame_audit.md)

## 录制时间

LiDAR 点用整数 `t_point_ns = timebase_ns + offset_ns`。CSV 的 `record_minus_header` 中位约为 49,666,497.6 秒，显示录制历元和设备 Header 历元有显著偏差。两套时钟的差不能用作曝光延迟。中目三窗为 5、7、5 对相邻同 Header，旧完整录制审计也见同 Header 的不同 JPEG。工程分析可隔离整组、保留消息索引及哈希，并给匹配拒绝原因。曝光起止、参考行、设备时钟漂移和跨传感器触发关系仍待实测。左右目三窗 Header 无相邻重复，只能确认所读窗内的时序健康。

[原始与子包时钟溯源](/home/dongxianghong/projects/s20_work/preprocessing_checks/source_subset_time_20260912T013037Z/operation_note_CN.md) · [中目歧义单](/home/dongxianghong/projects/s20_work/preprocessing_checks/issue_notes/2026-09-12-middle-header-v1/ISSUE_MIDDLE_HEADER_CN.md)

## 复读入口

```bash
raw=/data/dongxianghong/datasets/s20/s20_core_v0.1/captures/s20_outdoor1_20260730
ros_py=../s20_work/floor9_minimal_scene_pilot/environment/bin/python
out=../fly2twin_work/phase6_20261208/teaching_cpu_01/outdoor1_sensor_identity.csv
"$ros_py" -B scripts/phase6/teaching/audit_outdoor1.py "$raw" "$out" --visual-overlap \
  study/phase4/2026-12-08/S_s20/frame_manifest.csv \
  study/phase5/2026-12-08/P1_s20_rgb_coverage/candidate_frames.csv \
  ../s20_work/calibration_runs/s20_s3_outdoor1_validation_twoarm_20260913T153000Z/run_manifest.json \
  "$(dirname "$out")/outdoor1_visual_overlap.json"
cmp "$out" study/phase6/2026-12-08/P3_outdoor1_readiness/outdoor1_sensor_identity.csv
```

两阶段配准的基本检查是先按 `T_world_from_imu(t)` 与逐点时标构造 LiDAR 射线，再用已验证的 `T_imu_from_lidar` 和 `T_camera_from_lidar` 重投影共同目标。仅当锁定留出中的米制误差、重力方向和时偏均在预先登记容差内，才将尺度传到 RGB 链。
