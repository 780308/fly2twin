# S20 outdoor1 米制导航就绪性

**结论：当前 outdoor1 RGB 资产适用于外观展示、关键帧和视差分析、覆盖诊断和 PGSR 深度教学。米制机器人碰撞导航为未准入。** 原始 LiDAR/IMU 可生成一条独立于 RGB SfM 的候选公制几何链。现有公开产物仍缺少这条链与 A0 的独立尺度、重力、时钟和空间绑定验收，以及对目标路线的近地覆盖与碰撞验证。

| 对象 | 查到的证据 | 允许用途 |
| --- | --- | --- |
| Phase V RGB 学生 A0 | 80 RGB / 80 PGSR 深度 / 8 固定开发视角，右手 SfM 工作坐标，每归一化单位对应 0.1215609288 scene unit，Z-up 为显示约定 | 对照可视化、教学、评价既有视角 |
| Phase V RGB 增密 A2 | 84 RGB / 80 深度，融合点与 A0 同一份 228,413 点。8 帧 PSNR 15.747→15.025 dB，LPIPS 0.48151→0.50843，停车与近地 ROI MAE +0.54% 和 +26.05% | 作为已完成的失败对照。遵循 Phase V 停止门，本轮仅审计 |
| CAL_BUILD 原始录制 | 三个 120 秒子包全部可读，3,600 LiDAR 包、71,999 IMU 消息、左右目各 720、中目 6,772 | 离线传感器标定与建图候选。中目存在 17 对相邻同 Header，保留歧义组 |
| 既有 180 秒 outdoor1 LiDAR/IMU 开发 | FAST-LIO B 和 LiDAR-only L 在同源 1,800 个扫描包上复放。35 个完整 5 秒窗形成 34 对。历史选择 L，导出 8,983 行轨迹和 1,853,653 个 0.10 m 体素点 | 独立于 RGB 的米制**候选**，尺度来自 LiDAR 测距，仍有解算器误差。L 的姿态和重力基准需单独验证，覆盖和自由空间须用逐点射线重建 |
| 独立测量 | 在审计范围内未找到与这批 RGB 共同可见、带实测尺寸和经过留出配准验收的参考物或测绘真值 | 几何真值、真实重力及导航净空仍待验证 |

[Phase V 输入契约](../../../phase5/2026-12-08/P1_s20_rgb_coverage/input_identity.md) · [Phase V 结果](../../../phase5/2026-12-08/P1_s20_rgb_coverage/results.md) · [本轮传感器 CSV](outdoor1_sensor_identity.csv) · [历史双后端记录](/home/dongxianghong/projects/s20_work/calibration_runs/s20_s3_outdoor1_validation_twoarm_20260913T153000Z/run_manifest.json) · [历史米制候选导出](/home/dongxianghong/projects/s20_work/calibration_runs/s20_s3_outdoor1_validation_twoarm_20260913T153000Z/exported_L/export_provenance.json)

## 观测链与候选配准

A0/A2 视觉链可追到完整原始 tar 内的左目记录。Phase V 逐字节验证了 12 张受准入的历史训练源消息，四张新增训练 RGB 仍沿用冻结 SfM 相机。本轮用录制时间区间逐帧交叉核对。A0 80/80 训练和 8/8 开发帧都落在 CAL_BUILD_01。A2 新增的 942、945、946、961 四张训练图已从该窗原包按纳秒索引直接读回，4/4 与历史原 JPEG 的 SHA-256、ROS sequence 和设备 Header 一致。CAL_BUILD_02、03 与 A0 无逐帧时间交集。已选历史 L 的 180 秒验证段与 A0 也无时间交集，不能直接为该视觉模型给出同帧配对。CAL_BUILD_01 同窗轨迹可优先做条件式配准验证。该窗曾输出 5,983 条 LI-Init 位姿消息，但初始化门没有达到，重力、时偏和外参仍为默认值，不能用于签收。厂商 `frame_pose.txt` 可用于先检查路径和候选时段，米制权威需用独立测量检验。已有历史验证中，B 相对 L 的配对残差 P95 均值高 0.05015 m，支持覆盖均值差 −2.738 个百分点。两臂均消费同一采集，统计量是后端间的时间一致性诊断。

[本轮逐帧交集和原 JPEG 校验](outdoor1_visual_overlap.json) · [同窗 LI-Init 失败回执](/home/dongxianghong/projects/s20_work/calibration_runs/s20_s3_liinit_build01_20260912T114600Z/run_result_amendment.json) · [历次标定和时间戳核验](outdoor1_calibration_status.md) · [历史逐窗配对](/home/dongxianghong/projects/s20_work/calibration_runs/s20_s3_outdoor1_validation_twoarm_20260913T153000Z/temporal_expected_bin_results.json)

## 打开与核对

打开 Phase V 展示页，对比固定帧 955 停车区和 1050 近地面。两者的外观误差可以定位到冻结原图和候选清单。随后打开 CSV，将 `recording_first_ns` 与 `header_first_ns` 分别排序，观察设备 Header 之间的间隔与主机录制时钟的不同。按[补采协议](outdoor1_recapture_protocol.md)验证两个时钟、尺度基准及路线覆盖，再决定是否启动新导航实验。

[Phase V 离线 HTML](/home/dongxianghong/projects/fly2twin_work/phase5_20261208/p1_rgb_01/review/index.html) · [停车对照](../../../phase5/2026-12-08/P1_s20_rgb_coverage/figures/fixed_955.jpg) · [近地对照](../../../phase5/2026-12-08/P1_s20_rgb_coverage/figures/fixed_1050.jpg)
