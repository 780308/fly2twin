# P1 · 原始观测、冻结相机与 PGSR 先验

## 原始录制

S20 outdoor1 的原始采集存于 `室外1（原始数据）.tar`，25 GB。包内左目通道 `/camera_agent/img_left/compressed` 位于 `2026-07-30_14-30-39_3DGS/all_2026-07-30-14-31-05.bag`，采集内容为 3504×4672 的 JPEG 消息序列。原录制没有独立电影文件或视频 PTS。候选表记录左目消息序号、ROS header sequence、消息索引、两套纳秒时钟和以第 934 帧为零点的记录相对秒。8.70/60.83 秒属于输出漫游的 30 fps PTS；候选按原始 bag 的记录时间和原训练锚点定位。

本轮从原 tar 直接流读，核验 6 个合法候选、4 个间隙边界和录制切片首尾 934/1065，共 12 个允许的训练源消息。对照袋内 JPEG 字节 SHA-256、topic、记录时刻、header 时刻、ROS 序号和载荷长度，12/12 相同。完整 bag 哈希沿用原始抽取回执。本轮流读范围只为选定消息重算 JPEG SHA，保护帧 RGB 未被解码或用于选帧。训练和后续固定评价使用冻结虚拟针孔 RGB。原始 bag、历史点云和模型均为只读。[输入回执](/home/dongxianghong/projects/fly2twin_work/phase5_20261208/p1_rgb_01/input_receipt.json) · [候选清单](candidate_frames.csv)

## 冻结的观测划分

- 原 80 张 RGB 按 Phase IV 准入及 SHA-256 核验。开发相机及 RGB 固定为 **955–958、1049–1052**，以原 PGSR 管线 PnP 与冻结观测掩码评价。候选排除 guard、evaluation、344 条历史隔离记录、受保护源哈希重合和近重复。
- 停车区锚点 941–962，间隔 10.4706 秒。内部 20 个左目源帧中，6 个冻结准入、4 个 guard、10 个 evaluation。6 个候选均通过姿态、轨迹和视差检查，依预注册 4 帧名额选 946、961、942、945。所选 4 帧分别有 363–703 条停车 ROI 的共同清洁轨迹，冻结 SfM 投影残差中值 0.154–0.226 px，三角化角中位数 2.373–4.850°，按各轨迹对六个局部训练锚点的最大夹角计算。最近时间锚点的侧向基线为 0.00284–0.01461 scene unit。候选与锚点最小缩略图 MAE 以及每帧清晰度详见 CSV。
- 近地锚点 1046–1061，间隔 7.5541 秒。内部 14 帧全部受保护，其中 4 guard、10 evaluation，合法候选 0。近地 ROI 用于评估停车区增密的跨区域影响；本轮没有直接干预近地面 RGB 观测。
- 新增 4 张 RGB 沿用冻结 SfM 已注册相机，从同一虚拟相机 bundle 直接导入，保留唯一的轨迹、记录时钟、RGB 与掩码哈希。冻结设计先于候选筛选与训练。符合选帧门槛的队列固定一次。[冻结设计](experiment_design.md) · [候选逐轨迹与完整相机](/home/dongxianghong/projects/fly2twin_work/phase5_20261208/p1_rgb_01/candidate_tracks.json) · [训练输入](/home/dongxianghong/projects/fly2twin_work/phase5_20261208/p1_rgb_01/A2_s42/input/views.json)

## 相机、尺度与模型

- 共同 1024×1024 图像，`K_index=(295.6033378250885, 295.6033378250885, 511.5, 511.5)`，COLMAP 半像素主点为 (512, 512)。相机轴右、下、前，`c2w` 从相机到同一右手源世界。512² 固定评价使用历史图像重采样、相机 K 变换和掩码。训练相机保持冻结。
- 历史源世界是 SfM scene unit。训练归一化中心为 `[-0.40966531503169606, -0.07319350777841044, -0.7528775445345931]`，每归一化单位为 0.12156092880595243 源场景单位。导出的兼容字段名为 `meters_per_unit`。`Z-up` 用于显示。独立公制比例、重力和几何真值未知。
- A0/S80 的 80 份 PGSR camera-z 逐项原文件复用，其中 55 份与 A1/S55 共有。教师是 outdoor1 FINAL 134,820 步，权重 SHA-256 `d929508456d7555c837229492d5f6ff0657276a1d2f62ccb7d1cb0435b2a34d5`。A2 的四张新增帧已经属于该教师的历史准入池，本次干预测量 Fly2Twin 学生的 RGB 采样。教师与其他先验输入保持冻结。
- A2 只增加 RGB 观察，四张新图的训练深度有效掩码全假，步损失跳过深度项。A2 的 228,413 点融合种子候选与 A0 完全相同，输出点云也逐字节相同。用同一 42 点索引随机数种子抽出 40,000 个点。A2 的完整 698,817 个 Gaussian 重新训练生成。训练入口验证 80 个原训练资产、8 个开发资产及深度掩码协议。[Phase IV 输入核对](../../../phase4/2026-12-08/S_s20/input_identity.md) · [A2 训练身份](/home/dongxianghong/projects/fly2twin_work/phase5_20261208/p1_rgb_01/A2_s42/train/run_identity.json) · [A2 新导出](/home/dongxianghong/projects/fly2twin_work/phase5_20261208/p1_rgb_01/A2_s42/export/scene.json)
