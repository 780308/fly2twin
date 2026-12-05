# Phase III 阶段决策签收

## P1 · S20 九楼停止视觉与扫描绑定

**签收 `p1_s20_02` 的时钟审计、插值比较、训练端点手眼估计、留出深度检验与补采方案。S20-E 关门。** 复核者重读两个原 bag、MCU 旁路和位姿，原始 RGB Header 与 MCU 拍摄事件在高窗 1,799/1,799、低窗 1,798/1,798 逐帧同戳；事件对应的物理曝光中心和读出延迟仍未知。只用训练 RGB 两端留下 144/94 对，分别与预留端点零交集。固定正确外参的时间近优跨度为 25/35 ms，均超 20 ms。两窗独立求得的杠杆臂相差 15.9 cm。后续保持 vendor 平移仅作为条件值。[时钟和坐标](S20_calibration/clock_and_frame_audit.md) · [拟合与留出](S20_calibration/interpolation_comparison.md)

冻结每窗 120 张旧地图外的评估图，在 MCU 零偏移、IMU 双端锚定下分别有 94/86 张达到每视角 ≥20 配对。各视角绝对深度误差中位值再取中位为 21.61/16.23 cm，双窗均超过 10 cm。原地图使用 Phase II 的 LIO 先验，复用其训练地图的独立 PnP 属于固定模型敏感性。直接用各候选相机投影时，观测到的高/低窗最低仍为 17.13/10.61 cm。复核者重新投影高低窗共六张图的固定 PnP 与传感器双口径，12 行的配对数、深度中位数和相机误差逐行吻合。保留已验证的扫描三态路径，交付新采集所需的实测曝光/同步、靶标和独立验证录制。[逐图检验](S20_calibration/heldout_binding.csv) · [独立复算入口](review/readback_p1.py) · [投影抽查入口](review/sample_p1_projection.py) · [补采协议](S20_calibration/recapture_protocol.md)

## P2 · Windsor 保留原 A

**签收 `p2_windsor_01` 的选帧与相机筛查，B 后端及第二 seed 停在预设门。** 在原全段 3,400 个 PTS 上，462 个训练候选来自 154 个训练箱，22 个开发箱完整保留。两臂 176/176 注册，重开模型复算 B 的极低视差从 25/175 降至 19/175，P50 射线夹角 1.976°→2.103°，匹配了预期的视差改善。相邻共享 Track P10 为 1249.6→1272（+1.79%），P50 为 1742→1735（−0.40%）。两者均未达到预定“至少一个提高 5%”的条件；全图 Track 长度 P10/P50/P90 均为 3/5/15。观测加权重投影为 0.53184→0.53458 px。批准保留既有 A 资产；B 的 Gaussian、渲染和 Mesh 增益在这次对照中未测量。独立复算读取两臂原生相机、点和 Track，每个开发源帧哈希均一致。[门的预注册](decision_protocol.md) · [相机比较](Windsor_selection/camera_comparison.md) · [后端范围](Windsor_selection/backend_comparison.md) · [独立复算入口](review/readback_windsor.py)

## P4 · 选择 M5

P1、P2 已取得可操作决定，P3 已实测短环并冻结候选干预。原 M5 在 4M 的 5 mm 配对空间 95% 区间跨零，2M→4M 两个表面分数均移动超过 5 pp。批准在 P3 计算释放本机后开展 12 臂 M5 预算扩展，正式结果签收另记。[P4 冻结方案](optional_M5_or_TUM/predecision.md)
