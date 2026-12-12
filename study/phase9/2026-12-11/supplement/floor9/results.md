# 九楼左右目–LiDAR 米制对照

**九楼 RGB–LiDAR 配准仍未通过。** 本次从两段 CAL_DEV 原始 bag 重读了 90/90 对鱼眼、1,800 个 MID-360 包，对 7,215,161 个实际首回波逐点去畸变。厂家零时差、仅改时间、仅改外参、联合改正及跨窗迁移，在各窗均通过 0/4 项预设留出门。厂家左右目在 cam0 外围没有共同视场。中心近处有可比较结构，时间和距离留出的深度误差长尾仍超限。 [冻结协议](protocol.md) · [门限核验](receipts/gates.json) · [本地展示](/home/dongxianghong/projects/fly2twin_work/phase9_completion_20261211/floor9_003/review/index.html)

## 原始输入、时钟与尺度

| 指标 | 高激励窗 | 低激励窗 |
|---|---:|---:|
| 左右目对、厂家抓拍命令序号精确关联 | 45/45 | 45/45 |
| 左减右设备 Header 中位及范围 | 2.777 ms，2.663–2.870 | 1.311 ms，1.207–1.407 |
| 左目写袋时刻减厂家命令写袋时刻中位 | 307.07 ms | 333.56 ms |
| 最近 cam0 Header 减左目 Header 中位 | −8.58 ms | +0.38 ms |
| 最近 cam0 与 MCU 设备时间标签精确相等 | 45/45 | 45/45 |
| 完整 ±40 ms 位姿支撑 | 44/45 | 44/45 |
| 原始包和点 | 900 包，17,985,792 点 | 900 包，17,996,448 点 |
| ±250 ms 候选包和有效首回波 | 267 包，3,526,923 点 | 266 包，3,731,337 点 |
| 支撑评分窗口的逐点去畸变回波 | 3,502,588 | 3,712,573 |

左右目按 ROS 序号和 autoTrigger 帧标识配对。厂家抓拍命令用录制时基，cam0、双目 Header 和 LiDAR 使用设备时基。约 300 ms 的命令到写袋差包含处理与传输，物理曝光有效边沿、曝光中心和读出时延仍未知。两窗第 0 对都早于可用位姿，保留在分母。以同一 FAST-LIO 轨迹估计，左右 Header 间旋转中位高/低为 0.045°/0.016°，最大 0.425°/0.092°。静态双目假设保留该误差来源。 [高窗输入与时钟](receipts/high_capture.json) · [低窗输入与时钟](receipts/low_capture.json) · [高窗逐帧关联](/home/dongxianghong/projects/fly2twin_work/phase9_completion_20261211/floor9_003/high/frame_binding.csv) · [低窗逐帧关联](/home/dongxianghong/projects/fly2twin_work/phase9_completion_20261211/floor9_003/low/frame_binding.csv)

厂商外参按 Camera ← LiDAR 读取，三个旋转投影至 SO(3)。左右光心基线 100.372 mm，左右相对转角 120.187°。无独立工装实测基线，米制尺度来自厂商安装参数。用既有 POLYFISHEYE 公式映射到 640×480 针孔，焦距 545 px。SGBM 视差要求左右残差 ≤1 px、交会角 ≥0.45°。双目三角化仅使用左右 JPEG 和厂商模型，0.5–6 m 范围在高/低窗各保留 29,762/43,983 样本。cam0 评分针孔 fx/fy 为 540.929/542.297 px，光轴 +Z。LiDAR 使用每点 timebase + offset_time 和固定 B 的 FAST-LIO/IMU 连续位姿，投到左目设备时刻下的 cam0。每个立体像素要求 7×7 内至少 3 个不同 LiDAR 像素和小于 25 cm 的局部 Z 跨度，比较中位 Z。深度跳变作为可疑遮挡单列。 [厂商矩阵与光心](/home/dongxianghong/projects/fly2twin_work/phase9_completion_20261211/floor9_003/high/calibration.json) · [评分参数](receipts/score.json)

## 冻结留出

每组要求 ≥30 像素、≥3 独立帧，绝对光轴深度差 P50 ≤10 cm、P95 ≤30 cm。前段为 0–29，时间留出为 30–44。拟合只用前段、水平中心 30%–70% 且 Z 为 0.5–3 m。表中的单项留出固定其余维度在训练域，三项组合同时满足末段、外围和 3–6 m。 [完整组合、距离层和分母](/home/dongxianghong/projects/fly2twin_work/phase9_completion_20261211/floor9_003/score/geometry.json) · [逐帧](/home/dongxianghong/projects/fly2twin_work/phase9_completion_20261211/floor9_003/score/per_frame.csv) · [逐像素](/home/dongxianghong/projects/fly2twin_work/phase9_completion_20261211/floor9_003/score/pixel_scores.csv)

| 冻结留出，厂商零偏移 | 高窗有效/候选，帧，P50/P95 | 低窗有效/候选，帧，P50/P95 |
|---|---|---|
| 外围像素 | 0/0，0/30，— | 0/0，0/30，— |
| 距离 3–6 m | 4,279/12,593，26/30，81.20/244.51 cm | 1,594/5,608，23/30，104.01/228.59 cm |
| 时间 | 1,449/3,729，12/15，25.26/239.07 cm | 3,947/9,816，15/15，28.03/65.82 cm |
| 时间、外围、距离同时留出 | 0/0，0/15，— | 0/0，0/15，— |

中心时间留出高窗缺邻近原始回波 369、密度不足 1,764、深度跳变 147 个，低窗分别为 1,302、4,481、86 个。近层 0.5–1.5 m 的高/低 P50 为 3.73/5.44 cm，P95 为 286.43/65.07 cm（774/2,416、1,082/3,533 个有效）。中层 1.5–3 m 的 P50 升到 38.30/36.26 cm（675/1,313、2,865/6,283）。3 m 和 6 m 处，约 1 px 视差误差分别对应约 16 和 66 cm 一阶深度变化。曝光、遮挡和误匹配的作用可能叠加，现有残差无法给出唯一根因。 [分层排除记录](/home/dongxianghong/projects/fly2twin_work/phase9_completion_20261211/floor9_003/score/geometry.json)

用厂商投影核对 cam0 的 184,320 个外围像素，0.5、0.75、1、1.5、2、3、4.5、6 m 各切片的左右共同可见外围像素均为 0，中心为 12,328–59,392。3 m 的共同视场仅横列 222–399。另用互检 SIFT 三角化，以 ≤3 px 垂直残差筛选，时间留出仍各有 0 外围候选。厂商零偏移的稀疏时间留出全距离，高窗有效 12/48、6 帧，P50/P95 为 75.99/206.78 cm，低窗 151/380、12 帧，为 50.01/159.88 cm。 [外围几何回执](receipts/vendor_optical_support.csv) · [视场图](/home/dongxianghong/projects/fly2twin_work/phase9_completion_20261211/floor9_003/review/vendor_optical_support.png) · [稀疏复核](receipts/sparse_geometry.json)

## 时空改正

仅在拟合域中固定厂商投影下的局部 LiDAR 面和相应双目像素。高窗 103 点、24/30 对，低窗 87 点、20/30 对进入稳健点到面拟合。搜索范围为局部旋转每轴 ±3°、局部平移每轴 ±7.5 cm、设备时间 ±40 ms。两窗本窗联合给出 +3.74/−7.38 ms，均有空间分量到达边界。 [训练分母](receipts/train_manifest.csv) · [初值、拟合和边界](/home/dongxianghong/projects/fly2twin_work/phase9_completion_20261211/floor9_003/score/train_fit.json)

| 方法，中心时间留出 | 高窗有效/候选，帧，P50/P95 | 低窗有效/候选，帧，P50/P95 |
|---|---|---|
| 单个扫描末点位姿，厂家零时差 | 1,370/3,729，12/15，23.16/183.63 cm | 3,719/9,816，15/15，28.94/66.51 cm |
| 逐点去畸变，厂家零时差 | 1,449/3,729，12/15，25.26/239.07 cm | 3,947/9,816，15/15，28.03/65.82 cm |
| 本窗仅时间 | 1,370/3,729，11/15，23.31/239.48 cm | 3,983/9,816，15/15，26.75/65.58 cm |
| 本窗仅空间 | 1,145/3,729，12/15，8.11/155.42 cm | 3,439/9,816，15/15，23.48/65.45 cm |
| 本窗联合 | 1,179/3,729，12/15，8.14/153.74 cm | 3,457/9,816，15/15，23.57/66.59 cm |
| 另一窗联合迁移 | 1,316/3,729，12/15，18.84/236.72 cm | 3,446/9,816，15/15，25.25/81.60 cm |

限制为厂家和本窗联合都有效的像素后，高窗时间留出 624 点的 P50/P95 从 26.68/201.40 降至 8.04/150.74 cm，低窗 1,913 点从 31.06/64.44 降至 25.47/57.73 cm。高窗 3–6 m 距离留出共同像素 1,864 个，P95 从 201.39 升至 283.69 cm。扫描末点控制与逐点校正的汇总会随分母变化，在 808/2,229 个中心时间共同像素上，两窗逐点校正均略降 P95。cam0 原图用真实设备 Header 配姿后用于展示，验收数值时刻固定在左目 Header。现有证据可检验双目和原始回波在共同视场的吻合程度，cam0 实际曝光和独立相机外参仍待测量。 [共同像素对照](/home/dongxianghong/projects/fly2twin_work/phase9_completion_20261211/floor9_003/score/same_pixel_geometry.json)

## 检查入口和最小补采

- 在本地 HTML 切换窗、拖动帧序号，勾选“显示矫正左右目”。高窗 32 标牌附近有 19 个候选、0 个有效配对，原始回波主要落在右窄带。低窗 37 窗框和桌边的中心近处有效为 16/58，P50/P95 为 159.4/196.2 cm。叠加图右下可追踪深度差与可疑遮挡。四个示例 PLY 以左目 Header 时的 cam0 轴导出，高窗 58,977 个原始回波与 19 个双目点，低窗 88,447 与 1,590 个。进度视频有位姿的 88 对均可播放，14.67 s、352 帧。两对缺位姿照片可在 HTML 单独查看。 [本地 HTML](/home/dongxianghong/projects/fly2twin_work/phase9_completion_20261211/floor9_003/review/index.html) · [浏览器回读](receipts/browser.json) · [视频回读](receipts/media.json) · [点云条目](receipts/example_clouds.json)
- 固定装夹，实测左右光心距和近中远的靶面位置，用同钟曝光有效边沿与触发验证物理曝光中心。为检验外围，先验证设备视场重叠，增加覆盖 cam0 外围的前向双目，或布设 cam0 与 LiDAR 均可见、位置独立测量的标靶。静止采集多深度和边角靶面后，做三方向平移和至少两个非平行轴正反旋转。另留一次带门框、墙地交线和遮挡前后对照的采集，然后复核四组门。通过后再启动 RGB Gaussian 与米制几何的绑定。 [旧 C0–C5 记录](../../P2_s20_calibration/calibration_conclusion.md) · [补采协议](../../../../phase3/2026-12-05/S20_calibration/recapture_protocol.md)
