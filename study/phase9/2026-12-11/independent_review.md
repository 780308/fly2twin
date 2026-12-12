# 第九阶段独立复核

## 2026-12-12 终验

独立复核进程重新读取两个 91 帧划分的原始像素、全部高斯与 USD、原始 ROS 消息、传感器时刻、逐点几何误差、PhysX 轨迹接触、逐帧 RGB 与视频 PTS。全量 PLY 与 USD 的 SH 系数逐点相同；轮驱动力学和实测碰撞的 20 个物理 prim 一致。展示包已迁移路径重新打开，1,424/1,424 项哈希通过。两个三维入口、两份模型的移动视角与点云切换、五条首页录像和各分项子片均通过浏览器操作。

[复核索引与操作](supplement/review/README.md) · [逐步净距](supplement/review/clearance_independent.json) · [迁移后 USD 与地图](supplement/review/delivery_003_assets_independent.json) · [浏览器操作](supplement/review/delivery_003_independent.json) · [008 原始像素](supplement/review/native_probe_008_independent.json) · [决策签署](supplement/decision/acceptance.md)

## 2026-12-11 首轮复核

复核角色为 reconstruction_reviewer，gpt-6.2-sol / high。复核在单独的 Isaac、浏览器和传感器处理进程中完成，核查数字使用导出资产、逐步日志和原始观测。原始复算脚本、图像、试验日志位于 [review_001](../../../../fly2twin_work/phase9_20261211/review_001)。

**Gate 6 主交付 PASS。** 两种 TUM 视觉资产、实测碰撞层、轮式动力学、长程路线、原生影片、九楼标定诊断和 outdoor1 诊断地图均在独立进程完成核查。九楼米制绑定和 outdoor1 联合导航沿用各自的未通过结论。

## 输入、外观和碰撞

- TUM 453 对对应的 906 张 RGB/深度 PNG 与 4 份原始索引共 910/910 项哈希相符。独立检查冻结的 362/91 视角，训练索引和地图的 1268 个原始深度索引均与冻结留出条件一致。复核重开了两份完整 SH3 PLY、SPZ 和 TSDF；T2 的米制 Isaac 粒子场有 906517 个高斯和 14504272 个三通道 SH 系数向量。两个 TUM 工程 USD 的 20 个物理 prim 一致，左右轮关节可在独立 USD 中查询。[输入与模型](independent_receipts/assets_reopen.json) · [USD 场景](independent_receipts/usd_reopen.json)
- 留出相机按固定内外参复算外观与共域深度。独立浏览器读完 33/33 张同机位对照图，重开两份完整 Gaussian PLY，各移动一次相机并对比画布；进度视频 576/576 帧可解码。[数值复算](independent_receipts/visual_numeric_recheck.json) · [浏览器](independent_receipts/browser_receipt.json)
- 严格地图最大可行车心分量为 69 格，工程组为 95 格。工程组的 33 个新增自由格每格有 3–15 帧的车身净空证明、3–66 帧的地面证明；复算的地图、证据和格索引哈希一致。四邻图全源 BFS 得到严格图直径 1.25 m，工程图直径 1.85 m。两组 2408 条状态和接触账可逐项比对，实走均为 1.517112 m，稳态 2287/2287 有支撑，零非地面正冲量及守卫停车。独立几何扫掠给出最小净距区间 0.145092–0.145521 m。[地图、动力学与扫掠](independent_receipts/physical_readback.json) · [严格与工程图路线](independent_receipts/tum_route_readback.json) · [另外两个独立 PhysX 新进程对照](independent_receipts/engineering_repeated_solver_sha256.json)
- TUM 工程对照片逐帧验证 482/482 张输入 PNG 与两臂 solver 位姿，最大差为零；24 fps、1280 × 550、20.083 s。画面在两个训练机位间切换，共用实测 TSDF 的第一交点深度处理遮挡。每帧每臂至少 1179 个可见车体像素。它保留运动和遮挡的可追溯性，画面为离线 CAD + SH3 合成。[合成片复核](independent_receipts/composite_media_readback.json)

## 长路线与机器人

新进程重开 King’s Hall USD 和轮关节，分别运行低速和正式轨迹。正式复跑回读 12209 个连续状态，实走 12.498648 m，13/13 个出发后目标点到达，跟踪 RMSE 7.368 mm，终点误差 10.641 mm；11608/11608 稳态采样有支撑，零非地面正冲量。录制前的三次正式通过重复与首次守卫停车样本均保留。[新进程复跑](independent_receipts/kings_hall_motion_readback.json) · [逐步接触与扫掠](independent_receipts/physical_readback.json)

## 自采场景

- 九楼重新执行结构候选与留出验证。四组自由时差候选跨窗最大相差 27.34 cm、7.44°。双留出的厂商对照高窗 8.80 cm、18/36 视角有效，低窗 10.24 cm、29/36 有效。前后段各自的 C4 解均未在同窗双留出上稳定改善。低窗后段的数值复现有 1 个像素改变有效性，深度 P50 差 0.336 µm，配准结论相同。[九楼独立核算](independent_receipts/floor_readback.json)
- outdoor1 从原始包重新提取 RTK，并重算同窗 FAST-LIO 与两条轨迹的尺度。17 个时序检查中心 RMSE 分别为 0.514 m 和 0.099 m，米制比例分别为 118.752 和 119.158 m/S80 单位。独立 LiDAR 三态图有 1297 个候选车心格，分属 122 个分量，其中最大 192 格。障碍网格、地面与栅格可在 LiDAR 坐标系重开；留出表面误差不足以验收 S80 视觉与导航绑定。[尺度](independent_receipts/outdoor_scale_check.json) · [地图与网格](independent_receipts/outdoor_readback.json)

## 影片与本地展示核验

3 个长路线 MP4 各完整解码 3053 帧，都是 1920 × 1080、30 FPS。每个文件的第 n 帧 PTS 为 n/30 秒，最后一个 PTS 为 101.733333 秒，容器总长 101.766667 秒。逐帧 PNG 的 SHA 全部相符，与独立正式运行的车体姿态、两轮关节角逐项相比，最大差均为零。USD 刚体位置与 PhysX 回读的最大差为 2.65 × 10⁻⁷ m。对全部 3053 个相机重新投射眼点至车体中心的射线，零遮挡、零出画。开始约 0.5 秒的地砖纹理较模糊，阴影区的黑色车身对比度较低。[三片解码与状态核对](independent_receipts/castle_media_readback.json) · [全程射线](independent_receipts/castle_ray_complete.json)

本地展示包 150/150 个文件哈希匹配。浏览器检查点击主片、俯视、叠加三种按钮并载入 TUM 对照片，两份完整高斯及其点云均可切换。直接打开页面可看片；交互式 3D 的本地 HTTP 启动方式见展示目录的使用说明。[独立浏览器回执](independent_receipts/independent_delivery_browser.json) · [交付检查回执](independent_receipts/delivery_browser.json) · [本地展示](../../../../fly2twin_work/phase9_20261211/delivery_001/index.html)

抽查时可将主片定位到 42.433 秒，切到俯视或技术叠加片核对同一段行驶。视频回执中第 1273 帧对应 PhysX tick 5092，并登记原生 PNG 的 SHA。TUM 工程片可从 3.75 秒的机位切换处核对两侧的小车。九楼的第 582 帧可以逐项检查原图、LiDAR 平面与墙地交线。[原始逐帧映射](../../../../fly2twin_work/phase9_20261211/nav_castle_media_001/video_receipt.json) · [九楼结构检查](P2_s20_calibration/heldout_validation/high_582_backwall_floor.jpg)

**TUM 严格图附加原生视口验证未通过。** 独立查看 001–003 的原始进程回执和目录。001 缺少 robot 导入，退出码 137。002、003 均已加载组合高斯舞台并各保存一条刚体初态，640 × 480 等渲染通知与 320 × 240 直接截图均在第一帧返回前超时，退出码 1。两轮的原生帧账均为空，三轮共计 0 张原生 PNG。[三次试验读回](independent_receipts/tum_native_supplement.json)
