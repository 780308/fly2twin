# Fly2Twin 从原始观测走到三维资产和机器人巡航

打开 [总览](pipeline_overview.mmd)。图中两条链都要算相机或传感器怎样移动，再把局部观测放到同一世界。相机链重建哪些表面能解释像素，扫描链还记录哪些空间被射线穿过，最终决定机器人可去哪里。实验路径以 `W=../fly2twin_work` 表示，从 Fly2Twin 仓库根目录执行命令。Truck D 及 Windsor 是既有资产，outdoor1 提供 RGB/PGSR 对照。九楼与 TUM 的测量建图来自历史运行，Phase VI 读取原射线重算近地占据并执行刚体动力学。

[视觉流程图](visual_reconstruction_dataflow.mmd) · [导航流程图](robot_navigation_dataflow.mmd) · [数据契约](data_contracts.md) · [函数调用表](callgraph.csv) · [文件血缘表](artifact_lineage.csv)

## 1. 一组可追溯的 RGB 如何走到带稀疏结构的相机

**直觉和位置。** 先给每张画面一个可以回到原文件的身份，接着找到不同视角里的同一个物理点。有侧向位移时，近、远物体的相对移动能约束三角化。单帧清晰度帮助匹配，轨迹重叠和视差影响深度精度。

**输入和坐标。** Truck D 的 `data/sources/truck_3dgs_colmap/images` 是 251 张 979×546 JPEG，文件名决定顺序。这条正式路线读取照片，Truck 原视频的已核验解码支线见 Windsor。Windsor 的 `phase2_20261201/m7_video_01/windsor.mp4` 有 3,400 个 3840×2160 H.264 显示帧，PTS timebase 为 1/12288 s。针对历史 Windsor，`M7_raw_video/extract.py` 调用 PyAV 扫描得到 `source_index, pts, Laplacian variance`，按 176 个 PTS 箱择清晰帧，再调用 FFmpeg 校核选中的 PTS。帧 18 的 PTS 9216 对应 0.75 s。通用入口 `recon.cli:main → pipeline.prepare → video.stages → extract_frames.main → probe/sharpness_scan/select/extract`；历史 Windsor 以专用 `extract.py` 复用其 `display_chain`。JPEG 和帧表进入相机模块。正式 Truck D 的评价固定 31 张（8、16…248），220 张用于深度和外观，251 张均参加 SfM。

**原理和中间结构。** SIFT 返回每图 `[N_i,2]` 特征像素和描述子。匹配表与验证后的内点写 SQLite；以同一点跨图的观测做 track，三角化正向射线求 `X`。投影 `p ∝ K R_cw (X−C)`。优化几何必须同时看重投影和轨迹连续性。若观测来自宽角原画，先保存原模型、畸变和尺寸，之后使用同像素域的去畸变图及 K。以整数像素为中心时，缩放主点用 `c'=(c+0.5)s−0.5`，x/y 比例各自取值。

**源码、产物和下游。** `scripts.truck.frontend:main → recon.video.sfm:main`。新相机分支做特征抽取与验证，D 实录直接复用 B 的已验证数据库并走 `pycolmap.incremental_mapping`。结果 `truck/D_sfm/shared` 有相机、图像和 36,473 个稀疏点。D 的适配阶段调用 `recon.video.sfm:export` 写出 `data/prepared/D/cameras.npz`、`source_to_work.json`、`frame_map.csv` 与 `selection.json`，深度和训练经这些文件联结相同帧号。保存的 `c2w[N,4,4]` 把右、下、前的相机系点送到右手 SfM 工作系。D 用训练相机中心中位数作参考原点，正比例 0.69993 将稀疏正 camera-z 中位从 2.85743 映到 2 工作单位。距离和位姿平移与点云一起缩放。

**外挂位姿如何参加 BA。** 在已有传感器位姿时，单独走 `M6_navigation/external_ba.py:run → recon.poses.ba:build → options.known_model`。代码给每张中心 Cartesian prior 和 `σ²I` 协方差，依次以 16/8/4 px 门三角化、固定内参、调用 `create_pose_prior_bundle_adjuster().solve()`，去除过大残差和过小角度观测，将优化后的 `cam_from_world().inverse()` 落到 `visual_ba/cameras.npz`。D 使用增量 COLMAP 内部 BA。九楼外部 BA 的历史实例用于视觉配准诊断，Phase III 的深度和时钟验收仍未通过。

**打开检查并操作。** 打开重投影图，放大木板、轮胎、车尾，再打开 A/B/D 轨迹图。在仓库根用下面的命令打印 D 的注册率和误差。D 在训练 200,461 个观测的 P50/P90 是 0.371/1.074 px。B 同样注册 251/251，存在 69→70、109→110、226→227 三处约 149°、169°、153° 跳变。Windsor 历史 FFmpeg 176 项相加失败，改为平衡表达式后 176 个选中 PTS 逐一吻合。接下来用注册后姿态约束窗口比例。**理解题：两组都注册全量，哪些独立图表仍能区分相机可靠性？**

```bash
W=../fly2twin_work
python3 -c 'import json,sys; j=json.load(open(sys.argv[1])); print(j["registered_frames"],j["points"],j["observation_weighted_mean_error"])' "$W/truck/D_sfm/sfm.json"
head -n 3 "$W/phase2_20261201/m7_video_01/frame_lineage.csv"
```

[Truck 重投影](../../../../reports/truck_refined/figures/truck-reprojection.jpg) · [A/B/D 轨迹](../../../../reports/truck_refined/figures/truck-sfm.png) · [Windsor PTS 过程](../../../phase2/2026-12-01/M7_raw_video/M7_raw_video_full_pipeline.md) · [九楼视觉绑定验收](../../../phase3/2026-12-05/final_report.md)

## 2. 相机如何使模型深度跨窗说同一种单位

**直觉和位置。** 单个窗口能猜测近远关系，SfM 或外部位姿才告诉这一窗的相机移动与统一工作系相差几倍。相邻窗都看见的画面提供冗余比例约束。

**输入、代码和落盘。** D 通过 `python -m scripts.truck.depth_vggt` 读取 prepared 清单，`Inputs.load → infer → plan_windows → images_for_window` 按 16 张首窗、12 张新增、4 张重叠组织 18 窗，覆盖 220 图。PIL 转 RGB 后双三次重采样到 518×294，Torch 输入 `[1,S,3,H,W]`。 `prepare_model` 加载冻结官方 VGGT-1B 权重，`run_model` 调 `model.aggregator`（BF16）和 `model.camera_head → pose_encoding_to_extri_intri`，将 token 按帧切片送给 FP32 `model.depth_head`。原始参数和 `frame_ids[S]` 一起写入 `truck/D/depth/vggt-1b/K*/prediction.npz`，内有 `depth[S,H,W,1]`、`depth_conf[S,H,W]`、`extrinsic[S,3,4]`、`intrinsic[S,3,3]`，z 是光轴向预测深度，置信度无量纲。训练输入和 A 的同内容窗口经过哈希复核后实际复用；D 仍独立求尺度。

**尺度与 Revisit。** `scripts.truck.depth_fuse:fuse → load_windows → window_scales` 把预测 w2c 转为窗内相机中心，`recon_core.scale:trajectory_prior` 对本地与已知工作系移动幅度求正比例。 `shared_depth_ratio` 对共享帧、同一有效像素比较深度比；若边存 `log(z_a/z_b)`，理想约束为 `log(s_b)-log(s_a)=log(z_a/z_b)`。 `solve_window_scales` 在有锚连通图解正尺度，并记录孤立组件和残差。D 的 18 个窗口为 2.0032–4.3554，K000 乘 4.1472。先写 `scale.json`，再将 `z×s` 写入同帧位置的 `cache/depth_m.npy[N,H,W]`，掩码写 `good.npy`。文件名中的 `_m` 此处兼容复用，D 资产仍用任意工作单位。`frames.npz` 保存同网格的 K 与帧序。留出的 31 槽保持 0 和 false。

历史窗口回访实验单独用 `--revisit`。 `frame_log_scale_corrections → member_points` 从别的拥有窗采样世界点、估计局部法向，以距离与法向门选择对应，迭代调整每帧 `z'=z·exp(δ)`。点到面项为 `nᵀ(X_i−X_j)`，迭代更新匹配，输出 `scales.npz` 的逐帧 log 修正与诊断。历史 W3 首轮 186,705 个查询有 169,277 个最终对应，固定对应的中位残差从 0.01027 到 0.00922 工作单位。Truck D 正式模型按其记录关闭该可选项。outdoor1 Phase V 则使用冻结 PGSR FINAL 134,820 步教师深度，A2 四张新增 RGB 对应有效深度掩码全假，仍可参加外观更新。

**看图、实操和失败。** 在窗尺度图横向选 K000，再对同一共享帧看相邻窗的 ratio 残差。没有轨迹锚且不连到有锚的窗会阻止融合。用简单命令查 D 原始帧序、分辨率和窗口计划。调完尺度后，同一个邻图才能提供可信的相对深度票。**理解题：窗间缩放因子协同一致后，还需什么证据才能说一单位等于一米？**

```bash
W=../fly2twin_work
head -n 22 "$W/truck/D/depth/vggt-1b/K000/report.json"
head -n 35 "$W/truck/D/fuse/vggt-1b/scale.json"
```

[窗口尺度图](../../../../reports/truck_refined/figures/truck-window-scale.png) · [深度模型和输入](../../../../reports/truck_refined/depth.md) · [历史 Revisit 实测](../../../phase2/2026-12-01/M3_depth_scale/M3_window_scale_revisit.md) · [outdoor1 深度身份](../../../phase5/2026-12-08/P1_s20_rgb_coverage/input_identity.md)

## 3. 从带置信度的像素到可训练的 Gaussian

**直觉和位置。** 单图深度给出一个世界点。在几台邻相机中验证该点，再合并体素内支持观测，RGB 容易漂移的前景和天空就更难留下孤立种子。

**数据与原理。** 在 `depth_m.npy[N,H,W]` 的采样格用同格 `K[N,3,3]` 和 `c2w[N,4,4]`，每点 `X_c=zK⁻¹[u,v,1]ᵀ`、`X_w=R_wc X_c+C`。 `confidence_mask` 比较分位数、正有限 z 和局部变化。 `partners` 兼看邻相机中心和朝向；`supported_points` 将点投进邻相机，最近整数坐标查该帧的深度。用 `abs(log(z_obs/z_proj)) < 0.03` 评分并设最低支持票。没有投到图内的邻帧不投票。代码具有限可见视野的门槛和最终深度范围。 `cloud_from_frames → voxel_down_sample` 用 `floor((X−origin)/voxel)` 分组，逐组以均值输出 `points[N,3], colors[N,3]`，RGB 是 0–1。源图在此通过 OpenCV AREA 缩放取色。D 的候选 4,029,194 点中通过 4,003,102 点，体素 0.02 工作单位后 225,802 点落入 `fuse/vggt-1b/initial.npz`、`fused.ply`。B 的通过率 75.82%，同时对照图像边界和错误位姿能定位误差来源。

**完整的实际样本 A。** Windsor 原片 `windsor.mp4` 第 18 个零基显示帧，PTS 9216。深度格 392×224 的整数坐标 (192,112) 回到去畸变图 1253×704 的 COLMAP 半整数域 (615.312500,353.571429)。用 SIMPLE_RADIAL (f=946.628710, k=0.03579641) 把相机射线映回 1280×720 的抽帧 JPEG，再反缩到原视频索引域 (1885.9373,1084.2143)。最近原像素 (1886,1084) RGB=(194,110,104)，抽帧 JPEG 最近值 (186,104,110)。插值在像素邻域取样，模型网格双三次的 RGB=(187,103,109)，融合 AREA 的 RGB=(186,102,108)。

| 步骤 | 实际数组与数值 |
| --- | --- |
| 相机与 K | `prepared/cameras.npz` 第 18 号帧，`fusion/cache/frames.npz` 的同栅格 `fx,fy,cx,cy=(296.1519987,301.2000441,195.5,111.5)` |
| 光轴深度与置信度 | `depth_bf16/K000/prediction.npz` 的 `depth[0,112,192,0]=0.527124286`、`depth_conf[0,112,192]=5.996352196`；中位 5.886598587，`good=true`，窗尺度 2.269081575 得 `z=1.196087956` 工作单位 |
| 射线和点 | `K⁻¹[u,v,1]ᵀ=(-0.011818256,0.001660026,1)`。乘 z 得相机点 `(-0.014135673,0.001985537,1.196087956)`；`c2w` 平移 `(-0.010443168,0.516184380,-0.839853305)`，旋转并加平移得到世界点 `(0.157683565,0.365178542,0.334778891)` |
| 重投影 | 邻帧 89 的整数像素 (192,122) 投影 z 1.208859、观察 z 1.204177、`abs(log ratio)=0.003881`。2066 帧 (244,124) 的 1.231702 比 2.546349 产生 0.726264，拒绝。8 视角中 7 票通过 |
| 体素和颜色 | `origin=(-2.467078688,-1.003507829,-2.271044895)`，体素 0.02，格 `(131,68,130)` 聚合 25 个支持样本。点云零基行 121,912 / 235,189，均值 `(0.161269762,0.369571743,0.334362242)`，融合颜色 `(0.669803917,0.316549033,0.344627440)` |
| 初始化行与参数 | `asset/train/init_indices.npy[5647]=121912`。减中心 `(0.124511746,-0.078116349,0.230188241)` 除 1.766090715 得均值 `(0.020813214,0.253490984,0.058985643)`。3 个邻点距离均方根给各轴 `σ=0.013671550`、log σ≈−4.292438。alpha=0.10、logit≈−2.197225。SH DC=`(0.601939215,-0.650316746,-0.550781385)`，高阶 15×3 为零。按 seed 42 的首个 Torch CPU 随机数组复算初始 wxyz=`(0.837746978,0.033062696,0.867023408,0.489364505)`，单位化后见 JSON |

**进入训练。** `scripts.truck.appearance:inputs` 加载点云、帧序和缓存，把中心和尺度变到归一化系，抽样 40,000 行，写 `init_indices.npy`。 `recon.gaussian.render:initialize` 建 `means[N,3], scales[N,3], quats[N,4], opacities[N], sh0[N,1,3], shN[N,15,3]`。 `recon.gaussian.train:train → render` 将 `c2w` 求逆作为 view matrix，gsplat 按深度和不透明度混合，外观损失为 `0.8·L1+0.2·(1−SSIM)`。深度项比较渲染与可信先验的逆深度相关，配合轴比限制。 `schedule` 设 SH 进阶与增密窗口，`BaselineStrategy.step_post_backward` 更新梯度统计并触发分裂、复制和裁剪，优化器也改变中心、大小和透明度。初始化行只描述训练起点，最终写 PLY 时拓扑与索引已经改变。D 从 40,000 到 1,117,101 个高斯，15,000 步同排程快照下 31 张开发图均值 18.17→19.03→19.77 dB（2k/4k/15k）。

**打开与操作。** 相邻图 89 的圈与世界点体素散点见原教学图。执行实践 A 的两段复读命令，会在历史深度不改动的条件下复算行号和 RGB。观察 Truck 固定相机 248 的高不透明近景遮挡。强像素一致性和强透明度分别可能来自错误相机或遮挡表面，带着这些提醒进入固定相机和独立扫描评价。**理解题：为什么输出体素色与原像素色不一样？哪一步让最终高斯行无法映回原始点行？**

[实际 RGB 源帧和初始旋转](pixel_source_trace.json) · [完整 K、c2w、邻帧和体素回执](../../../phase4/2026-12-08/teaching/pixel_trace.json) · [Windsor 三栏图](../../../phase4/2026-12-08/teaching/pixel_trace.png) · [实践 A](hands_on/A_pixel_to_gaussian.md) · [Truck 训练检查点](../../../../reports/truck_refined/figures/truck-training.jpg)

## 4. 评价、导出和静态碰撞面怎样分工

**直觉和位置。** 同一幅图好看、空间表面准确、软件完整重开，是三套测试。固定相机看未知视角的外观，静态网格和独立扫描对照几何，实测射线与动力学运行检验另外的空间和运动问题。

**路径、分母和报错判别。** `scripts.truck.run_arm → appearance:main → evaluate` 用冻结姿态和内参在 640×357 网格渲染；31 张各有 228,480 有效像素，SSIM 每图 218,610 窗口中心；先逐帧算、再等帧汇总。PSNR `=10 log₁₀(1/MSE)`，SSIM 看局部亮度结构，LPIPS 使用特征距离。D 的 PLY 重开均值约 19.77 dB、0.7604、0.1799。第 248 图 11.36 dB，alpha 仍全高，23.67 s 附近的漫游也可见灰色浮团。按 `video/per-frame.csv` 查相机插值段，以邻帧变化辅助定位。通用路线 `recon.evaluation.evaluate:evaluate` 可另算对齐后结果，固定相机报告需保持相机原值、划分和分母。

**文件交接。** `recon.io.export:export_scene` 将归一化 Gaussian 与点云还原工作系，写出保留 SH3 的 `gaussians.ply`、`cloud.ply`、`cameras.npz` 和 `scene.json`。 `appearance reload → fit_scene.load_export` 回读完整 PLY，固定 31 帧的最差平均绝对通道差为 0.000764 个 8 位级。通用读回 `recon.io.scene:load_scene → read_gaussians`。 `viewer.tools.prepare_web` 依据 scene 元数据产生 `scene-web.json` 和量化 SPZ，浏览器按 W 移动相机，V 切换点云，进度条跳播。另一路 `surface_asset:build` 从训练深度和支持掩码调用 Open3D TSDF，0.025 工作单位体素、0.10 截断，连通去噪和简化后落 `collision.obj` 与 `surface.ply`。D 的 OBJ 有 119,999 面与 13,973 条边界边。留出射线命中 209,128/298,220。用训练中心拟合工作系至激光系 Sim(3)，固定官方激光裁剪和 200 万样本网格后，5 mm 双向 F-score 为 21.32%。真实缺测处保留开口。

**实操和下游。** 打开原图／渲染对照、切到最差帧 248，接着看 OBJ 的射线图并切换 PLY，记录同一物体的外观、表面和未覆盖处。下面用不启动 GPU 的命令读出导出约定。下一节的机器人用已测的占据、接触面和米制尺度。**理解题：D 的百余万高斯、119,999 个三角面和 209,128 条命中分别在验证什么？**

```bash
W=../fly2twin_work
head -n 41 "$W/truck/runs/D-vggt-15000/export/scene.json"
head -n 15 "$W/truck/runs/D-vggt-15000/surface/asset.json"
```

[第 248 帧诊断](../../../../reports/truck_refined/figures/truck-fixed-248.jpg) · [Mesh 静态碰撞实验](../../../../reports/truck_refined/geometry.md) · [原离线交互手册](../../../../reports/truck_refined/truck-handbook.html) · [评价实践 C](hands_on/C_metrics_and_geometry.md)

## 5. LiDAR 和 IMU 如何生成一条带位姿的世界射线

**直觉和位置。** 移动中的扫描仪在一包里测得不同时间的回波。每点要用自己的时间取姿态，相当于把点与整个相机链的 rolling 时间问题分开。地面高度和自由空间将持续使用传感器原点。

**真实输入与调用。** 九楼的 Phase II 入口 `M6_navigation/reproduce_s20.sh` 读冻结高激励 `raw.bag` 与配对 FAST-LIO 的 `records/consumer_topics.bag`。FAST-LIO 上游本地源码的 `laserMapping.cpp` 通过 `sync_packages → p_imu->Process → IMU_Processing.hpp:UndistortPcl` 传播 IMU 和点去畸变，`update_iterated_dyn_share_modified` 做点到局部地图约束更新，`publish_odometry` 输出 `camera_init ← body`。 `read_recording.py:run → read_packet/valid_returns/read_odometry/point_poses` 用已解的逐扫描位姿重新放置原始点。记录器保留整数 ns，点用 `timebase+offset`，相邻里程计间隔 ≤120 ms 才用线性平移与 SLERP。同点时刻和扫描线优先保留最近有限回波，再检查 tag、扫描线和 0.5–20 m，按相位步长 5 抽点。900 包、17,985,792 原点中 14,254,934 个通过有效筛选，2,841,690 个得到位姿。点在 LiDAR（米制 XYZ），相机系 `camera_init` 名称来自 FAST-LIO，轴向由解算器定义。重力校平、按地面平移后得到右手 Z-up 米制地图。记录保存 `origins[M,3], endpoints[M,3], packet_index[M]`、`pose_stamp_ns[897]` 和 `lio_xyzw[897,4]`。

**完整的实际样本 B。** 下面的数字由从 bag 定位的消息和历史射线输出共同复核。 `recording/packets.csv` 第 107 个零基包、ROS 序号 11544。bag 写入 ns 为 1785322328608126440、Header 为 1735727270900153875、timebase 为 1735727270900153860。第 18,950 个原始点偏移 94,747,986 ns，设备点时刻 1735727270994901846 ns。两条 `/Odometry` Header 1735727270900138855、1735727271000459671 得插值权 0.944599484。x/y/z 平移插值和四元数 SLERP 使用实际包的 [103,104] 两行。

`X_lio=R_lio,imu(t)(R_imu,lidar X_lidar+t_imu,lidar)+C_lio,imu(t)`。九楼冻结配置 `R_imu,lidar=I`，平移 ((-0.011,-0.02329,0.04412)) m。从 (X_{lidar}=(3.545000,4.153000,-0.339000)) 得 (X_{imu}=(3.534000,4.129710,-0.294880)) m，`camera_init` 空间端点 ((5.539596,-7.708627,2.520393)) m。重力旋转后，端点 ((5.885332,-7.699816,-1.593153))，加 Z 偏移 1.531384935 m 后，落到 `rays.npz` 行 342,685 和世界坐标 ((5.885332,-7.699816,-0.061768)) m，射线原点 ((0.675123,-7.050769,1.475052)) m。原点通过同一个变换链应用 `X_lidar=0` 得到。实际 float32 输出与该计算一致。

**打开、实操和失败。** 打开真实轨迹占据图和 [逐点回执](lidar_ray_trace.json)。实践 B 命令同时重跑原始 JSON 校核和地图上的单条射线。把录制时间当点时刻会错开历元，SLERP 的夹窗会失败。九楼校平用同一录制后段 200 个 FAST-LIO 重力状态中位数，原解算器估计具有模型约束。后续投影仍保留现场地面坡度。**理解题：射线从哪个三维点开始？为什么单独转换端点不能恢复可通行证据？**

[九楼米制来源和路径报告](../../../phase2/2026-12-01/M6_navigation/M6_metric_navigation_scene.md) · [历史坐标链](../../../phase5/2026-12-08/P0_robot_patrol/scene_coordinate_audit.md) · [实践 B](hands_on/B_lidar_to_patrol.md)

## 6. 射线怎样改变三态栅格、膨胀和 A*

**直觉和位置。** 点云只证明哪里有返回。地图要许可轮胎通过，还需验证地面支撑和机体高度范围的自由空间。部分穿过射线的空体素可以累加证据，遮挡后方继续保持 Unknown。

**输入、阈值和产物。** 历史 `build_occupancy.py:run → fit_floor → endpoint_evidence → ray_evidence → floor_evidence`。适应网格原点 ((-4,-13,-0.4)) m，10 cm 体素，形状 (210×180×40)。先统计不同包的端点，再以 `sensor+0.50·direction` 起步，回波前保留 5 cm，沿实际体素边界遍历，遇已确认首个占据体素停止。端点 2 包以上为 Occupied，有任何端点的格不接受自由票，只有穿过且三包以上才记 Free。其余 Unknown。写 `state,hit_frames,free_frames:[210,180,40]`、地面标量 `floor_model_z_m[210,180]` 和重复支持包数。地面坡度约 0.481°。Phase V `prepare.py:project` 要机体覆盖的 voxel 都 Free 且地面重访至少两包，有 Occupied 覆盖就设为 Occupied；`terrain` 计算局部坡度、P90–P10 粗糙度、高差代理和净空。缺测保留 NaN。

**用同一条真实射线观察状态。** 行 342,685 给同一包支持的自由票可重跑。格 (90,53,5) 中心 (5.05,−7.65,0.15) m，端点 0、累计 26 自由包，该射线单跑 +1。格 (98,53,3) 是本条末端落格，累计 10 端点包，Occupied，因接近地面又提供接触支撑。格 (90,53,39) 的两种包计数皆为零，保留 Unknown。Phase V 的旧闭环第一段 `[87,53]→[126,53]` 使用 (90,53) 及 (98,53)，这两列在旧机体投影均为 Free。多个支持包已足够通过，单条射线记录表达的是证据贡献。

**Phase VI 近地层与路径。** `near_floor.py:refine` 对原 posed rays 在距地面 −0.05 至 0.20 m 重新统计点端与射线支持，Z 按 0.025 m 分层，在原 10 cm XY 网格共享姿态和地图原点。 `prepare.py:run` 从接触层、近地自由带及历史投影合成 `costmap.npz`。例如 (90,53) 保持 Free，近地自由层 3–9 分别 11/15/13/14/13/11/14 包，细网中心合格。(98,53) 投影仍 Free，细网中心受周围阻塞格及膨胀限制拒绝。 `Field` 使用机器人实物几何外接半径 0.134 m 及 0.120710678 m 保守余量，2 cm 规划格上先测直接段，否则调用 `plan_routes:astar` 搜索，`segment` 再以 5 mm 步长检测与格方形距离并扣除采样误差。已知旧闭环的最小外形净距下界 −0.1365 m，需改路；新闭环四角 ((4.89,-7.51),(6.01,-7.51),(6.01,-6.89),(4.89,-6.89))，长度 3.48 m，规划外形净距下界 0.13220 m。从新闭环第一段到 (90,53) 格心距离 0.140 m，到该格方形边界 0.090 m，外接圆半径为 0.134 m，扫掠范围盖过部分格。保留其余格、将该整格置 Unknown 后复算，第一段外形净距从 +0.1535 m 变成 −0.0465 m，不能通过。单独删掉这一条射线再跑近地统计，只改变 1 个端点 bin 和 5 个自由 bin。(98,53) 的接触层 bin 2 从 4→3 包，近地自由层 bin 3 从 16→15 包，(90,53) 的近地层仍有独立包支撑。该射线贡献了真实表面和自由证据，单射线丢失在这次复算中仍可保有关键格。 [相交、移除射线及 Unknown 对照](lidar_ray_plan.json)

**TUM 对照与检查。** Freiburg1 入口 `tum_rgbd:associate/read_depth/projective_samples → tum_rays:run` 关联 16 位 PNG 光轴深度（有效值除 5000）、RGB 和动捕姿态。362 张训练、91 张留出，扫描用途来自 3,374,777 条 RGB-D 射线。搭配同一近地逻辑，九楼原 5,159 个 Free 格变为 3,877，TUM 原 583 个 Free 格变为 380，网格单元边长 0.10 m，面积 0.01 m²。在图上放大路线两侧，挑一个 Occupied、一个 Unknown 拒绝目标查看与新矩形关系。**理解题：为什么 (98,53) 投影 Free 却不能安全地作为机器人中心？**

```bash
W=../fly2twin_work
head -n 50 "$W/phase6_20261208/p1_plan_02/planning_receipt.json"
```

[历史墙面和地板证据](../../../phase2/2026-12-01/M6_navigation/figures/floor9_occupancy_paths.png) · [TUM RGB-D 尺度与留出](../../../phase2/2026-12-01/M6_navigation/tum_metric_scene.md) · [Phase VI 近地规划源码](../../../../scripts/phase6/scenes/prepare.py) · [新闭环证据](/home/dongxianghong/projects/fly2twin_work/phase6_20261208/p1_plan_02/experiment.json)

## 7. 从路径种子到刚体接触和状态反馈

**直觉和位置。** 路线存的是期望中心位置。轮子要产生真实滚动，控制器先读取当前底盘姿态和速度，再依目标轨迹发出角速度。前一节的 Unknown 保护层也约束下一步制动。

**输入、力学模型和调用。** 本阶段 `dynamics/run.sh scene` 将坐标已审计的场景 USD、`p1_plan_02/experiment.json`、`costmap.npz`、模型与控制参数交给隔离的 Isaac Sim 5.0.0 CPU PhysX。 `physics.py → scene.build_stage → robot.write_model` 按 ROBOTIS TurtleBot3 Burger URDF 建立真实刚体、质量与惯性、左右两个转动关节，以及一颗参数另记的被动后支撑。模型总质量 1.001733 kg，轮距 (b=0.16) m，半径 (r=0.033) m，PhysX TGS 步长 1/120 s。阻尼驱动每轮限制 0.07 N·m，地面、轮胎、后支撑摩擦来自仿真配置。相同模型和配置用于 TUM。平地掉落/静置、2 m 直行、两向转弯、闭环和接触矩阵共 24/24 通过。例如 2 m 直行首例终点误差 0.014616 m，1,282 个跟踪样本的 RMSE 为 0.000551 m。 [模型生成和惯性](../../../../scripts/phase6/dynamics/model_source.py) · [实际关节与物理配置](../../../../scripts/phase6/dynamics/controls.json) · [平地矩阵](/home/dongxianghong/projects/fly2twin_work/phase6_20261208/p0_matrix_02/physx_execution.json)

**物理闭合通路。** `CaseRun.follow → Controller.turn/drive → CaseRun.step` 从工作系米制 `waypoints_xy_m[M,2]` 和当前底盘 `(x,y,yaw,velocity)` 计算 `(v,ω)`。先用 `MapGuard.predict` 检查制动路径，到阈值则停车。 `Controller.issue` 加速度限幅后，依 `(v−bω/2)/r`、`(v+bω/2)/r` 生成左右轮目标（rad/s）。 `set_dof_velocity_targets` 发目标，`simulate/fetch_results` 推进刚体动力学。 `observe` 回读 `get_transforms/get_velocities/get_dof_velocities`， `Contacts.receive/at_tick` 按碰撞体与 link 分类，力以法向冲量/步长估计。 `Evidence.record/summarize` 记录轨迹横向误差、末端误差、地图外形净距、轮滑代理与碰撞事件。后者按连续碰撞样本合为一件，轮滑代理以轮周速度与底盘刚体推算的轮处速度之差构造，可超过 1。 [控制器](../../../../scripts/phase6/dynamics/controller.py) · [刚体步进](../../../../scripts/phase6/dynamics/runner.py) · [遥测和分母](../../../../scripts/phase6/dynamics/telemetry.py)

**样本 B 的实际运动。** 九楼 `p1_exec_01/trajectory_closed_loop.csv` 首段第 204 个物理步，1.700 s。此步底盘中心 `(5.049596,−7.510051,−0.051149)` m，经过 (90,53) 方格旁的外接圆扫掠。速度命令 `v=0.19999998` m/s、`ω=0.00107694` rad/s，左右目标 6.057995/6.063216 rad/s，实测 6.082605/6.079953 rad/s。该步接触表 9 条接触点记录，3 个支撑 link、总地面法向力 9.832867 N、障碍冲击力 0 N。右轮第一条接触位置 `(5.047822,−7.599020,−0.061388)` m，法向冲量 0.028660 N·s。整条路线执行 3,550 步、跟踪样本 3,352、RMSE 0.009383 m、闭合误差 0.012781 m、最小外形地图净距 0.145246 m，3,472/3,472 个稳定后样本有支撑，0 碰撞步、0 碰撞事件、0 保护停车。 [样本运动回执](lidar_ray_plan.json) · [九楼执行回执](/home/dongxianghong/projects/fly2twin_work/phase6_20261208/p1_exec_01/physx_execution.json)

| CPU PhysX 闭环 | 规划长度 m | 跟踪 RMSE m（样本） | 闭合误差 m | 扫掠净距 m | 接触、碰撞 |
| --- | ---: | ---: | ---: | ---: | --- |
| 九楼 P1 | 3.48 | 0.009383（3,352） | 0.012781 | 0.145246 | 支撑 3,472/3,472，0 碰撞事件 |
| Freiburg1 P2 | 0.52 | 0.010592（1,572） | 0.017419 | 0.145801 | 支撑 1,692/1,692，0 碰撞事件 |

TUM 的正向碰撞对照记录 2 个碰撞样本、1 个事件，故障注入的接触可被当前回读捕获。九楼环的两轮滑移代理 P95=0.712（6,572 轮样本），TUM 环 P95≈1.017，短距离转弯与轮地摩擦仍需按阶段检查。固定地图的闭环由真实状态反馈给控制器。另一个九楼物理场景用运行时的仿真射线对临时障碍做检测与更新。仿真扇形 61 束、10 Hz，连续 210 次共 12,810 束。1.400 s 首次检测有 5 束、检测距离 0.522840 m。1.9667 s 停车并重规划，0 碰撞事件。真实 S20 射线在离线建图阶段提供数值证据。 [TUM 执行回执](/home/dongxianghong/projects/fly2twin_work/phase6_20261208/p2_exec_01/physx_execution.json) · [运行时仿真射线记录](/home/dongxianghong/projects/fly2twin_work/phase6_20261208/p1_exec_l2_02/live_events.json)

**打开与实操。** 在九楼展示页选 `closed_loop`，播放并定位 1.70 s，检查轨迹与路线，以及两侧实时轮速、支撑和障碍接触读数。若要画完整曲线，读取 `trajectory_closed_loop.csv` 与 `contacts_closed_loop.csv`。用实践 B 命令从旧原始点复算到这一条命令；对比 TUM 较短的闭环和正向障碍接触。若出现地图 Unknown 或失去净距，查看 `termination` 和实际轨迹，再决定调整路线几何或采集覆盖。**理解题：相同轮目标下，为何九楼和 TUM 的末端误差与滑移代理可能不同？**

[九楼交互实测](/home/dongxianghong/projects/fly2twin_work/phase6_20261208/p1_view_02/index.html) · [九楼 MP4](/home/dongxianghong/projects/fly2twin_work/phase6_20261208/p1_view_02/patrol_demo.mp4) · [TUM 交互实测](/home/dongxianghong/projects/fly2twin_work/phase6_20261208/p2_view_02/index.html) · [实时射线与重规划](/home/dongxianghong/projects/fly2twin_work/phase6_20261208/p1_l2_view_02/index.html) · [实践 B](hands_on/B_lidar_to_patrol.md)

## 历史参考与学习记录

Truck 长教程中的实验数字和插图仍可查。12 月 1 日的微型教学保留轻量重放，Phase II 的课表和 M7 通路保留选帧的完整日志，Phase IV 三个专题保留实际像素和监督对照。Phase V 的十个模块可按需要查术语，三个实践的本轮入口集中于 [学习进度](learning_dashboard.md)。

[Truck 正式教程](../../../../reports/truck_refined/tutorial.md) · [Sprint 微型通路](../../../sprints/2026-12-01/pipeline_walkthrough.md) · [Phase II 教学索引](../../../phase2/2026-12-01/teaching/README.md) · [M7 视频全流程](../../../phase2/2026-12-01/M7_raw_video/M7_raw_video_full_pipeline.md) · [Phase IV Windsor](../../../phase4/2026-12-08/teaching/module_windsor.md) · [Phase IV outdoor1](../../../phase4/2026-12-08/teaching/module_s20.md) · [Phase IV 深度监督](../../../phase4/2026-12-08/teaching/module_depth_supervision.md) · [Phase V 十模块和三实践](../../../phase5/2026-12-08/P3_teaching/curriculum.md)
