# M7 · Windsor silo 从原始视频重建

## 素材与视频身份

Truck 官方原视频端点返回 `Google Drive - Quota exceeded` HTML，改用 SkySplat 作者教程提供的 Windsor silo 公开连续无人机拍摄素材。原作者将 MP4 作为 COLMAP 的输入。实际下载的是作者提供的 H.264 文件，封装标识为 `Lavf61.7.100`。文件 **1,260,154,527 字节**，SHA-256 `577496bc26d2558b230faa479db9119b1cddf7452d91cf6eeddcf375241a302`。FFprobe 报告 **3840×2160、24 fps、time base 1/12288、141.667 秒、3,400 帧**，8-bit BT.709。 [作者发布页](https://skysplat.org/docs/skysplat-blender-walkthrough/) · [源文件](https://skysplat.net/DJI_20250731122012_0009_D_windsor_silo_new_small.mp4) · [下载和编解码身份](source_manifest.json)

PyAV 完整读取 3,400 张非损坏显示帧，从 PTS 0 至 1,740,288。全片按 176 个等 PTS 区间分箱，对每帧 384×216 灰度图计算拉普拉斯方差，保留每箱最大值。FFmpeg 用同一帧号表提取 176 张 **1280×720** JPEG。在 `select` 之后读取 `showinfo`，逐项核对所有入选 JPEG 的 PTS 与 PyAV 完整解码表一致。源画面开头、约中点和末尾的入选位置为原帧 18、1704、3380，对应 0.75、71.00、140.83 秒。 [完整候选表](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m7_video_01/extract/candidates.csv) · [三个实拍分箱](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m7_video_01/extract/first_middle_last.jpg) · [逐帧清单](frame_manifest.csv)

首次选帧命令的 176 项平坦加法表达式超出当前 FFmpeg 的解析能力。重试沿用完整 PyAV 扫描缓存，将同一组帧号谓词重写为平衡表达式，还保存了 FFmpeg 自己的 PTS 复核输出。两次运行都保留相互独立的日志。第一次 VGGT 启动缺少已存在的 `huggingface_hub`，恢复方式为给深度子进程启用既有的固定依赖路径。 [选帧失败日志](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m7_video_01/extract.log) · [选帧恢复日志](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m7_video_01/extract_retry.log) · [深度恢复日志](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m7_video_01/asset_logs/depth-cuda.log)

## PTS、相机和视差

预先把原 176 个选帧每第八张分到固定开发留出。增量 COLMAP 4.2.0 CPU 从共享 `SIMPLE_RADIAL` 注册 **176/176**，一个模型，**53,541** 个稀疏点，注册检查无跳变。通过去畸变得到 **1253×704** `PINHOLE` 图像，`fx=fy=946.629 px`。优化和稀疏几何可见全部输入图，第八张留出只从深度和 Gaussian 外观训练排除。输出中 **154 张训练、22 张固定开发**，留出身份沿原选帧索引保存。源到工作空间让训练观测的正 camera-z 中位为 2.0，应用正比例与平移，保留相机右、下、前坐标约定。独立计算 361,722 个正深度训练观测，重投影中位/P90 为 **0.374 / 1.127 px**，重算和 PyCOLMAP 的最大分量差为 4.55e−13 px。 [相机运行](camera/sfm.json) · [标定](camera/calibrations.json) · [相机和像素复核](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m7_video_01/prepared/observation_reprojection.json)

本片的实际 PTS 步长恰为 512 tick。计算分箱、选帧和漫游时直接保存并使用 PTS 和它的有理时基；对于不同视频，VFR、起始 PTS 和时间编辑都可能令 `frame_index / fps` 与真实呈现时间不同。均匀时间箱只是分配时间预算。175 对最终相邻机位的实际 PTS 间隔为 **0.042–1.583 秒**，工作坐标基线为 **0.00023–0.24113**，路径投影也有多次绕行重叠。清晰度度量单幅图像纹理。共享稀疏轨迹的相邻中位光线夹角测得 **0.005°–7.512°**，中位 1.976°，需要两台相机和共同观测，能补充清晰度未包含的视差数量。 [PTS、轨迹和视差图](camera/pts_trajectory.png) · [175 对数据](camera/adjacent_pts_geometry.csv)

## 深度、窗口尺度与点云

使用公开 VGGT-1B 原版相机与 DPT 深度头，源码 `a288dd0f14786c93483e45524328726ab7b1b4ce`，权重 `860abec7937da0a4c03c41d3c269c366e82abdf9`，完整 SHA-256 `f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e`。该路径使用原版 VGGT-1B 的本地窗口 camera-z，与默认 Omega 是不同的模型和检查点。训练图按 `16/12/4` 首窗、新增、重叠策略分为 13 窗，网格为 **392×224**，聚合器 BF16、头 FP32。实际深度推理墙钟 16.22 秒，逐窗最大分配约 3,174 MiB。 [本轮窗计划](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m7_video_01/depth_bf16/windows.json)

对 13 窗分别拟合 SfM 轨迹尺度，12 窗有可用轨迹锚，12 条相邻重叠边全可用；剩余一窗通过共享光深约束连到有锚的窗。所有窗的正尺度在 **2.026–2.569**，最大的共享 log-scale 残差为 0.02656。融合仅读取训练图，5.06 秒覆盖 **154/154** 训练槽，全部 22 个留出槽无深度。两视图一致性接受 **1,607,065 / 1,661,131** 个步长 2 候选（**96.75%**），最终融合点云 **235,189** 点。支持率是当前相机、预测和阈值之间的自一致性。 [尺度残差](depth/scale.json) · [融合记录](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m7_video_01/fusion/report.json) · [同帧深度和融合对照](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m7_video_01/fusion/depth-fusion.png)

## Gaussian、留出评价与独立重新打开

以 40,000 个融合初始化点开始，在 512×288 网格对 154 张训练图执行 **2,000 次 gsplat 更新**，RGB 之外使用逆深度相关损失和各向异性项。实际训练内核 20.24 秒，每张训练图访问 12–13 次，GPU 分配峰值 0.988 GiB，最终 **662,865** 个 Gaussian，完整导出 SH3 PLY。去畸变后 882,112 个像素全部具有原图双线性支持，评分沿用完整 512×288 栅格，每张 147,456 个有效像素和 139,556 个 SSIM 中心。 [训练结果](asset_receipts/train_stats.json) · [去畸变网格核验](camera/undistortion_domain.json) · [完整 Gaussian PLY](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m7_video_01/asset/export/gaussians.ply)

另起进程重开导出的 PLY，对 **22/22** 张固定开发图按原相机和内参渲染，平均 **23.844 dB PSNR、0.76356 SSIM**。与检查点渲染的逐帧最坏平均 8-bit 通道差为 0.00061。再从保存的渲染 PNG 独立重算各图分数，PSNR 最大差 0.00436 dB，SSIM 最大差 0.000412。最低 PSNR 为原帧 2623 的 19.426 dB。其红色筒仓主体和草地边缘可见，帧顶远景明显过平滑，树和道路交界处的高误差在对照图上最集中。 [留出逐帧分数](asset_receipts/fixed_views.csv) · [最差视角对照](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m7_video_01/asset/evaluation/ply/2623-pair.jpg) · [完整输入到深度、融合、留出评分溯源](frame_lineage.csv)

## 漫游与碰撞表面

直接重开完整 PLY，按训练图原始 PTS 插值渲染 **640×360、24 fps、720 帧、30 秒**。前 24 秒沿原采集轨迹，后 6 秒在中段测试最大 0.159 工作单位侧移。解码回读确认全部 720 张，输出文件为 H.264。诊断图按时间展示 RGB、alpha 和渲染深度，近处红筒仓在左右绕行和侧移时持续可见。远处树线和开阔地纹理相较原始视频更模糊。 [实际漫游视频](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m7_video_01/asset/video/walkthrough.mp4) · [漫游诊断](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m7_video_01/asset/video/diagnostic.jpg) · [漫游回执](asset_receipts/video.json)

TSDF 只融合训练机位多视图支持通过的 6,452,113 个深度像素，体素边长 0.025、截断 0.10 工作单位。重开 PLY 表面和碰撞 OBJ 均为 **116,346 面**；OBJ 含 62,852 顶点、131 个分量、11,094 条边界边，零退化面和零非流形边。22 台开发相机的完整网格射线命中 **80,858 / 120,736（66.97%）**，中心窗口为 84.48%，上部为 13.08%。这些量度评价固定相机下的表面观察覆盖，场景物理尺度未标定，网格供静态碰撞导入和射线查询。 [表面 PLY](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m7_video_01/asset/surface/surface.ply) · [碰撞 OBJ](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m7_video_01/asset/surface/collision.obj) · [碰撞回执](asset_receipts/surface.json)

最终检查重新读取 235,189 个融合点、662,865 个有限 SH3 Gaussian、两个三角网格和所有相机，确认注册帧 PTS、姿态和内参逐数组等于冻结文件。留出缓存 22 槽全部为零，训练访问和等于 2,000。 [独立重开回执](independent_readback.json) · [完整复跑命令](reproduce.md)

## 网页展示和复核路径

本机展示已开启。主页的“打开交互模型”进入高画质模式，软件渲染浏览器可选相邻的预览入口。用 `W` 测试移动、`V` 切换点云，使用视频进度条查看采集路径和侧移段。软件 WebGL 独立验收实际下载 **12,012,190 字节高画质 SPZ**，下载 SHA-256 与导出回执一致。浏览器成功显示全部 662,865 个 Gaussian，按键改变参考机位约 0.079 工作单位，并切换到从 PLY 读入的点云。30 秒视频在第 10 秒 seek 后正确解码，HTTP Range 实测返回 206。初次浏览器探针遇到项目默认软件渲染保护，显式启用软件模式后完整通过。 [本机展示](http://127.0.0.1:8766/index.html) · [HTML 文件](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m7_video_01/showcase/index.html) · [浏览器验收](asset_receipts/browser.json) · [实际交互截图](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m7_video_01/browser_verified/gaussians.png)

从每张原始图的 PTS 可查其原始 JPEG、准备后的 RGB、相机索引、冻结数据划分和深度窗。22 张开发图还记录 PLY 重开分数和独立 PNG 复算结果。输出资产指纹在独立重开回执登记。 [逐帧溯源](frame_lineage.csv) · [阶段日志和资源回执](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m7_video_01/asset_logs)
