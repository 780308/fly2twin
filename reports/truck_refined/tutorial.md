# 从 251 张照片重建 Truck

这份教程跟着正式交付的 **D-vggt-15000** 走一遍。D 用增量式 COLMAP 求相机，用公开原版 VGGT-1B 预测深度，再用 Fly2Twin 融合点云、用 gsplat 训练高斯。验收通过后直接交付 D 的 15,000 步结果，登记为 E。下文沿着「照片 → 相机 → 深度 → 融合点云 → 高斯 → 验收与导出」解释各步原理，末尾附有复跑命令。各图均取自这次实验。[Truck 结果总览](README.md) · [正式选型记录](closure.md)

## 1. 从照片找视差，并冻结评价划分

![从 Truck 的 251 张原始输入抽出的顺序接触表](figures/truck-capture.jpg)

从左到右逐行看。相机绕过车尾、车侧和车头，有时贴近车斗。先在第 1 张和第 15 张认出同一块木板、后轮和地面的井盖，再看它们与远处树木的相对位置怎么变化。这就是重建所需的视差。同一区域需要被不同位置的相机拍到，视角之间还得有足够重叠才能匹配。车窗反光、树叶和距离较远的背景容易产生匹配错误。[原接触表](../../../fly2twin_work/data/prepared/D/contact_sheet.jpg)

A、B、D 使用 Inria 处理包中逐字节相同的 251 张 979×546 JPEG，按文件名给出帧号 1–251。每八张取第八张作开发图，共 31 张（8、16、…、248），其余 220 张用于深度预测和外观训练。稀疏 SfM 用全体 251 张图求相机，包括开发图，所以后面的外观评估是**已知固定机位下的留出 RGB 评价**。重做时先保存帧表与哈希，确保同一个 ID 始终对应正确的照片、内参、位姿和划分。[D 帧表](../../../fly2twin_work/data/prepared/D/frame_map.csv) · [冻结划分](../../../fly2twin_work/data/prepared/D/selection.json) · [输入下载与校验](data.md)

## 2. 求相机，分别检查重投影和整条轨迹

SfM（运动恢复结构）先从相邻和回访图像中找 SIFT 特征、匹配并剔除不符合双视图几何的配对，再用多视图观测三角化稀疏点。重投影优化同时调整三维点和相机。内参矩阵 K 描述焦距和主点，`c2w` 把相机坐标变到工作坐标。相机坐标的三轴指向图像右方、下方、镜头前方。

![D 的第一张照片上叠加源观测和三维稀疏点投影](figures/truck-reprojection.jpg)

**先核对像素。** 黄色圈是图像特征的观测，青色点是对应稀疏点投回来的位置。放大车斗木板和尾门边缘，圈点通常重合。D 的 200,461 个训练观测中，重投影误差中位为 0.371 像素，P90 为 1.074 像素。D 在 979×546 网格上求针孔相机，导入时把 COLMAP 从 0.5 起算的像素中心换成从 0 起算。A 的公开相机原先对应 1957×1091，还须按实际宽、高比例分别缩放，再做像素中心换算。把内参和重投影一起检查，能抓到主点偏半像素、图像缩放或位姿方向填错等问题。[D 原分辨率叠图](../../../fly2twin_work/data/prepared/D/reprojection/000001.jpg) · [重投影统计](../../../fly2twin_work/data/prepared/D/observation_reprojection.json) · [A 的网格适配](data.md)

![A、B、D 的相机路径、逐帧光轴角度和三个跳变处的实拍照片](figures/truck-sfm.png)

**再核对走位。** A 是公开相机基准，B 是同一批图经 GLOMAP 全局映射所得。B 注册了全部 251 张图，重投影中位误差也只有 0.358 像素。轨迹图显示 B 在 69→70、109→110、226→227 跳转了约 149°、169°、153°，底下的实拍照片只发生小幅变化。D 固定 B 的验证后匹配库与主点策略，换成增量式 COLMAP，三处转角恢复到约 2.24°、9.86°、9.37°。导入阶段应同时查看局部叠图和整圈轨迹。[完整轨迹图](../../../fly2twin_work/truck/frontend_comparison.png) · [求解器对照和命令](frontend.md)

## 3. 把 SfM、窗口预测与训练放进同一套坐标

**工作坐标。** 单目照片可以恢复形状比例。只把场景与所有相机平移量放大同一倍数，照片投影看起来相同，因此实际米制需要现场量测或独立参考。D 先从稀疏点和相机中心减去训练相机中心的逐轴中位数，再乘 0.69993，把训练稀疏观测的正向光轴深度中位数从 2.85743 映射到 2 个工作单位。相机旋转和 K 沿用。A 用相同规则得到自己的系数 0.70293。[D 源坐标与工作坐标变换](../../../fly2twin_work/data/prepared/D/source_to_work.json)

**窗口坐标。** VGGT-1B 一次读入多张 RGB，输出这批照片的相机和每像素的光轴深度 `z`、置信度。先用 A 的 4 张和一个 16 张窗口验证模型、518×294 输出网格和有效值，正式运行再让首窗用 16 张，后续每窗新增 12 张、复用前窗 4 张。18 窗合计输入 288 次，共覆盖 220 张不同训练图。原始预测通过图像哈希、窗口顺序和模型版本检查后在 A、B、D 之间复用。每组再各自根据 SfM 相机计算尺度。深度模型只处理训练图，31 个开发图的对应缓存槽为零和 `false`。[探针实测与权重](depth.md) · [D 深度计划](../../../fly2twin_work/truck/D/depth/vggt-1b/windows.json) · [独立窗口与留出复核](../../../fly2twin_work/truck/D_review_vggt/protocol.json)

![D 的 18 个深度窗口的尺度系数与轨迹拟合残差](figures/truck-window-scale.png)

在图左查看每窗的乘数，在右查看估计相机与 SfM 轨迹的拟合残差。求乘数时用本窗的相机移动幅度提供工作尺度，再用相邻窗口共同预测的四张图约束同一像素的深度应一致。例子是 K000 的预测 `z` 乘 4.1472 后进入 D 的工作坐标。18 窗系数范围为 2.0032–4.3554，右图的残差也是工作单位。实操时从 `scale.json` 查 `constrained`、`trajectory_prior_used` 和重叠边残差。如果一个窗口接不上有尺度约束的轨迹，先核对相机跨度、重叠帧 ID 和深度单位。[原窗口尺度图](../../../fly2twin_work/truck/teaching/D-vggt/window-scales.png) · [18 窗与 17 条重叠边](../../../fly2twin_work/truck/D/fuse/vggt-1b/scale.json)

**训练坐标。** gsplat 为数值稳定另将高斯中心和相机平移量按训练相机的中心、半径归一化。保存完整 PLY 时还原工作坐标。场景文件同时保存训练系到工作系的变换和单位。激光的米制相似变换另存，供最后的几何评价或对齐使用。[训练配置](../../../fly2twin_work/truck/runs/D-vggt-15000/train/config.json) · [导出场景坐标](../../../fly2twin_work/truck/runs/D-vggt-15000/export/scene.json)

## 4. 反投影和跨视图过滤，得到初始化点云

从训练图第 1 帧取一个像素 `(u,v)`，用匹配 518×294 深度网格的 K，把它变为 `z · K⁻¹[u,v,1]ᵀ`。这个三维点用 `c2w` 放进工作坐标，再用邻图相机投影回去。在邻图的像素上比一比该点的光轴深度和邻图预测的深度。这里的 `z` 沿光轴计量，同一正向深度下，射线与光轴夹角越大，沿射线到点的距离就越长。

![D 第一帧的 RGB、光轴深度、置信度、多视图支持和过滤前后点云](figures/truck-depth-fusion.jpg)

上排从左到右为原图、光轴深度、模型置信度。下排左图红色为剔除、蓝色为初筛候选、绿色为得到多视图支持。下排中、右两图把点云投回同一机位，可以看到车身轮廓保留，货厢上方和轮胎周围的散点减少。[原图的四个机位](../../../fly2twin_work/truck/D/fuse/vggt-1b/depth-fusion.png)

D 先筛掉置信度未超过每帧中位数和局部深度不连续的像素，再取 0.3–4.0 工作单位的深度。以 2 像素步长采样后，邻近相机按深度比例约 3% 的容差投票。D 的 4,029,194 个候选中保留 4,003,102 个（99.35%），然后用 0.02 工作单位体素合并，得到 225,802 个带色点。B 用同样的 VGGT 窗口预测只有 75.82% 的候选获得多视图支持，说明相机轨迹影响了后续深度一致性。支持率的分母是经过前面筛选的采样候选，评估几何覆盖还需查看整幅图和独立扫描。[D 全量和逐帧过滤记录](../../../fly2twin_work/truck/D/fuse/vggt-1b/report.json) · [B 的同项记录](../../../fly2twin_work/truck/B/fuse/vggt-1b/report.json) · [D 融合点云](../../../fly2twin_work/truck/D/fuse/vggt-1b/fused.ply)

## 5. 训练高斯，沿同一条排程看学习过程

从 225,802 个融合点用随机种子 42 无放回抽 40,000 个，作为高斯中心与初始颜色。每个高斯还由形状、朝向、不透明度和随视角变化的颜色描述。训练中把高斯投到固定相机并按不透明度混合成图，比较训练 RGB。同时在可信像素比较渲染和先验的逆深度变化，并约束高斯的轴长比例。训练期间会按规则复制、分裂或裁去高斯。D 在同一条 15,000 步排程上取 2,000、4,000 和 15,000 步快照，每张训练图被访问 68 或 69 次。最终有 1,117,101 个高斯，颜色用三阶球谐（SH3）。[冻结排程](../../configs/truck/appearance-15000.json) · [训练曲线与高斯数](../../../fly2twin_work/truck/teaching/D-vggt/training-curve.png) · [训练身份与初始化指纹](../../../fly2twin_work/truck/runs/D-vggt-15000/train/identity.json)

![同一个第 168 开发机位的原照片及 D 的三个训练检查点](figures/truck-training.jpg)

看固定机位 168，重点比较车门标识、后轮和木板前缘。2,000 步已经有车身轮廓，4,000 步后车斗与门缝较清楚，15,000 步仍能看到背景纹理失真。31 张开发图的平均 PSNR 分别为 18.17、19.03、19.77 dB。再打开第 248 帧的三检查点，同一排程中总体分数改善，局部遮挡仍可能加重。[检查点逐图结果](closure.md#训练预算评分和独立复算) · [第 248 帧的三检查点](../../../fly2twin_work/truck/teaching/D-vggt/training-progress.jpg)

## 6. 固定机位看误差，漫游看视角之间的变化

**固定相机评分。** A、B、D 每张都用 640×357 的相同目标网格，共 228,480 像素。每张先独立计算指标，再对 31 张等权平均。PSNR 比较像素误差，越高越好。SSIM 比较局部结构，这里只统计能容下完整 11×11 窗的中心。LPIPS 用 AlexNet 特征距离比较渲染和同网格的真实照片，越低越好。D 的最终平均值是 **19.77 dB、0.7604、0.1799**，PSNR 中位数是 20.68 dB。比 A 的 18.72 dB 中位值提高 1.97 dB，31 帧中 25 帧的 PSNR 提高。[独立逐帧复算](../../../fly2twin_work/truck/D_review_vggt/final/recomputed_views.csv) · [与 A、B 和 C-stills 的对照](closure.md)

![固定机位 248 的原图、渲染和误差，上排 A、下排 D](figures/truck-fixed-248.jpg)

左列是同一张实拍，中间是 A（上）和 D（下）在各自估计的固定机位渲染，右列用亮色显示误差。D 在第 248 帧只有 **11.36 dB**，近景灰色浮团几乎遮住车，整幅 alpha 却都超过 0.5。A 的 14.27 dB 仍有遮挡，但车身和轮胎可辨。单看透明度会漏掉这种不透明的误遮挡。第 32 帧和第 168 帧可作对照。[固定视角原对照](../../../fly2twin_work/truck/D_review_vggt/tail/fixed.jpg) · [D 第 32 帧](../../../fly2twin_work/truck/runs/D-vggt-15000/evaluation/ply/32-pair.jpg) · [D 第 168 帧](../../../fly2twin_work/truck/runs/D-vggt-15000/evaluation/ply/168-pair.jpg)

![D 的 MP4 中清晰车头、片尾浮团、恢复和横移探索四个实帧](figures/truck-walkthrough.jpg)

**连续漫游。** D 成片 30 秒、24 fps、960×536，前 24 秒沿训练机位插值，后 6 秒走横向偏移的探索轨迹。上左的 21.67 秒车头清楚，上右 23.67 秒驾驶室旁和车厢下缘被灰雾遮住，左下到 23.96 秒车身重新可辨，右下的 26.625 秒是横移探索。23.67 秒的插值相机位于训练 ID 247→249 之间，接近固定开发机位 248。遇到突然变化时，用逐帧表定位，再与 RGB、alpha、光轴深度诊断对应。相邻帧颜色跳变也会来自相机移动，判断闪烁还要看片段里同一结构怎样变化。[播放 D 的 30 秒成片](../../../fly2twin_work/truck/runs/D-vggt-15000/video/walkthrough.mp4) · [诊断三列图](../../../fly2twin_work/truck/runs/D-vggt-15000/video/diagnostic.jpg) · [片尾插值与 A/D 对照](../../../fly2twin_work/truck/D_review_vggt/tail/comparison.json) · [逐帧 CSV](../../../fly2twin_work/truck/runs/D-vggt-15000/video/per-frame.csv)

## 7. 用观测深度建立静态碰撞面，再与激光对照

静态网格用获得多视图支持的训练深度做 TSDF 融合。TSDF 在表面附近保存截断的有符号距离，取正负交界形成三角面。D 采用 0.025 工作单位体素、0.10 工作单位截断距离，保留原始网格，再移除少于 12 面的分量并简化。交付的 `collision.obj` 有 119,999 面和 13,973 条边界边，缺测处保留开口。高斯负责外观渲染，OBJ 的三角面负责射线和静态碰撞查询。[网格拓扑、过滤和射线分母](../../../fly2twin_work/truck/runs/D-vggt-15000/surface/asset.json) · [碰撞 OBJ](../../../fly2twin_work/truck/runs/D-vggt-15000/surface/collision.obj) · [带色 PLY](../../../fly2twin_work/truck/runs/D-vggt-15000/surface/surface.ply)

![浏览器实际加载 D 的三角表面并点击车尾获得命中点](figures/truck-collision.jpg)

打开表面页，点「三角面线框」，再点车尾或地面，读页面返回的交点坐标和距离。随后点天空缺测处观察空射线。浏览器截图记录了车尾命中 `(1.858, 0.947, −0.686)`，距离 1.961 个工作单位。31 个开发机位发射 298,220 条射线，命中 209,128 条（70.13%）。中央矩形命中 68,220/74,555（91.50%），上方四分之一仅 14,822/76,570（19.36%）。空射线表示现有网格未见表面。真实净空、重力、动力学和机器人能否通行需要独立验证。[点选碰撞面](http://127.0.0.1:8767/surface.html?run=D-vggt-15000) · [浏览器实际点击记录](../../../fly2twin_work/truck/runs/D-vggt-15000/browser/report.json) · [分区射线可视化](../../../fly2twin_work/truck/runs/D-vggt-15000/surface/raycast.jpg)

**激光评价另算。** 用 220 对训练相机中心估计工作系到激光系的 Sim(3)，即旋转、平移和统一缩放，再用 31 对开发相机核验。按官方裁剪区域进行相似 ICP，以 5 mm 做双向最近邻。重建到扫描回答「重建样本中有多少贴近激光」，扫描到重建回答「已扫描表面有多少被覆盖」。D 初始化点云的 5 mm F-score 为 2.84%。对碰撞网格均匀采样 200 万点并应用 D 的配准后，F-score 为 21.32%，重建到扫描的中位距离为 1.00 cm，反向为 1.09 cm。比较改进时要固定评价对象与采样方式。包内保存了与 OBJ 指纹对应的配准矩阵，场景显示的竖直方向来自训练相机估计。[评价协议与边界](geometry.md) · [D 点云评分](../../../fly2twin_work/truck/D/laser/vggt-1b/summary.json) · [D 网格评分和米制矩阵](../../../fly2twin_work/truck/D/laser/vggt-1b-mesh/summary.json) · [激光与网格切片](../../../fly2twin_work/truck/D/laser/vggt-1b-mesh/section.jpg)

## 8. 重开交付文件

完整 `gaussians.ply` 保留全部 SH3 参数，网页使用量化 SPZ 分档，`cloud.ply` 可单独查看融合点。用独立进程读回完整 PLY 重画 31 个机位，最差单帧的平均绝对通道差为 0.000764 个 8 位色阶。浏览器实载 1,117,101 个高斯，按 W 验证相机移动，按 V 切换点云，拖动视频进度条检查可跳播。工作单位、完整内参和采集相机由 `scene.json`、`cameras.npz` 带出。[完整高斯 PLY](../../../fly2twin_work/truck/runs/D-vggt-15000/export/gaussians.ply) · [场景说明](../../../fly2twin_work/truck/runs/D-vggt-15000/export/scene.json) · [独立 PLY 重载](../../../fly2twin_work/truck/runs/D-vggt-15000/evaluation/ply/reload.json)

在服务器桌面打开 8767 端口的展厅，或者用 VS Code Remote SSH 把服务器的 8767 转发到本机。离线查看可解压 ZIP，在解压目录执行 `python3 serve.py --port 8767`，再用本机浏览器访问展厅。离线包已在新目录重开并核对视频区间读取、高斯 PLY、碰撞 OBJ 和激光配准。[本地交互展厅](http://127.0.0.1:8767/) · [离线 ZIP](../../../fly2twin_work/truck/packages/truck-vggt.zip) · [离线重开记录](../../../fly2twin_work/truck/packages/truck-vggt-reopen.json)

## 操作附录

### 有现成产物时复查 D

下列命令在 Truck 工作树根目录运行。环境脚本会设置 `FLY2TWIN_WORK`（同级大文件目录）和 `TRUCK_WORK`（其中的 `truck`）。`--through pose` 验证外部相机与图像清单，经内容指纹落到 intake 目录。随后从已完成的 D 融合输入进入外观和导出，验证相机、划分、初始化与排程，补齐缺失阶段。最后两个命令生成教学对照和启动交互展示。[项目环境](experiment_plan.md#环境与接口探针) · [D 输入配置](../../configs/truck/D-intake.yaml)

```bash
cd /home/dongxianghong/projects/fly2twin_truck
source scripts/truck/env.sh
python -m recon.cli run --config configs/truck/D-intake.yaml --through pose
python -m scripts.truck.run_arm D vggt-1b D-vggt-15000 --lpips --video --surface
python -m scripts.truck.teaching_figures "$TRUCK_WORK/runs/D-vggt-15000" "$TRUCK_WORK/teaching/D-vggt"
python -m scripts.reproduction.round2_serve --root "$TRUCK_WORK/showcase" --port 8767
```

### 在新目录重做

1. 按数据页校验处理包并准备 A，按前端页「在服务器重现」运行 B 与 D。先验收分母、重投影和三处轨迹转角。保留新 `prepared` 路径，下面以 `D_repeat` 为例。[下载与 A 相机适配](data.md#复现相机输入) · [B 与 D 的完整命令](frontend.md#在服务器重现)
2. 按深度页校验固定 VGGT-1B 权重，再做四图和整窗探针。下方命令复用已核对的 A 完整窗口预测。原缓存缺失时，先按深度页对 A 做全量前向，或对新输入直接跑前向，去掉 `--reuse` 并按深度页启用深度任务的环境与 GPU 锁。[前向命令与模型身份](depth.md#权重和恢复命令)
3. 训练使用新运行名。训练中断后，用新运行名从相同初始化和冻结排程重跑。已有检查点可用作渲染和复算。附录下一段提供 D 点云与网格的米制评价命令。外观可用独立审查脚本复算。[外观独立复算](closure.md#训练预算评分和独立复算) · [激光和碰撞复核](geometry.md)

```bash
# 已按 frontend.md 生成 data/prepared/D_repeat，且已有 A 的原始窗口
source scripts/truck/env.sh
truck_repeat=D_repeat
truck_repeat_input="$FLY2TWIN_WORK/data/prepared/$truck_repeat"
truck_repeat_work="$TRUCK_WORK/$truck_repeat"
truck_vggt_source="$FLY2TWIN_WORK/environment/truck/depth/vggt-original-a288dd0"
truck_vggt_weights="$FLY2TWIN_WORK/models/vggt-1b-860abec/model.safetensors"
python scripts/truck/depth_vggt.py --input "$truck_repeat_input" \
  --output "$truck_repeat_work/depth/vggt-1b" --first 16 --new 12 --overlap 4 \
  --source "$truck_vggt_source" --weights "$truck_vggt_weights" \
  --reuse "$TRUCK_WORK/A/depth/vggt-1b"
python scripts/truck/depth_fuse.py --input "$truck_repeat_input" \
  --depth "$truck_repeat_work/depth/vggt-1b" --output "$truck_repeat_work/fuse/vggt-1b"
python -m scripts.truck.run_arm "$truck_repeat" vggt-1b D-vggt-15000-repeat --lpips --video --surface
```

### 复算新模型的激光结果

沿用上一步的变量。第一条命令对新融合点云估计配准并评分，第二条命令把同一个变换应用于新碰撞网格的均匀采样。先按数据页准备激光数据和参考相机对应表。[官方参考坐标和对应表](data.md#真值与官网参考坐标) · [点云与碰撞表面的实测](geometry.md)

```bash
truck_geometry_python="$FLY2TWIN_WORK/../s20_work/method_baselines/environments/pgsr_r0/bin/python"
truck_scan="$FLY2TWIN_WORK/data/sources/truck_tnt_gt"
truck_pairs="$FLY2TWIN_WORK/data/prepared/A/official_reference_evidence.json"
truck_fused="$truck_repeat_work/fuse/vggt-1b"
truck_laser="$truck_repeat_work/laser"
truck_collision="$TRUCK_WORK/runs/D-vggt-15000-repeat/surface/collision.obj"
OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=2 "$truck_geometry_python" -m scripts.truck.geometry_score \
  "$truck_repeat_input" "$truck_fused" "$truck_scan" "$truck_pairs" "$truck_laser/vggt-1b"
OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=2 "$truck_geometry_python" -m scripts.truck.geometry_score \
  "$truck_repeat_input" "$truck_fused" "$truck_scan" "$truck_pairs" "$truck_laser/vggt-1b-mesh" \
  --mesh "$truck_collision" --fixed-alignment "$truck_laser/vggt-1b/summary.json"
```

### 已有对照和迁移

- **同一批图比较深度后端。** A 固定公开相机，VGGT-1B 平均 18.43 dB，DA3 平均 17.21 dB。A/DA3 从 257,643 个融合点中采样初始化，15k 得到 526,074 个高斯。复查第 48 帧的亮色漂浮物时可对照 A/VGGT 的第 112 帧树冠和外墙失真。运行 `python -m scripts.truck.run_arm A da3 A-da3-15000 --lpips --video --surface` 重开已有对照。换 `vggt-1b A-vggt-15000` 可重开 A 的正式备选。[A/DA3 训练进程](../../../fly2twin_work/truck/teaching/A-da3/training-progress.jpg) · [A/VGGT 第 112 帧](../../../fly2twin_work/truck/runs/A-vggt-15000/evaluation/ply/112-pair.jpg) · [两种深度的探针与融合](depth.md)
- **换数据版本时重建评价协议。** C-stills 来自官网独立发布的 251 张照片，另估带径向畸变的相机并去畸变，开发网格为 640×354。原视频配额阻塞留有记录。自行采集时保存解码时间戳、对应文件哈希、内参和掩码，再决定哪些帧可以按同一像素配对。迁回 S20 时也先读逐机位覆盖和深度支持，再看渲染分数。[官网下载版本与原片状态](data.md) · [S20 的同协议实测](s20.md)
