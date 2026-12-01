# Truck D 微型 Pipeline 教程

E01 用 D 的首个 16 张训练图窗口生成原版 VGGT-1B 深度、55,293 个融合点和 286,771 个全 SH3 Gaussian。第 8、16 帧用固定 D 相机评价，两帧的独立 PLY 渲染与 checkpoint 渲染平均差分别为 0.0000423、0.0000875 个 8-bit 色阶。完整 D 的历史模型也重新渲染了其冻结的 31 张开发图，最差帧均值差为 0.00076447。新模型和历史模型分别存档。[本轮检查](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/teaching/checks.json) · [历史 D 重开](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/historical-D/summary.json)

## 打开与操作

先在[原图与相机跳变对照](experiments/baseline/jump_pairs.jpg)找到 109→110 的两帧，再对照[同匹配库的两次相机求解](experiments/E03_frontend/frontend_study.md)。A 提供公开参考轨迹，B 展示全局解算出现的翻转，D/E 是下面各阶段采用的增量相机与重建。学到 Gaussian 初始化后，打开[训练前后对照、误差图和练习](experiments/E01_pipeline/day2_learning/README.md)，用第 8、16 帧核对自己的判断。

点击 [E01 教学页](http://127.0.0.1:8771/)。回环服务已启动，重开命令如下。在页面中点击原图或轨迹缩略图放大。点击「打开完整 SH3 场景」后，用鼠标拖动、WASD 移动，按 V 切换点云和高斯。固定视角质量以同页下方的原图、独立 PLY 渲染和误差图为准；可拖动 MP4 时间轴检查采集路径和末段近邻偏移。[本地 HTML](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/index.html) · [运行与资源记录](experiments/E01_pipeline/README.md)

```bash
PYTHONPATH="$PWD" python3 study/sprints/2026-12-01/experiments/E01_pipeline/serve.py \
  ../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2 --port 8771
```

## 从输入到重开

| 阶段 | 打开什么、怎样检查 | 实测结果及判断 |
| --- | --- | --- |
| 图像与冻结划分 | [接触表](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/teaching/01-input.jpg)，核对橙色的 8、16 和 16 张青色训练图。逐图 SHA-256、文件路径和用途见 [输入登记](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/identity.json)。 | 原图 979×546，取第 1–18 帧。CLI intake 解码 18 张图验证可读性和模糊度；冻结划分保持有效。深度和优化访问的训练 ID 为 1–7、9–15、17–18。时间戳字段只表示顺序。 |
| 相机 | [轨迹与稀疏点图](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/teaching/02-cameras.jpg)，左图看 18 机位与 D 全量稀疏参考云，右图对照位姿中心、橙色留出和投影光轴。同一幅图两面板的比例尺独立绘制。 | `through pose` 导入并检查 18/18 台相机，K 和 c2w 按帧逐元素等同 D 输入。D 增量 COLMAP SfM 使用全部 251 图，留出 8、16 的相机有参与。对 8、16 的评价检验固定相机下的外观泛化。 |
| 深度与置信度 | [固定机位阶段图](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/geometry/depth-fusion.png)，逐行对照 RGB、光轴深度和模型置信度。色图对单帧按 2%–98% 分位数映射，定量比较读 `prediction.npz`。 | 原版 VGGT-1B 的 1797 个权重张量结构核验通过。16/12/4 排程实际生成一个 `K000` 窗口。PIL bicubic 整图重采样到 518×294，BF16 聚合、FP32 相机和深度头、深度头每次 2 帧。预测数组有 16×294×518 个正有限 z 值。 |
| 工作尺度 | [尺度记录](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/geometry/scale.json)，比较窗口跨度、锚点门槛和轨迹拟合残差。 | D 的工作轨迹跨度 1.074234，超过 0.3 门槛；窗口因子 4.064857，中心拟合 RMS 0.012213 工作单位，旋转残差中位数 0.2982°。本次一个窗口，重叠边数为 0，回访修正关闭。 |
| 有效域、几何融合 | [深度/过滤/投影图](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/geometry/depth-fusion.png)，观察第 4 列掩码，最后两列比较同一相机的过滤前、融合后点云。左侧原图提供物体和遮挡的位置。 | 2,436,672 个源像素中 1,218,336 个高于各自帧的置信度中位数，1,160,508 个通过连续性并进入深度先验。stride-2 下 285,949 个有效距离候选，281,110 个通过多视图支持（98.31%）；0.02 工作单位体素得到 55,293 点。开发槽 2/2 的深度和掩码逐像素为零。 |
| Gaussian 初始化和优化 | [像素溯源图](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/teaching/pixel-trace.jpg)，青色十字标出源像素和邻帧取样位置；[训练图](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/teaching/05-training.jpg) 对照步数与 Gaussian 数。 | 用种子 42 从 55,293 点无放回抽取 40,000 个初始化，固定相机优化 500 步，每训练图 31–32 次。第 250 步数目已到 286,771，增密停止后数量保持到第 500 步。损失记录来自当前单机位，三处取样不能作为固定验证集的收敛曲线。 |
| 开发评价 | 看 [第 8 帧](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/evaluation/ply/8-pair.jpg) 和 [第 16 帧](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/evaluation/ply/16-pair.jpg) 的左/中/右面板（原图、渲染、误差热图）。第 8 帧右侧背景和车尾清晰度下降，树冠与背景出现更大 RGB 误差。 | 640×357，每帧 228,480 个 RGB 位置；平均 PSNR 14.479 dB、SSIM 0.57454，覆盖 `α>0.5` 的比例为 89.62% 和 95.82%。两个视角均有非空渲染。 |
| 导出、重开和视频 | 读 [场景清单](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/export/scene.json) 中的 `preferred_model`，同时打开 [融合点云](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/export/cloud.ply)、[全 SH3 PLY](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/export/gaussians.ply) 和 [8 秒 MP4](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/video/walkthrough.mp4)。 | 完整 PLY 重载了高斯中心、对数轴长度、四元数、opacity logit 和 48 个 RGB SH 系数。固定相机逐像素量化比对通过 0.1 色阶门槛。MP4 为 H.264，640×356、12 fps，ffprobe 完整解码 96 帧；采集段 6.33 秒处有 12.40% 的像素 `α<0.1`。 |

相机和点云都沿用右手 D 工作坐标，相机光学轴为右、下、前。工作单位来自 SfM 的任意缩放，导出中的 `meters_per_unit` 是历史字段名，数值为每训练归一化单位所含工作单位。展示竖直轴来自训练相机上方向的中位数估计。场景重开验证的是 PLY 和 checkpoint 的视觉一致性，场景几何真值、重力方向和可通行性仍需要独立证据。浏览器用本地全 SH3 PLY 和点云 PLY 验证移动与切换，并在 MP4 中跳到 3 秒取图。浏览器功能检查使用 SwiftShader，页面的视觉评价仍依据固定相机的 gsplat 结果。[高斯截图](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/browser/gaussians.png) · [点云截图](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/browser/points.png) · [视频截图](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/browser/video.png)

## 第 10 帧的一个像素如何成为初始 Gaussian

读融合图时留意采样密度。微型运行在每帧的 stride-2 网格上取符合距离范围的像素，过滤前的展示点从这些像素中每隔 2 个取 1 个，再做体素平均。图上的疏密可用于定位缺口，通过率须读表中的候选数与支持数。[取样和渲染代码](../../../scripts/truck/depth_fuse.py)

例子选择规则为中间训练帧中、离图心最近且经过支持过滤和实际种子抽样的 stride-2 像素。在深度 518×294 网格上该像素是 `(u,v)=(258,146)`，对应原图像素中心坐标约 `(488.055,271.571)`。实际用于点颜色的 AREA 重采样 RGB 为 `[129,125,141]`；VGGT 的输入图采用 bicubic。下面的数值从本轮数组重新计算，并逐元素核对重建出的融合点和颜色。[该像素完整 JSON](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/teaching/pixel-trace.json) · [各邻帧对应图](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/teaching/pixel-trace.jpg)

1. **先验门槛。** `z_vggt=0.40081230`，置信度 5.29578 高于第 10 帧中位数 4.25230，3×3 深度相对极差 0.00450 通过 0.03 连续性门。乘窗口因子 4.064857 得到 `z_work=1.62924445`，同时进入 0.3–4.0 的候选范围。置信度是模型数值，门槛按帧定义。
2. **工作坐标反投影。** 深度 K 的 `(fx,fy,cx,cy)=(308.10913,311.07674,258.5,146.5)`。解 `K r=[258,146,1]ᵀ` 得 `r=[−0.00162280,−0.00160732,1]`。乘相机 z 得 `X_c=[−0.00264394,−0.00261872,1.62924445]`。相机到该点的射线长度为 1.62924870。用 `c2w=[R|C]` 得 `X_w=R X_c+C=[0.62967236,0.51578943,−0.49169538]`。
3. **邻帧验证。** 将同一个世界点投到邻帧 j 要用逆方向 `X_j=R_jᵀ(X_w−C_j)`。第 6 帧投影到 `(221.65014,134.48725)`，取整为 `(222,134)`；投影 z 为 2.16790718，缓存 z 为 2.17248607，绝对对数深度比 0.00210990，小于 0.03，计为支持。第 10 帧共有 10 个邻帧落在图内，10 个均支持，门槛为 `min(2,max(10,1))=2`。邻接先单向择优最多六个再取对称并集，因此最终可以超过六个；目标帧取样检查深度比，并不使用目标帧的置信度掩码。
4. **体素归并、采样和归一化。** 世界点在融合前拼接数组中的行号是 140728（从 0 开始）。用 `floor((X_w−origin)/0.02)` 得体素键 `[169,90,30]`，其 9 项平均落入 `initial.npz` 第 35962 行，坐标 `[0.62492722,0.52502865,−0.48924997]`。种子抽样将该点选为第 7437 行。以训练相机中心均值 `[0.47781663,0.92973911,−2.13745096]` 为平移中心、最大训练相机半径 1.07423447 为归一化尺度，中心变为 `[0.13694459,−0.37674314,1.53430283]`。该中心成为初始 Gaussian，三个轴的初始 σ 都是 0.01707253，初始 opacity 为 0.1。DC SH 从体素平均 RGB 反算。
5. **最终照片与点身份。** 500 步训练调整中心、形状、旋转、不透明度和球谐系数，并执行复制、分裂和剪枝。现有产物精确保留上述从像素到初始 Gaussian 的关系。训练回调没有持久化增密和剪枝谱系，因此最终 PLY 中该初始种子对应的后代行号不可验证。

## 代码入口与诊断

- `recon.pipeline.prepare → pose` 读取清单、冻结划分、K 和 c2w；`pose.provider=external`、`refine=none`。D 的历史增量 COLMAP 会累积注册视角及三角化点，并用 BA 联合优化重投影；微型运行取其已验证相机。上游 A 的公开相机提供参考，B 的 GLOMAP 存在三处相邻转角尖峰。怀疑相机时先检查同一帧匹配、轨迹和重投影，之后再解释深度支持下降。[前端历史与命令](../../../reports/truck_refined/frontend.md) · [本周输入审计](day1_audit.md)
- `depth_vggt.infer → prepare_model → run_model` 在单窗中预测局部光轴 z、置信度、w2c 外参和 K。尺度阶段先用 `C=−Rᵀt` 恢复 VGGT 相机位置，求 D 与窗口相机朝向差的旋转均值，再拟合去中心化轨迹的缩放。多窗情形可用重叠共享帧的深度比为 `log(s_b)−log(s_a)` 写入边，运动跨度不足的连通分量需要一个有效锚点。`--revisit` 才会用不同窗口的回访帧进行附加校正，需另做多窗对照。[深度代码](../../../scripts/truck/depth_vggt.py) · [尺度代码](../../../recon_core/scale.py)
- `depth_fuse.fuse → fusion.supported_points → cloud_from_frames` 把预测 z 缩放到 D 工作坐标，沿已缩放的 D K 反投影。合格邻帧在 1.5 工作单位、30° 内，深度比过滤后体素平均。优先查窗口尺度与支持计数，再打开同一相机下的过滤前后投影；遮挡、纹理不稳和出画会影响通过率。几何判断另需评价点云和表面覆盖。[融合代码](../../../scripts/truck/depth_fuse.py) · [融合核心](../../../recon_core/fusion.py)
- `appearance.inputs → train → render` 把点和训练相机共同归一化，`gsplat` 渲染用 `inverse(c2w)` 并把主点加 0.5 对齐像素中心约定。优化损失为 `0.8 L1 + 0.2(1−SSIM) + 0.1(1−Pearson(逆深度)) + 0.1 anisotropy`；SH 每 16 步逐级开放至 3 阶。更好的 RGB 分数可以来自透明度、视角相关颜色或点分布的共同调整，单靠分数无法验证真实表面。[外观入口](../../../scripts/truck/appearance.py) · [优化与损失](../../../recon/gaussian/train.py) · [渲染](../../../recon/gaussian/render.py)
- `appearance export → export_scene → appearance reload → load_export` 把工作坐标及全部 SH 写入标准 PLY，再独立读回，用相同相机和渲染协议比较。先核实 `scene.json` 中指向的 PLY、相机和坐标；轻量 `preview.splat` 只有 DC 颜色，本轮 HTML 及 MP4 使用完整 PLY。历史 D 用同一 checkpoint 和独立 PLY 重走 31 个冻结开发机位，PSNR 19.774 dB、SSIM 0.76042，分母和训练预算与 E01 分开记录。[导出代码](../../../recon/io/export.py) · [历史逐帧比较](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/historical-D/evaluation/ply/views.csv)

本轮足以复核单窗口执行链、相机约定、种子来源与导出闭环。训练覆盖仅为 D 首段，且留出机位在训练片段内。跨窗尺度漂移、回访校正、轨迹尾部、全场表面与碰撞能力需要对应的独立实验。
