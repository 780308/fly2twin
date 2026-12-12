# 从 TUM 实测观测到 Isaac 原生轮驱影片

一张照片既可以供高斯训练，也可以直接给网格着色。当前主片 M-RGB 来自后者。要判断高斯进步能否传到影片，需要固定 TSDF、三角面来源、相机和机器人的物理运动，仅改变同一批纹理源图，再用真实照片评价 Isaac 的画面。

本文采用上游提交 `189ad7af3327ec590a47d3fade54837a1188c222`，本项目运行基线为 `82b6dcb19218682f646354706a77020aa35ca80d`。本轮协议、资产回读和原生成像探针已纳入代码提交 [d1cbb2b](https://github.com/780308/fly2twin/commit/d1cbb2ba336abb9ad52e673f984cc767a6217be1)。研究分支为 `research/phase11-tum-pipeline-quality-2026-12-12`。图中实线表示已有证据的步骤，虚线表示候选数据流或受阻分支。图 3 展示冻结的试验设计，候选实际状态以运行登记为准。[冻结协议](../../study/phase11/protocol.md) · [本轮 P0 哈希和回读](../../study/phase11/baseline.json)

## 1. 公开实现与本项目分别做了什么

```mermaid
flowchart TB
    subgraph public["Fly2Twin 公开实现"]
        direction TB
        A["视频、清单或 ROS 采集"] --> B["位姿与深度后端"]
        B --> C["融合、训练、评价、导出"]
        C --> V["浏览器轨迹巡航<br/>相机与场景展示"]
        C --> S["点云深度与 DiffDrone<br/>CPU 四旋翼闭环"]
    end
    subgraph tum["Freiburg1 Room 后端"]
        direction TB
        D["实测 RGB-D、动捕与重力"] --> E["固定光学相机与米制深度"]
        E --> F["SH3 训练、PLY 重开<br/>复用投影与导出工具"]
        E --> T["RGB-D 表面、观测地图"]
        T --> H["新增 USD 材质、碰撞<br/>与轮式机器人"]
        F -->|训练机位渲染| H
        H --> I["Isaac 真实轮驱<br/>原生取帧与逐 tick 验收"]
    end
```

[Mermaid 源码](diagrams/01_origins.mmd) · [可放大的 SVG](diagrams/01_origins.svg)

公开仓库有 ROS 机载采集链和独立离线链。离线入口按 prepare、pose、depth、fuse、train、eval、export 分段，可用已有相机，或选择估姿及学习深度后端。浏览器的 P 巡航沿展示轨迹移动相机。另一个入口 `recon sim` 从导出点云渲染策略用深度，在 CPU 上推进四旋翼动力学，评价起终点任务。TUM 分支使用已配准的实测观测，复用坐标变换、完整高斯读写、渲染与浏览器。TUM 另建三态地图、轮地接触和原生取帧。当前 Isaac 运行的控制器读取仿真真值，各项指标对应这条固定的地面路线。[公开离线代码](https://github.com/ZKHC-Lab/fly2twin/blob/189ad7af3327ec590a47d3fade54837a1188c222/recon/pipeline.py) · [公开线路说明](https://github.com/ZKHC-Lab/fly2twin/blob/189ad7af3327ec590a47d3fade54837a1188c222/recon/docs/PIPELINE.md) · [公开点云避障模块](https://github.com/ZKHC-Lab/fly2twin/blob/189ad7af3327ec590a47d3fade54837a1188c222/recon/docs/SIM.md) · [浏览器操作](../../viewer/README.md)

## 2. 实测观测怎样生成画面和运动

```mermaid
flowchart TB
    R["TUM RGB、深度、动捕、加速度"] --> A["按时戳插值和配对<br/>地面定 Z 向上，米制"]
    A --> T["362 帧外观训练"]
    A --> X["1268 帧工程地图深度"]
    T --> G["均匀 RGB-D 种子<br/>H2 完整 SH3"]
    T --> S["训练深度融合 TSDF<br/>601282 个三角面"]
    G --> E["182 机位模型评价<br/>RGB、共同深度、覆盖"]
    S --> L["102 个训练机位<br/>逐面投影与 UV"]
    T -->|训练照片| RGB
    G -->|源机位渲染| GS
    L --> RGB["M-RGB 照片纹理"]
    L --> GS["M-GS 高斯纹理"]
    X --> M["三态地图与路线"]
    X --> C["碰撞地面和低位障碍"]
    S -->|低位障碍| C
    RGB --> U["Isaac 5 原生 USD"]
    GS --> U
    C --> U
    U --> P["轮关节与 PhysX 接触"]
    M -->|真值反馈轮速| P
    G -.-> Z["完整 SH3 原生显示<br/>历史 H1 未过门"]
    U --> D["20 固定机位隐藏车<br/>纹理与原生外观评价"]
    P --> F["1080p30 全片有车<br/>运动、遮挡与时序评价"]
```

[Mermaid 源码](diagrams/02_runtime.mmd) · [可放大的 SVG](diagrams/02_runtime.svg)

**数据使用范围。** 外观训练和 TSDF 融合使用 362 组 RGB-D，旧调查的其余 91 帧与额外 91 帧用于开发评价。原生开发机位从中取 20 个，另 3 个训练机位仅作诊断。工程地图读取 1268 张通过动捕筛选的原始深度，保留旧 91 张评价深度。后选的 48 个历史最终检查机位已经看过，其中 48 张深度曾进入物理地图，只能回答同场景邻近视角的外观问题。[数据范围及冻结名单](../../study/phase11/protocol.json) · [工程地图分母](../../study/phase9/2026-12-11/P1_tum_long_patrol/engineering/results.md) · [历史检查集来源](../../study/phase10/README.md)

下表的文件名位于相应阶段运行目录。基线清单中的路径相对其 `work_root`，原始 PNG、完整 PLY、场景、原生帧及影片分别保留 SHA-256。[基线清单](../../study/phase11/baseline.json)

| 模块与实际入口 | 输入、计算、输出 | 证据与失败表现 |
| --- | --- | --- |
| 时间与坐标；[调查建立](../../study/phase2/2026-12-01/M6_navigation/tum_rgbd.py)、[按 RGB 时间配深度](../../scripts/phase9/visual/input_data.py) | 从两个时间索引、动捕和加速度表建立 `frames.csv`、`survey.npz`、`survey.json`。RGB/深度分别插值位姿。光学 x 右、y 下、z 前，640×480，光心 (319.5,239.5)，焦距 525 px。训练侧拟合地面，重力检验世界 Z。深度 PNG 除 5000 得米，按深度至 RGB 时刻的相对变换投影，在 RGB 网格逐像素保留最近 z。 | P0 现查 544 对不重复 RGB 观测及对应深度，其中训练 362 对匹配原始内容摘要。有效深度 [0.5,6] m，越界、孔洞和不合格的动捕配对不能提供光轴深度真值。 |
| 初始化与完整高斯；[初始化](../../scripts/phase10/training/uniform_seed.py)、[训练](../../scripts/phase10/training/fit.py)、[渲染](../../recon/gaussian/render.py) | 从 `input_cache` 已注册训练深度反投影，2 cm 体素均匀抽 60000 个种子。H2 联合 RGB、逆深度相关和米制 Smooth-L1，固定相机内外参及曝光，输出 50k 检查点与 SH3 PLY；16 系数/通道。R0 为旧 T3。 | P0 重新读 977383/1497688 个 R0/H2 高斯及完整字段，抽查六机位。渲染给期望光轴深度与覆盖，局部法线、薄杆和反光处仍可能失真。 |
| TSDF 视觉表面；[训练侧融合](../../study/phase2/2026-12-01/M6_navigation/tum_rgbd.py) | 以深度时刻相机位姿积分，Open3D 体素 2.5 cm、截断 8 cm；`registered_rgbd_tsdf.ply` 含 345681 顶点、601282 三角面。这个网格由 Kinect 深度形成，H2 的训练与它并行。 | P0 在三个 USD 中逐项比对相同几何和 UV。薄物、几何错位或未观测表面在贴图后仍可产生孔洞或投错颜色。 |
| 来源与纹理；[面来源和 UV](../../scripts/phase10/display/layout.py)、[高斯源图](../../scripts/phase10/display/plates.py) | 从 362 个训练机位按深度一致、TSDF 遮挡和面积选 102 个，逐面分配单来源，再作 12 cm 邻域平滑。C0 放入一个 4096² 图集，30 张原尺寸、72 张半尺寸，2 px 边缘复制。`layout.npz` 记录标签和 face-varying UV。`appearance.png` 分用训练照片、R0 或 H2 同源视角渲染。 | P0 三张纹理 SHA 各异而布局一致。按面选源丢失方向相关外观；遮挡边缘、来源接缝、半尺寸纹素和未赋纹面应分别计数。未赋纹面沿用 TSDF 回退色。 |
| 支撑、通行、碰撞；[逐格工程图](../../scripts/phase9/engineering/projective_map.py)、[路线](../../scripts/phase9/navigation/route.py)、[碰撞建模](../../scripts/phase9/navigation/package.py) | 在 5 cm 栅格记 Free/Occupied/Unknown；恢复通行格要有重复自由和地面观测。地面重复支持格沿调查 z=0 建 9736 个面；另外从 TSDF 取低位障碍 39722 面。输出 `costmap.npz`、`measured_collision.usdc` 和 `route.json`。 | 保留原有 Occupied，无资料格维持 Unknown。统一地面高度是有观测约束的平面近似；局部凹凸、悬空家具、未扫描区不能用这条路线验证。 |
| 材质与 USD；[可视层打包](../../scripts/phase10/display/package.py)、[组合重开](../../scripts/phase10/audit/reopen_assets.py) | `scene.usda` 组合同一视觉网格、不可见碰撞层和 Burger 机构。纹理经 sRGB UV 采样进入 `UsdPreviewSurface.emissiveColor`；车体有自己的材质和轮关节。 | 现查三个 USD 中 20 个物理 prim 定义一致，视觉表面未带碰撞 API。D0 直接检查这条成像链可解决的色差和采样问题。 |
| 轮驱与录制；[控制及物理](../../scripts/phase9/navigation/run.py)、[原生取帧](../../scripts/phase10/film/record.py)、[编码](../../scripts/phase10/film/media.py) | 路点真值反馈产生轮速目标，PhysX CPU 120 Hz 施加轮关节力并推进。记录基座、各刚体和接触。按固定机位/焦距曲线每 4 tick 读一次 Hydra LdrColor，输出无损 PNG、`native_frames.jsonl`、`trajectory_tum_patrol.csv` 和 1920×1080 H.264 30 FPS。 | 三个基线均实走 1.517112 m，逐 tick 镜头相同。终点误差 13.800 mm、实测最小扫掠净距 145.092 mm；主片从起步直至停车。 |
| 开发评价与完整影片；[模型评分](../../scripts/phase10/training/score_dev.py)、[原生评分](../../scripts/phase10/film/score_dev.py)、[本轮回读](../../scripts/phase11/baseline.py) | 模型 182 个机位以原照片整图评分，深度在两臂和传感器共同支持像素上比较，同时报各臂覆盖。原生静帧在相同 20 机位隐藏机器人、整图对实拍，影片有车，用全片时间戳、图像、运动和遮挡验证。 | 本轮重算原生 PSNR、六机位直接高斯 PSNR、69 组 Hydra 投影与三条 602 帧影片 PTS。历史 LPIPS 仍是 Phase X 评分。相邻移动镜头中的正常视差需采用同 tick 控制。 |

## 3. 本轮改动在哪里，如何判断收益

```mermaid
flowchart TB
    P["P0 固定数据、相机、ROI、尾部<br/>TSDF、路线、物理、评分"] --> A["H2 classic 与 C0<br/>三套原生基线"]
    A --> D1["D1 同机位分段<br/>D3 分区误差与覆盖"]
    A --> D0["D0 传递标板<br/>纹理到原生像素"]
    A --> D2["D2 固定来源与逐面对应<br/>先重排，再用原分辨率"]
    A --> M1["M1 固定 H2<br/>classic 对 antialiased"]
    M1 --> MG["模型门未过<br/>182 视角、深度、8 个 ROI"]
    D2 -.-> C1["P2 诊断筛选 C1<br/>训练侧拟合，几何单列"]
    D1 -.-> C1
    C1 -.-> J["P4 固定几何与转换<br/>H2、RGB、可选 R0 或 M*"]
    MG -.-> J
    J -.-> NG["20 机位原生门<br/>相对 M-RGB 和 M-GS-new"]
    NG -.-> F["合格候选同 tick 轮驱<br/>完整影片、物理与解码"]
```

[Mermaid 源码](diagrams/03_experiments.mmd) · [可放大的 SVG](diagrams/03_experiments.svg)

模型门针对奇异点、薄线、纹理及深度；生产门针对呈现同一场景给机器人影片观众的画面。M1 只切换 H2 渲染模式，若出现收益应记录为渲染设置贡献。D2 固定每一面到源相机的像素对应，先对相同有效分辨率重新 packing，检查坐标和方向，再从真实高分辨率源图重建。D0 的标板确定原生颜色与空间传递；D1 的表面参考给出测量位置；D3 以相同的区域划分，检查主要误差出现在接缝、遮挡边、缺面还是普通表面。P4 用分格对照检验模型收益能否保留。各格都要求绑定同一成像配置的原生截图。[冻结试验与判据](../../study/phase11/protocol.md)

M1 已用固定 H2 权重实跑全部 182 个机位。开启 antialiased 后，LPIPS 从 0.237915 升至 0.248002，180 个机位退化；8 个固定 ROI 的平均 LPIPS 增加 2.12%。共同深度 P50/P90 略降，外观门与 ROI 门未过。本轮的材质对照继续使用 H2 classic 源图。[M1 分布和 M2 训练侧诊断](../../study/phase11/model.md)

M2 从同一 H2 50k 检查点做了两次 2000 步继续训练。候选仅换 40 个训练抽样，仍覆盖 362 张训练图。相对原配方等步数控制，其整图 LPIPS 增加 0.061%、PSNR 下降 0.0072 dB；相对 H2，8 个困难 ROI 的平均 LPIPS 增加 3.08%。完整模型保留 H2，随后的原生材料实验使用同一模型源。[三个配对的完整模型复核](../../study/phase11/pipeline_model_review.md)

**已实测的原生传递。** 在生产材质和相机设置下，D0 将标板与一张训练照片送入原生取帧。白色源块 255 对应约 232，1 px 棋盘的调制度约 0.0014，8 px 棋盘约 0.672。训练照片在九个整数偏移候选中最小误差位于零偏移。该测量确认整条链压低极细图案对比，并改变灰阶映射；要将这些变化进一步分摊给纹理滤波、抗锯齿和色调映射，需要单设置对照。[D0 原生靶标和照片](../../study/phase11/evidence/d0.webp) · [D0 各灰阶、方向、偏移与对比](../../study/phase11/evidence/d0.json)

### 一个可以亲自核对的例子

extra 056 拍到有密集竖纹的暖气片，前缘邻接地板。先看模型直接渲染，再看同机位的原生纹理。直接高斯的 PSNR 从 21.04 升到 25.18 dB，LPIPS 从 0.411 降到 0.290。原生纹理从 M-GS-old 变成 M-GS-new 后，PSNR 从 15.22 降到 13.94 dB，LPIPS 从 0.489 上升到 0.590。照片纹理在这里也是 13.93 dB。两种 GS 原生帧的 TSDF 和坐标是同一份，烘焙时已把方向相关颜色固定到单一来源图，原生还会在新视角重新采样该纹理。这个机位展示了传递损失存在，具体由分辨率、错投、颜色或几何分别贡献多少，需要逐项干预。[逐机位数值](../../study/phase10/evidence/matched_cameras.csv) · [同机位完整模型与原生均值](../../study/phase10/evidence/matched_cameras.json)

![extra 056 原始照片与三套原生纹理，第二行起为固定困难区域](../../study/phase10/evidence/extra_056_comparison.webp)

另看 extra 029 的椅背、玩具及细杆，固定裁剪可避免挑选更有利的局部。直接模型在同一开发机位产生可见变化。用 20 个相同机位统计，R0→H2 直接渲染 PSNR 增 3.238 dB、LPIPS 降 35.99%；对应两张网格纹理在原生静帧只降 1.04% LPIPS，PSNR 反降 0.413 dB。这两组变化使用相同实拍参考，但跨渲染器的分数不能相加作因果分解。[高斯固定裁剪](../../study/phase10/evidence/detail_029.webp) · [高斯与原生配对记录](../../study/phase10/evidence/matched_cameras.csv)

下面的 Phase XI 对照把中间表面图也放回同一光学机位，使损失开始出现的位置可见。以 H2、20 机位与原照片的整图比较为例，直接高斯的 8 位对照为 **21.466 dB / LPIPS 0.238**，同一 TSDF 加 H2 原纹理的 CPU 参考渲染为 **13.686 / 0.494**，原生为 **14.109 / 0.469**。在这组受控视角中，高斯到固定表面表示的转换已经消去了大量结构细节。CPU 使用线性色双线性取样、无 mip、黑色背景，Isaac 还有自己的取样与色调映射。因此不能把后两项的差额全部归为某个原生渲染算子。[分段输出、区域与成像约定](../../study/phase11/evidence/surface/summary.json)

![Phase XI 的 extra 056 同机位对照，包含真实照片、直接高斯、相同表面、Isaac 静帧和误差区域](../../study/phase11/evidence/surface/extra_056_D1.webp)

### 哪个版本进入影片

在 20 个隐藏车体的同机位原生静帧上，单独增加图集源分辨率、从训练视角拟合颜色、重新选择来源三种干预均未达到影片整图门。相对各自 C0，增分辨率使 H2 / RGB 的整图 LPIPS 下降 1.40% / 2.44%；颜色校正使其下降 1.35% / 1.22%。重新选源的 PSNR 提高 0.396 / 0.525 dB，H2 的 LPIPS 下降 0.277%，RGB 的 LPIPS 上升 0.501%。暖气片某一固定区域的改善不能代表整幅画面和其余视角。[成对原生分数及各自分母](../../study/phase11/evidence/native/pairs.json) · [困难区域及反例](../../study/phase11/diagnostics.md)

完整轮驱对照录下了 RGB 颜色校正候选。它与 M-RGB C0 的轨迹、轮地接触与刚体文件逐字节相同，602 帧的相机与物理 tick 逐帧匹配。静帧 PSNR 增加 0.079 dB，LPIPS 下降 1.22%，距离冻结的原生门仍有差距。起步 0→4 tick 的地板闪变在同录制模式的 C0 控制也复现，不能将幅度差归于颜色拟合。保留 M-RGB C0 为主片，H2 C0 为 GS 路径原生影片，RGB 颜色校正完整片用于逐 tick 对照。[运动、画质、取帧与起步控制](../../study/phase11/film_review.md)

### 影片起步、转场与孔洞

本轮重读三条原片的 1806 张无损帧，将 601 个相邻对按 Hydra 的实际相机分为 491 对静止与 110 对移动。静止对从相同的已赋纹支持面每 4 像素抽样，排除两帧车体框及其 32 px 边带，累计 60510353 像素。三臂的静止段平均 MAE 为旧 GS 0.0302、新 GS 0.0414、照片 0.0363 个 8 位灰阶。起步 0→4 tick 是三臂各自最大的一对，表中保留该对的结果。[每个静止帧对](../../study/phase11/pipeline_film_static.csv)

| 同一固定相机 0→4 tick | 旧 GS | H2 GS | 训练照片 |
| --- | ---: | ---: | ---: |
| 122416 个采样环境像素 RGB 平均绝对差 | 1.893 | **4.631** | 0.245 |
| 至少一个通道差大于 12 的比例 | 3.53% | **11.84%** | 0.29% |

tick 412、416、420 位于移动镜头。在同一 tick 下核对三臂的 Hydra 投影、视图、车体刚体与渲染配置后，旧 GS 与新 GS 在非车环境的同像素 MAE 分别为 14.53、14.23、13.95 个灰阶。图中柜子下缘呈现色带，H2 与照片在车前地板上还显示一块边界清楚的色块；右下缺面三臂共有。相同颜色块在连续三个运动机位保持可见。用跨臂同 tick 比较可描述呈现差异，移动相邻帧的闪烁仍需运动补偿或静止对照才能评价。[同 tick 原始分辨率、焦距、像素分母和差值](../../study/phase11/pipeline_film_views.csv)

![上至下为 tick 0、4、412、416、420，左至右为 M-GS-old、M-GS-new、M-RGB；同一行完整画幅和构图相同](diagrams/native_timing.webp)

每臂重投完整 602 个 1920×1080 机位并排除可见 CAD 后，共 1236549940 个环境像素。其中 20806529 个无 TSDF 射线命中（1.683%），这一类包含孔洞及调查视域之外；3928071 个命中面但缺少训练视角支持（0.318%），7527015 个有支持但未赋图集（0.609%）。余下 1204288325 个已赋纹，占全部环境 97.391%，占具有训练支持的环境 99.379%。无命中率在 tick 412 达全片峰值 6.102%，416 和 420 分别为 6.039% 和 5.927%。与已有独立射线记录对比，每帧非车分母完全相同，几何类别边界最大差 2 个像素。记录保留所有类，并按各自分母报告。[复算摘要](../../study/phase11/pipeline_film.json) · [计算入口](../../scripts/phase11/baseline_film.py)

### 轮边、视线和颗粒的证据范围

渲染网格与碰撞网格共享米制世界。低位障碍来自 TSDF，车轮支撑采用在重复地面格上的平面。相机对 CAD 轮廓的完整性说明车看得见，沿路的力、净距和停止记录说明 PhysX 能推进并完成这次运动。这些证据各有分母。Phase X 的无遮挡镜头中，三臂各 602 帧的 CAD 轮廓可见比例最低 100%；有支持环境像素中 99.38% 已赋纹理。无支持环境、桌边孔洞和局部轮下视觉高度差仍须保留。若本轮改视觉网格，要沿原轨迹独立读回轮接触处的视觉高度、洞和遮挡。未变网格时，现有数据仅支持同一路线资产一致与历史实跑。[原生遮挡与试验复核](../../study/phase10/evidence/audit/independent_review.json) · [物理判据与逐层身份](../../study/phase10/evidence/physics_metrics.json)

**本轮沿实际轮印测量了高度差。** 对照片主片的左右轮提取全部正法向冲量地面接触，在每个实测接触 XY 从调查 z=0.10 m 向下分别射向碰撞地面与视觉 TSDF。7486 条接触记录覆盖 2406 个物理 tick、106 个 5 cm 格。7486 条射线均命中物理面，也均在 ±5 cm 内命中视觉面。视觉高度减去碰撞高度的中位数为 **−13.83 mm**，绝对高度差 P90 为 **24.25 mm**，最大 39.57 mm。轮下有可见表面，但车轮依照较高的平面碰撞运动，局部画面仍可能显得离地。此数值衡量这段冻结路线的竖直差异。多条接触记录可能来自同一轮、同一格及相邻 tick。[带原始输入哈希和逐格分母的结果](../../study/phase11/pipeline_visual_physics.json) · [射线计算入口](../../scripts/phase11/baseline_contacts.py)

![工程路线左右轮接触格。每格颜色为视觉面高度减碰撞面高度的中位数，蓝色表示视觉面低于碰撞面](diagrams/wheel_floor.png)

完整 SH3 在 Isaac 6 的粒子场显示仍属备用支路。历史花束的显隐差超过 12/255 的像素为 13847/76800，轮廓与 CPU 投影 IoU 为 0.929；该阳性控制确认测试能检测出图像变化。TUM 探针运行的是 H1 5k，尚欠多机位结构、稳定性及机器人遮挡的联合证据。H2 的完整 SH PLY 可直接光栅化，当前正式影片采用 Isaac 5 网格材质。[逐模型逐机位的探针记录](../../study/phase10/evidence/particle_fields.json)
