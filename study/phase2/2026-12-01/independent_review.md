# Fly2Twin 第二阶段独立复核

| 验收 | 判定 | 本次复核范围 |
| --- | --- | --- |
| M0 默认融合 | 通过，放行 M3 | 独立重读冻结 D 输入、隔离重放日志及全部融合产物 |
| M0 历史训练和评价 | 身份与产物通过 | 重开历史检查点和完整 Gaussian PLY，重算 31 视角指标汇总 |
| M1 三机 | 阻塞 | 6000 主机两次探测均在 SSH 认证前超时，4090/5090 实际回收 0/2 |
| M2 异常边与干预 | 三边均定位至旋转平均，权重干预产生全轨迹退化 | 基线、阶段前缀及两组原生模型的 250 条相邻边 |
| M3 首窗 | W1/K000 抽查通过 | 复核一个 16 图窗口，完整排程评价由后续运行验收 |

## M0 默认融合

工作树记录源码 `5e15bd174be190fca433ca10e472faf314441cd3`。我将七个实现文件分别与该提交和运行清单重算 SHA。相比 `69a38c381083ea61867e6cf852be31ff2521485a`，默认置信度仍严格高于帧内中位数，支持数上限 2、对数深度容差 0.03、基础体素 0.02 工作单位。D 默认仍使用轨迹锚和相邻窗口共享边，回访由开关启用，诊断为可选。训练默认深度权重 0.1、各向异性权重 0.1，增密和剪枝启用，opacity reset 的时点沿用原先 schedule。默认体素保留通用调用方读取的 `points_2cm`，同时增加 `points_at_base_voxel` 键。训练策略配置序列化会多出 `densification_enabled`，默认值为真。源码比较覆盖默认入口，实数据重放覆盖 D 融合，训练更新兼容性仍由源码及测试提供证据。[运行源码 diff](../../../../fly2twin_work/phase2_20261201/m0_default_01/source.diff) · [实现指纹](../../../../fly2twin_work/phase2_20261201/m0_default_01/implementation.sha256)

隔离重放进程退出 0，从 2026-12-01 23:23:16 到 23:23:25 上海时间。运行计时 9.07 秒、峰值 RSS 1,475,092 KiB。核心 20/20 项通过，通用 131 项通过，1 项因缺少本地 office_gs_02 参考窗跳过，另有 2/2 项研究控制通过。历史与复跑 10 项融合产物中，9 项 SHA-256 相同，包括深度与掩码 NPY、相机网格、尺度、初始化、融合与未过滤 PLY、预览。唯一差值是 `report.json` 的 `seconds`，从 9.48148 降至 8.93612。几何点数为 225,802，融合 PLY SHA 为 `b6976e49f4127b2857db7bea079cc467a51879fe82650da0b4f9057b5ab5e245`。PLY 的 XYZ 与 float32 初始化逐元素一致。将 float32 初始化颜色再量化时，677,406 个颜色通道中 9,267 个与 PLY 相差 1 个 8 位等级。原始融合以 64 位颜色写 PLY 后另存 float32 初始化，两种类型在半整数附近的量化差异同时存在于历史和重放产物。[真实命令与进程资源](../../../../fly2twin_work/phase2_20261201/m0_default_01/full_fusion.time) · [核心测试](../../../../fly2twin_work/phase2_20261201/m0_default_01/core_tests.stderr) · [通用测试](../../../../fly2twin_work/phase2_20261201/m0_default_01/general_tests.stdout) · [控制测试](../../../../fly2twin_work/phase2_20261201/m0_default_01/study_controls.stderr) · [独立哈希对照](../../../../fly2twin_work/phase2_20261201/review_01/m0_independent.json)

我重算了 251 张 RGB 的 SHA，其中 220 张与历史预测清单逐项匹配。18 个预测 NPZ 的 SHA、帧成员和训练归属与原记录相符，权重文件实际 SHA 为 `f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e`。预测由历史 A 的同图窗口缓存复用，D 使用独立的增量式 COLMAP 相机和窗口尺度。重新将 D 原生分辨率 979×546 的 K 半像素变换到 518×294，与缓存 K 逐元素一致。正光轴深度使用任意 SfM 工作单位，文件名 `depth_m.npy` 沿用历史接口。220 张训练图每帧都有有效像素，共 16,309,826 个，31 个开发槽的深度和掩码均为零。回访修正数组为零。251 张 RGB 均参与相机 SfM，31 张只在后续深度、融合和外观训练中留出，因此外观指标属于固定相机 RGB holdout。[冻结窗口清单](../../../../fly2twin_work/truck/D/depth/vggt-1b/windows.json) · [独立相机和数据身份复算](../../../../fly2twin_work/phase2_20261201/review_01/m0_independent.json)

### 历史训练和评价

历史训练登记的 `287440d213c3bce71475c9072b80a697eb3e5f49` 中，训练器和 Truck 适配器 SHA 均与当时登记一致。重放初始化 SHA `57c018c10456435cc4a4fb370ef7f5e27b6bf79f70bc7e1453512db8f8b61641` 与历史训练身份相同，40,000 个初始化索引由 seed 42 重算一致。历史训练缓存访问总和 15,000，220 张训练图每张访问 68 或 69 次。历史导出相机 K 与 c2w 同本轮准备文件逐元素一致。用 CPU 从磁盘重读 `final.pt` 与 SHA 为 `f75343717fee18b4e5af5509b77d1faf9f846ea18c1c031d027d9eca5c10a422` 的完整 PLY，共 1,117,101 个 SH3 Gaussian。四元数、opacity 和 SH 系数逐元素相等，将 PLY 变换到训练归一化空间后，中心最大绝对误差为 2.84×10⁻⁷，对数尺度逐元素一致。[历史运行身份](../../../../fly2twin_work/truck/runs/D-vggt-15000/train/identity.json) · [历史 PLY 重开记录](../../../../fly2twin_work/truck/runs/D-vggt-15000/evaluation/ply/reload.json) · [CPU 独立复核](../../../../fly2twin_work/phase2_20261201/review_01/m0_independent.json)

从历史逐帧 CSV 重算均值。31 张开发图采用同一固定相机和 640×357 评价网格，每图有 228,480 个 PSNR 有效像素及 218,610 个 SSIM 中心。LPIPS 主干权重 SHA 一致。本次执行的是实数据融合重放、CPU 原生模型重读及历史指标汇总复算。新一轮 GPU 训练和逐像素渲染评价属于后续 M4。[检查点逐帧](../../../../fly2twin_work/truck/runs/D-vggt-15000/evaluation/final/views.csv) · [PLY 逐帧](../../../../fly2twin_work/truck/runs/D-vggt-15000/evaluation/ply/views.csv) · [LPIPS 逐帧](../../../../fly2twin_work/truck/runs/D-vggt-15000/evaluation/final/lpips.csv)

| 历史评估来源 | PSNR 均值（dB） | SSIM 均值 | LPIPS 均值 |
| --- | ---: | ---: | ---: |
| 检查点 | 19.773538 | 0.760418 | 0.179927 |
| 完整 PLY 重开 | 19.773530 | 0.760418 | 0.179925 |

## M1 远端连接

2026-12-01 上海时间 23:23:26 的首测和 23:26:12 的独立复测均显示，堡垒机与两个私网节点的 TCP 22 从主控探测耗时约 5 秒后超时，三条出站路由均走 `wlp4s0` 经本地网关。堡垒机 SSH 的 BatchMode 退出 255 并明确记录 TCP 连接超时。按登记配置通过 ProxyJump 连接 4090 和 5090，均退出 255，日志止于 SSH banner 交换超时。私网节点直连失败仅描述主控这条出站路由。跳板路径未到认证阶段，远程 GPU 状态、认证与 rsync 仍待验证。当前 M1 证据支持 `blocked`，远端真实任务及回收数为 0/2。[首测](../../../../fly2twin_work/phase2_20261201/m1_network_01/probe.json) · [独立复测](../../../../fly2twin_work/phase2_20261201/review_01/network_repeat.json) · [Windows 诊断](M1_cluster/checkpoint.md)

## M2 旋转异常和加权干预

核对 COLMAP tag `4.2.0`、提交 `be5e29168d4aff238409d60424812df66aac919f`，两臂使用相同的 PyCOLMAP CPU 原生扩展哈希。冻结 SQLite 库文件 SHA 为 `737f8f84d4c1268710819af8e2c08f45e1e232736c947f779725ee067d5c0d41`。基线、干预和旋转前缀的运行后副本彼此字节一致。运行后副本与冻结原件有两个头部计数字节差异，偏移按一计数为 28、96。100 字节头部之后内容的 SHA 一致。[独立复算](../../../../fly2twin_work/phase2_20261201/review_01/m2_m3_independent.json) · [基线运行记录](../../../../fly2twin_work/phase2_20261201/m2_trace_01/baseline_analysis_01/run.json) · [干预运行记录](../../../../fly2twin_work/phase2_20261201/m2_trace_01/match_count_analysis_01/run.json)

`ComputeComponentsByRotationAveraging` 在外层求解和执行相对旋转误差过滤，先确定组件。该场景只有一个 251 图组件，`GlobalMapper::BeginReconstruction` 从组件缓存重新装载 1,143 条边，随后 mapper 第一遍旋转用全组件，第二遍只用已注册图，之后才开始建轨。图快照由同版原生 solver 的公开 API 重放，两组回放的最终旋转均与原生建轨前缀一致。在均匀权重基线中，外层及 mapper 第一遍均保留 864/1,143，第二遍保留 862/1,143。三条目标边在外层及第一遍均因残差超过 10° 被拒，重载时均恢复候选资格，第二遍结论保持。预定的六条邻近对照中，四条保留，225→226 和 227→228 同样被拒，残差分别为 38.968°、10.266°。[基线图快照](../../../../fly2twin_work/phase2_20261201/m2_trace_01/baseline_retry_02/rotation_graph.json) · [原生阶段记录](../../../../fly2twin_work/phase2_20261201/m2_trace_01/baseline_retry_02.log) · [阶段重放代码](M2_glomap/trace.py)

从 `rotation_prefix_03` 原始四元数复算相对两视图边残差。最大生成树初始化时三边均在数值精度内与输入几何一致。关掉后置过滤后，L1 完成时三条边已全部超过 10°，IRLS 后残差进一步增加。由此可将三条边的首次可观测失稳定位到 L1 求解区间。该前缀比较记录每段结束的解，L1 内部哪一迭代引出失稳以及触发它的冲突回路尚无证据。[原生前缀输出](../../../../fly2twin_work/phase2_20261201/m2_trace_01/rotation_prefix_03/solver_prefixes.json) · [前缀执行代码](M2_glomap/rotation_initialization.py)

| 目标边 | 最大生成树残差 | L1 后残差 | IRLS 后残差 | 加权介入后最终旋转 | 加权介入后共轨内点 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 69→70 | <4×10⁻¹⁴° | 12.333° | 39.711° | 2.391° | 388/627 |
| 109→110 | <4×10⁻¹⁴° | 106.830° | 178.680° | 9.987° | 504/645 |
| 226→227 | <4×10⁻¹⁴° | 39.561° | 53.716° | 9.589° | 495/710 |

干预的唯一配置差异是 `UNIFORM` 改为 `INLIER_MATCH_COUNT`。目标三边在 mapper 第二遍均被保留，109→110 的第二遍残差为 9.761°。从两套导出相机重新计算全 250 条相邻边，以光轴或完整旋转大于 60°、或相邻位移大于各自中位数五倍作为异常条件，异常由基线 3/250 增至干预 5/250。五条新异常为 68→69、112→113、163→164、181→182、224→225。干预把故障移到了其它边，当前证据支持保留增量式 D 作为后续实验相机。该结论覆盖冻结 Truck 匹配库上的一组运行。[干预逐边记录](../../../../fly2twin_work/phase2_20261201/m2_trace_01/match_count_01/edge_trace.csv) · [250 条相邻边独立复算](../../../../fly2twin_work/phase2_20261201/review_01/m2_m3_independent.json)

## M3 首窗抽查

`m3_windows_cpu_02/W1/K000` 真实 CPU 前向为 25.3357 秒。NPZ 的帧 ID、报告及窗口清单逐项一致，16 张均来自冻结 220 图训练集，计划排除全部 31 张开发图。深度形状为 16×224×392×1、置信度为 16×224×392、内参为 16×3×3、外参为 16×3×4。所有数组有限，深度严格为正。独立计算 NPZ SHA-256 为 `93b52de05f10f876a2009650bbdacbae654d2f0d1a2ac4357ea8faf2d78bf0fa`，与报告一致。本次复核到首窗为止。[K000 运行报告](../../../../fly2twin_work/phase2_20261201/m3_windows_cpu_02/W1/K000/report.json) · [独立复核记录](../../../../fly2twin_work/phase2_20261201/review_01/m2_m3_independent.json)
