# 第三天 · 从匹配、轨迹到 BA

**Truck 继续沿用增量 COLMAP 相机。** 同一数据库下，GLOMAP 和增量 COLMAP 均注册 251/251 张图。三条历史跳变在新全局解中完整复现。它们各有 627–710 个直接几何内点，但在 GLOMAP 的最终模型里，只有 1、0、0 对内点的两个端点被分配到同一个三维点。增量模型保留了 455、441、489 对。对原全局解追加同观测 BA 可轻微降低残差，仍留下全部三处跳变。 [F2 同库实跑](../E03_frontend/frontend_study.md) · [三边及前后两边的逐项追踪](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d3_ba_cpu_02/trace/edge_tracks.csv)

## F1/F2 三条跳变的匹配去留

先看原图 109→110。相邻两图同见车厢侧面与后轮。E03 的全轨迹在这里出现 169.03° 光轴转角及 30.03 倍本路中位步长，增量解分别为 9.86°、0.98 倍。历史 B 和新全局解均有同样三处，历史 D 和新增量解的这三处都低于筛查阈值。原始比较逐边检查 250 条。 [三对原图](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/original_jump_pairs.jpg) · [全轨迹](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/aligned_trajectories.png) · [250 边图](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/adjacent_edges.png)

从只读快照的独立副本读每条直接匹配，按图像名和原始 keypoint 索引定位最终模型中相同像素。每组内点分别按同一最终 3D 点、不同 3D 点、仅一端跟踪及两端均未跟踪计数。三条边在库中标作 `UNCALIBRATED`，均无持久化相对位姿；用库内初始相机和 PyCOLMAP 原生方法分别独立分解两视图回得到下列旋转。该分解作为局部核查，原生全局运行日志仅提供图级筛选计数和焦距提示。最终轨迹成员也可能由其他图像的匹配路径连接。 [数据库与最终轨迹核查](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d3_ba_cpu_02/trace/trace.json) · [全局映射日志](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/global/mapping.log)

| 边 | 冻结库内点 | 独立单边 SO(3) | 全局同最终点 / 最终 SO(3) | 增量同最终点 / 最终 SO(3) |
| --- | ---: | ---: | ---: | ---: |
| 69→70 | 627 | 3.25° | 1 / 177.88° | 455 / 2.39° |
| 109→110 | 645 | 17.12° | 0 / 170.57° | 441 / 9.99° |
| 226→227 | 710 | 9.57° | 0 / 169.72° | 489 / 9.59° |

109→110 在全局模型中有 109 对内点两端都被跟踪但落在不同 3D 点上，其余是 271 对仅一端跟踪和 265 对均未跟踪。即使输入匹配相同，相对姿态、图过滤、三角化及建轨可以选择不同约束。上述追踪把现象定位到最终约束与位姿同时分岔；精确到哪个内部步骤去掉三边仍需逐边记录。注册率和不同观测集合上的 pooled 重投影均无法单独识别这类失败。 [逐边与视觉复核](../E03_frontend/frontend_study.md)

## F3 固定内参与允许焦距优化的 BA

分别从 E03 两个输出的同一原生二进制模型开始，每路读取同一份初始模型两次。各臂用 PyCOLMAP 4.2/Ceres 2.2 CPU、Huber 1 px、8 线程、40 次迭代上限、120 秒 solver 上限，同样的 `TWO_CAMS_FROM_WORLD` 规范约束。固定臂保持全部内参；可优化臂只放开两个焦距分量，固定原主点，两臂同样优化位姿与三维点。保留全部训练与开发的原生 SfM 观测，重载后均逐观测核对图像名、点索引、像素与 3D 点 ID，SHA-256 和点集合保持一致。两路各 251/251 注册，开发 RGB 已进入 SfM 与 BA。没有可用的外部米制位姿先验。四臂均到迭代上限，Ceres 标记 `NO_CONVERGENCE`，同时报告可用解。表中比较限定于共同预算。 [BA 原生日志](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d3_ba_cpu_02/console.log) · [模型身份与完整计数](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d3_ba_cpu_02/results/summary.json) · [上游 BA 规范约束示例](https://github.com/colmap/colmap/blob/main/python/examples/custom_bundle_adjustment.py)

| 起点 | 调整 | 三维点 | 全图观测 | 重投影 P50 / P90（px） | 异常边 / 250 | 31 开发对 A 方向 P90 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 全局 | 原始 | 38,462 | 234,584 | 0.35685 / 0.99540 | 3 | 166.152° |
| 全局 | 固定内参 | 38,462 | 234,584 | 0.35522 / 0.98394 | 3 | 166.159° |
| 全局 | 焦距可优化 | 38,462 | 234,584 | 0.35519 / 0.98391 | 3 | 166.159° |
| 增量 | 原始 | 36,473 | 228,853 | 0.36966 / 1.06907 | 0 | 0.07038° |
| 增量 | 固定内参 | 36,473 | 228,853 | 0.35924 / 0.99494 | 0 | 0.07024° |
| 增量 | 焦距可优化 | 36,473 | 228,853 | 0.35924 / 0.99489 | 0 | 0.07176° |

对齐每臂均只用 220 个训练中心。全局开发中心 P90 为 3.47901 → 3.47919 → 3.47919，增量为 0.002560 → 0.002530 → 0.002520，均为公开 A 的任意场景单位。全局焦距从 (582.3691, 577.5060) 移到 (582.3747, 577.5091) px，增量从 (582.3144, 577.7139) 移到 (582.3363, 577.5953) px。全局 Huber cost 48,044.40 → 46,949.10，增量 47,787.22 → 46,934.16（可优化臂）。相同预算内开放焦距仅略改动残差，对此三处错位的约束不足。 [逐图指标](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d3_ba_cpu_02/results/per_frame.csv) · [全部逐边](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d3_ba_cpu_02/results/adjacent_edges.csv)

### 进入融合之前的实测

固定历史 D 深度、置信掩码和原邻居选择。各相机解经训练中心 Sim(3) 放入 D 工作坐标，在 29 张训练机位上按步长四重放实际 `fusion.supported_points` 判据，共 132,110 个共同候选深度像素。原 D 与 E03 增量起点均保留 130,745/132,110（98.97%），两个增量 BA 臂各保留 130,739/132,110。全局原始、固定内参和焦距可优化分别保留 82,290、82,248、82,247（约 62.3%）。这是固定 D 深度输入下的支持敏感性，用于追踪相机变化怎样进入后端。新深度推理、3DGS 训练、PSNR 与几何输出不在本对照范围。 [逐图融合支持](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d3_ba_cpu_02/downstream/frame_support.csv) · [输入指纹和分母](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d3_ba_cpu_02/downstream/sensitivity.json)

### 前端决策

图连接和已知内参良好时，可将 GLOMAP 作为全局候选，并先查原图相邻边、局部相机中心和全局连续性。遇到本场景这种三处稳定跳变，优先用共库增量结果继续，并追查全局图中各边进入何步。BA 适用于输入位姿落在合理解附近、同一观测图有充足跨视图约束的精化场景。若需要约束错误但可重投影的姿态簇，先补充有独立证据的跨簇几何或位姿先验，再重新验证。公开 A 用于对照；引入外部先验需独立确认相机身份、尺度和坐标。

[匹配去留、方向和融合支持图](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d3_ba_cpu_02/frontend_diagnostics.png) · [BA 前后中心轨迹](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d3_ba_cpu_02/after_ba_trajectories.png) · [复跑命令](README.md)
