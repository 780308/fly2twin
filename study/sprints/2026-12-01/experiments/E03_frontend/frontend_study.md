# E03 / F2 同库相机前端对照

在同一份 Truck 特征和匹配数据库上，CPU GLOMAP 复现了历史 B 的三处相邻姿态跳变，增量 COLMAP 的 250 条边均未触发异常阈值。两路各注册了 251/251 张图，GLOMAP 的观测重投影 P90 仍略低。这个组合说明本场景的前端验收需要同时检查轨迹、完整相机旋转和原图。 [完整边表](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/adjacent_edges.csv) · [边图](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/adjacent_edges.png)

## 控制项

- 两路读取相同的 251 张未改动 JPG，尺寸 979×546。逐张 SHA-256 用历史 A 的图像清单核对，顺序和 220 训练 / 31 开发分组沿用 A。两组 RGB 都参与两路 SfM，全图几何用于本实验。 [输入图像清单](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/frames.csv)
- 历史 B 主库以只读不可变方式打开，确认 WAL 与 rollback journal 均无有效载荷后用 SQLite backup 生成 `frozen.db`，再向两个新目录各复制一份。快照与两路运行前的数据库均为 124,358,656 B，字节 SHA-256 同为 `737f8f84d4c1268710819af8e2c08f45e1e232736c947f779725ee067d5c0d41`。历史 B 字节 SHA-256 前后均为 `f9f3bce22e5f60344163f53a48d405ae1138c8841407520ce0f0c16855df555e`。现存历史 D 字节哈希与历史 B 不同，11 张业务表语义相等。 [数据库指纹与逐表校验](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/database_identity.json)
- 对 schema、行序和含特征 BLOB 的带类型字段计算散列。两路输入和输出库的 11 张表语义 SHA-256 均为 `4959229d6a5b0b779136a18729de9cb63bac1d59801636b97662e65fdf5d49df`。全库有 1,873 对、457,380 条原始匹配，two-view geometry 共 437,854 条内点，其中 1,143 对各有至少 15 个内点。对比运行前后的物理文件，两路只在第 28 和 96 字节（1 起始）有变化，分别落在 SQLite 的文件更改计数和版本有效性字段内。 [数据库指纹](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/database_identity.json) · [逐字节差异](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/sqlite_header_diff.txt) · [SQLite 文件格式](https://sqlite.org/fileformat2.html)
- 两路都用 PyCOLMAP/COLMAP 4.2.0、Ceres 2.2.0、CPU、10 个 mapper 线程、seed 42、最小匹配 15、最小模型 10 张、允许多模型。初始单相机为 `PINHOLE`，`(fx, fy, cx, cy)=(1174.8, 1174.8, 489.5, 273.0)`，焦距可优化，主点固定，数据库无位姿先验与已知焦距标记。全局侧使用集成进入 COLMAP 的 GLOMAP 编排，即 `pycolmap.global_mapping`。增量侧使用 `pycolmap.incremental_mapping`。全局两视图姿态分解、全局旋转和位置求解、轨迹建立与 BA 阶段，与增量侧的初始化选对、逐图注册、三角化和局部/全局 BA 策略保留各自实现。 [全局选项](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/global/options.txt) · [增量选项](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/incremental/options.txt) · [GLOMAP 上游入口说明](https://github.com/colmap/glomap)

## 本轮结果

| 方法 | 退出码 / 进程墙钟 | 最大子模型 / 子模型数 | 训练 / 开发注册 | 三维点 | 轨迹异常边 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GLOMAP | 0 / 53.632 s | 251/251 / 1 | 220/220 / 31/31 | 38,462 | 3/250 |
| 增量 COLMAP | 0 / 39.114 s | 251/251 / 1 | 220/220 / 31/31 | 36,473 | 0/250 |

两轮串行执行，单轮预算 600 秒。内部分阶段耗时、实参、开始和结束时间见记录。最终相机焦距 GLOMAP 为 (582.369, 577.506) px，增量为 (582.314, 577.714) px，主点均为 (489.5, 273.0) px。包含模型、快照数据库和图表的输出约 400 MiB。 [运行卡](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/run.json) · [全局 stdout/stderr](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/global/mapping.log) · [增量 stdout/stderr](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/incremental/mapping.log)

重投影在原始 979×546 像素网格计算，对各自最大模型的有效正深度跟踪观测做 pooled 百分位。两路被排除观测均为 0。两组定位结果使用的跟踪观测集合可以不同，表中分别报告分母。 [逐图误差与计数](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/per_frame.csv) · [可复算摘要](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/summary.json)

| 观测分组 | GLOMAP P50 / P90（px） · 有效观测 | 增量 COLMAP P50 / P90（px） · 有效观测 |
| --- | ---: | ---: |
| 全库，251 帧 | 0.35685 / 0.99540 · 234,584 | 0.36966 / 1.06907 · 228,853 |
| 训练，220 帧 | 0.35806 / 0.99925 · 205,398 | 0.37086 / 1.07381 · 200,461 |
| 开发，31 帧 | 0.34827 / 0.96711 · 29,186 | 0.36226 / 1.03543 · 28,392 |

相邻边按原图清单顺序计算，最大模型两端都注册时为有效边。本轮两路均为 250/250，摘要键 `edges.original_edges_total` 指的就是全部 250 条相邻边。光轴取 c2w 旋转的第三列，完整姿态使用 `angle(Rᵢᵀ Rᵢ₊₁)`。任一光轴或完整旋转大于 60°，或相机中心步长大于本路已注册相邻边中位数的 5 倍，计为异常。三处 GLOMAP 异常同时触发三项条件。 [三处原边与历史 A/B/D](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/three_original_edges.csv) · [三对原图](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/original_jump_pairs.jpg) · [异常清单](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/anomalies.csv)

| 相邻帧 | 库内直接匹配内点 / 总匹配 | GLOMAP 光轴 / SO(3) / 步长倍数 | 增量 COLMAP 光轴 / SO(3) / 步长倍数 |
| --- | ---: | ---: | ---: |
| 69→70 | 627/632 | 148.56° / 177.88° / 17.18× | 2.24° / 2.39° / 1.07× |
| 109→110 | 645/653 | 169.03° / 170.57° / 30.03× | 9.86° / 9.99° / 0.98× |
| 226→227 | 710/721 | 152.73° / 169.72° / 18.08× | 9.37° / 9.59° / 1.29× |

每路单独用 220 个训练相机中心拟合正尺度、无反射 Sim(3)，随后量化相对于公开 A 的开发相机。中心以 A 的任意工作单位计，完整姿态以角度计。A 是同一图像的公开参考解。开发中心和方向从拟合中留出，开发 RGB 已用于 SfM。 [对齐轨迹图](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/aligned_trajectories.png) · [完整 Sim(3) 与分布](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/summary.json)

| 方法 | 训练中心 P50 / P90 · 220 帧 | 训练方向 P50 / P90 · 220 帧 | 开发中心 P50 / P90 · 31 帧 | 开发方向 P50 / P90 · 31 帧 |
| --- | ---: | ---: | ---: | ---: |
| GLOMAP | 1.501855 / 3.836134 | 14.170° / 166.150° | 1.527987 / 3.479014 | 14.171° / 166.152° |
| 增量 COLMAP | 0.001521 / 0.002677 | 0.0435° / 0.0626° | 0.001490 / 0.002560 | 0.0449° / 0.0704° |

## 如何检查和解释

先打开原图的 109→110 一行，沿车厢、车轮和地面线条确认两帧仍观察相近区域。再打开边图，同一位置的 GLOMAP 光轴跳 169.03°、完整姿态跳 170.57°、相机中心一步约为本路中位数的 30 倍。轨迹图中，全局路线的这几段跨越了整段轨迹，增量路线贴近参考轨迹。数值异常与原图配对一致出现在原来三处边界。

三条边在冻结库中都保留了至少 627 个直接验证内点。全局日志对整幅图报告了相对姿态分解后的旋转筛选，并提示缺乏已知焦距。日志缺少三条边的逐阶段去留与测量分解。当前对照支持将复现差异定位到各自的映射流程及其内部相对姿态处理、图筛选、建轨、三角化和优化。归因到具体子阶段需要额外插桩或控制该选项的复跑。两路均完成相机前端对照，本轮未新增深度、融合、3DGS 或仿真评价。本场景后续沿用增量 COLMAP 相机；其他场景仍按注册、局部跳变、原图和全局参考四项联合验收。 [GLOMAP 运行日志](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/global/mapping.log)
