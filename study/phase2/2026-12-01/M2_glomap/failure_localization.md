# M2 · Truck 三条异常边的故障定位

实验 `m2_trace_01` 在 CPU 上复跑了历史 E03 的 251 张 Truck 图片和冻结匹配库。三条直接约束都成功估计相对位姿并进入 pose graph。**第一次出现不一致是在首遍旋转平均的 L1 优化，随后的 10° 旋转残差过滤第一次将三条约束标为无效。** 全局定位、BA 和重三角化继承缺失的直接约束。对完整映射只改旋转平均的内点数权重，三个原位置恢复连续，但 **68→69 新增 176.32° 跳变**。保留 E03 同库增量式 COLMAP 作为已验证的相机基线。

## 原生版本、输入和参数

实际入口 `pycolmap.global_mapping` 指向 COLMAP 4.2.0 `GlobalPipeline`。PyCOLMAP 4.2.0 的 CPython 3.11 manylinux 2.28 CPU 扩展 SHA-256 为 `2a05aa39a0dc69a8fed7385bc0dd6b987950660601747799fcbc8a415e5c9329`，等于 E03 记录；扩展版本串 `be5e291` 与同标签完整提交 `be5e29168d4aff238409d60424812df66aac919f` 对应。`has_cuda=False`，Ceres 2.2.0。该提交的官方 Linux CPU wheel 配方使用 Release，关闭 CUDA、GUI、ONNX、CGAL 和 LSD。轮子无本地构建缓存可复核，实际运行配置另存。 [发布版本](https://github.com/colmap/colmap/releases/tag/4.2.0) · [构建配方](https://github.com/colmap/colmap/blob/be5e29168d4aff238409d60424812df66aac919f/python/ci/install-colmap-almalinux.sh#L69-L84)

E03 `frozen.db` 的 SHA-256 前后均为 `737f8f84d4c1268710819af8e2c08f45e1e232736c947f779725ee067d5c0d41`。251 张原始 JPEG、一次性共享 PINHOLE 内参、220/31 冻结训练/开发分组。过滤下限 15 个内点，旋转阈值 10°，线程 10，随机种子 42，Ceres CPU，主点保持固定。冻结数据库仅在独立输出目录复制并用 native API 打开。 [E03 运行来源](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/run.json) · [本轮完整选项](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m2_trace_01/baseline_analysis_01/mapping_options.txt)

## 第一次发生在哪里

| 边 | 冻结内点 | 双视图解到增量对照 D 的旋转误差 | 最大生成树后对双视图解残差 | L1 后 | IRLS 后、过滤前 | mapper 第二遍后 |
|---|---:|---:|---:|---:|---:|---|
| 69→70 | 627 | 1.02° | <4e−14° | 12.33° | 39.71° | 无效，40.04° |
| 109→110 | 645 | 7.24° | <4e−14° | 106.83° | 178.68° | 无效，177.77° |
| 226→227 | 710 | 0.038° | <4e−14° | 39.56° | 53.72° | 无效，55.24° |

三条记录类型均为 `UNCALIBRATED`，库中无 `cam2_from_cam1`。原生 `MaybeDecomposeRelativePoses` 以库的矩阵和内点解分相对位姿再填入缓存。共 1,143/1,143 条成功入图，0 条解分失败。每边旋转按 COLMAP 的世界到相机惯例计算 `R₂ R₁ᵀ`，误差取两个 SO(3) 旋转的最小测地角。D 与冻结图像和匹配库相同，其旋转用于独立解对照。 [数据库和分解](https://github.com/colmap/colmap/blob/be5e29168d4aff238409d60424812df66aac919f/src/colmap/estimators/two_view_geometry.cc#L1787-L1897) · [PoseGraph::Load](https://github.com/colmap/colmap/blob/be5e29168d4aff238409d60424812df66aac919f/src/colmap/scene/pose_graph.cc#L35-L53)

`multiple_models=True` 使外层先用相对旋转求连通分量。去掉 279 边仍有单个分量含 251 图。分量缓存从原缓存复制，重新加载所有 1,143 条边。mapper 第一遍也剔除 279 边，第二遍再剔除 2 条，最终 862 条有效。三条目标边在两次第一遍中都被过滤。源码从姿态估计后的残差剔除边，`EstablishTracks` 的 union-find 随后只使用有效边。 [分量预处理](https://github.com/colmap/colmap/blob/be5e29168d4aff238409d60424812df66aac919f/src/colmap/controllers/global_pipeline.cc#L274-L341) · [旋转过滤](https://github.com/colmap/colmap/blob/be5e29168d4aff238409d60424812df66aac919f/src/colmap/estimators/rotation_averaging.cc#L248-L277) · [轨迹建立](https://github.com/colmap/colmap/blob/be5e29168d4aff238409d60424812df66aac919f/src/colmap/sfm/global_mapper.cc#L102-L184)

逐图缓存、图和两遍优化用同一个 PyCOLMAP CPU wheel 的 `run_rotation_averaging` 复跑。1143 条边均已有对应 F、E 或 H，因此没有触发缺失矩阵时的拟合。外层公开函数多做一次最大分量清理，本数据的 251 帧均通过。回放的第二轮姿态与原生 track-only 前缀的 251 帧相对朝向最大差为 0°，原生日志同时复现 279 / 2 的筛边数。最大生成树和 L1 截点使用原生参数分别将两种迭代设为零以及仅将 IRLS 设为零，测量时关闭随后的边过滤以保留已解姿态。IRLS 截点相同配置下的三边残差与正式 10° 过滤的记录一致。已定位到 L1 形成分歧及过滤执行。哪些竞争边或环路驱动 L1 偏离仍需通过因子级快照或成组消融确认。 [L1 与 IRLS 顺序](https://github.com/colmap/colmap/blob/be5e29168d4aff238409d60424812df66aac919f/src/colmap/estimators/rotation_averaging_impl.cc#L681-L702) · [旋转子阶段数值](stage_snapshots/three_rotations.csv)

## 三条边与六条局部正常对照

对照为每处原异常左右各一条相邻边。选择依据是 E03 原全局和增量两路最终均通过其原有跳变判据。原判据检查光轴 60°、完整 SO(3) 60°、位移超过全程相邻步长中位的 5 倍。旋转图始终保留其中四条。225→226 和 227→228 的直接边也被过滤，间接匹配与后续求解仍得到正常的最终相邻轨迹。

| 边 | 库内点 | mapper 第一遍残差 | 第二遍有效 | Track 阶段同点 | 全局定位后转角 | 本轮导出转角 | 导出同点 | D 同点 |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|
| 68→69 | 643 | 0.53° | 是 | 325 | 6.25° | 3.07° | 424 | 445 |
| **69→70** | 627 | 39.71° | 否 | 0 | 42.34° | 177.84° | 1 | 455 |
| 70→71 | 732 | 0.73° | 是 | 438 | 2.60° | 2.02° | 491 | 518 |
| 108→109 | 775 | 0.18° | 是 | 587 | 8.03° | 4.20° | 475 | 508 |
| **109→110** | 645 | 178.68° | 否 | 0 | 165.14° | 170.62° | 0 | 441 |
| 110→111 | 1058 | 0.30° | 是 | 575 | 9.88° | 9.92° | 520 | 597 |
| 225→226 | 683 | 38.97° | 否 | 3 | 46.56° | 7.31° | 272 | 445 |
| **226→227** | 710 | 53.72° | 否 | 0 | 64.68° | 169.68° | 0 | 489 |
| 227→228 | 789 | 10.27° | 否 | 80 | 14.84° | 2.62° | 468 | 532 |

原生顺序为 `Track establishment → Global positioning → Iterative BA → Retriangulation and refinement → export`。track-only 前缀独立留存 47,163 条原生 Track，尚无有限相机中心。完整映射从公开 `MODEL_UPDATE_CALLBACK` 二进制留存全局定位后、每一轮 BA 联合求解后且过滤前、重三角化及最终清理后的快照，最后再写导出。末轮重三角化会清空旧 3D 点并重新联合，因此用 `(image_id, keypoint_index)` 比较前后成员，3D point ID 仅在对应快照内比较。纯三角化完成至其内部 BA / 最终过滤之间没有单独的原生回调。9 条边合计 6,750 条原始匹配，其下标、像素、内点、各阶段两端 Track/点 ID 和同点状态可复核。 [边表](edge_trace.csv) · [本轮快照说明](stage_snapshots/README.md) · [逐匹配 CSV](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m2_trace_01/baseline_analysis_01/keypoint_trace.csv)

## 单变量干预

用相同 wheel、冻结图库、样本和其他 mapper 选项，仅改 `rotation_averaging.reweighting` 从 `UNIFORM` 为 `INLIER_MATCH_COUNT`。三条目标边最终转为 2.39°、9.99°、9.59°，分别保留 388、504、495 个匹配同点。正常控制边 68→69 从 3.07° 恶化为 176.32°，同点从 424 下降到 0。以九条边当初的划分直接审查可见，这项干预会将错误转移到其它位置。 [权重实现](https://github.com/colmap/colmap/blob/be5e29168d4aff238409d60424812df66aac919f/src/colmap/estimators/rotation_averaging_impl.cc#L456-L474) · [干预逐边 CSV](interventions/match_count_edge_trace.csv)

| 指标 | 原权重 | 按内点数加权 | 同库增量 D |
|---|---:|---:|---:|
| 注册图 | 251/251 | 251/251 | 251/251 |
| 全序列异常相邻边 | 3/250 | 5/250 | 0/250 |
| 稀疏点 | 39,337 | 37,933 | 36,473 |
| 训练观测重投影中位 / P90，px | 0.359 / 1.003 | 0.360 / 1.003 | 0.371 / 1.074 |
| 对 D 的开发相机中心误差中位 / P90，D 模型单位 | 2.134 / 4.858 | 2.891 / 4.469 | 0 / 0 |
| 对 D 的开发相机旋转误差中位 / P90 | 14.17° / 166.05° | 158.14° / 172.98° | 0° / 0° |
| 固定 D 深度，支持像素比例 | 82,307/132,110（62.30%） | 80,563/132,110（60.98%） | 130,745/132,110（98.97%） |

本轮按内点数加权的五条新异常为 68→69、112→113、163→164、181→182、224→225。D 的 220 个训练中心用于单个正尺度 Sim(3) 对齐，中心与旋转误差报另外 31 个开发机位。固定深度检查使用历史 D 的 VGGT-1B 深度、置信掩码和伙伴图，按步长 4 采样 29 张固定训练图，并保持相同的有效深度分母。只替换相机内外参与其到 D 的对齐。加权相机的支持率下降 1.32 个百分点，保持 D 为后端相机，本次干预结束在前端和固定深度对照。 [全 250 边逐臂数据](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m2_trace_01/comparison_02/adjacent_edges.csv) · [映射指标](interventions/mapper_comparison.json) · [深度支持](interventions/depth_support.json)

打开局部轨迹图，每列下方是对应冻结实拍图。上方用同一个 D 轨迹投影平面，在每个相机模型经过训练中心对齐以后绘制该位置前后六帧。粗线标出原异常边。第一列的蓝色长线来自这次加权后新发的 68→69。 [局部轨迹与原图](stage_snapshots/local_trajectories.png)

## 复现

从 Phase II 工作树根目录运行，使用新的运行目录与原工作库同级。所有阶段均运行 CPU，图表和固定深度检查使用本仓库既有前端与融合检查逻辑。

```bash
m2_work=../fly2twin_work
m2_code=study/phase2/2026-12-01/M2_glomap
m2_data="$m2_work/sprint_20261201/E03_same_database_cpu"
m2_images="$m2_work/data/sources/truck_3dgs_colmap/images"
m2_run="$m2_work/phase2_20261201/m2_repeat_$(date -u +%Y%m%dT%H%M%S)"
m2_python="$m2_work/environment/native/bin/python"
mkdir -p "$m2_run"
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$m2_python" -B "$m2_code/trace.py" --e03 "$m2_data" --images "$m2_images" --out "$m2_run/uniform"
"$m2_python" -B "$m2_code/rotation_initialization.py" --e03 "$m2_data" --images "$m2_images" --out "$m2_run/prefixes"
"$m2_python" -B "$m2_code/trace.py" --e03 "$m2_data" --images "$m2_images" --out "$m2_run/weighted" --match-count-weighting
PYTHONPATH="$PWD:$m2_work/phase2_20261201/m2_trace_01/plot_packages" MPLCONFIGDIR="$m2_run/mpl" \
  "$m2_python" -B "$m2_code/compare.py" --work "$m2_work" --e03 "$m2_data" \
  --baseline "$m2_run/uniform/models" --weighted "$m2_run/weighted/models" --out "$m2_run/compare"
```

本轮原生映射回调后的导出检查最初遇到前缀位姿未定义平移导致 JSON 中出现 NaN。分析入口现将该状态标为 `null`，成功从独立保留的原生快照重读输出。补验复核 251 张 JPEG 哈希、六条控制在原 E03 两路的阈值状态，以及两臂 6,750 条逐匹配行汇总。基线复跑与历史 E03 在 251 相机保持 3 个相同跳变。训练中心拟合相似变换后，两个全局模型中心差中位 0.00095、最大 0.00354 E03 模型单位，稀疏点数分别 39,337 和 38,462。 [复核摘要](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m2_trace_01/baseline_analysis_01/run.json)
