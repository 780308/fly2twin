# M5 · Truck 网格评价的采样收敛与排名置信度

5 mm F-score 的 60k/120k 排名随面积采样预算和 seed 改变，五个预算的配对空间 95% 区间都包含零。面积采样从 2M 提至 4M，两网格的 5 mm F-score 分别增加 **5.335 和 5.359 个百分点**，仍有明显预算依赖。在 4M 时，120k−60k 为 **−0.033 个百分点**，95% 区间 **[−0.141, +0.062]**。10 mm 下，4M 的三个 seed 都是 120k 略高，差 **+0.086 个百分点**，95% 区间 **[+0.007, +0.166]**。20 mm 下的配对区间 **[−0.024, +0.084]**，结果随空间取样而变。 [收敛曲线](sampling_convergence.png) · [排名与置信区间](ranking_uncertainty.png)

## 对照范围

沿用 D6 同一基础 TSDF 表面的两份碰撞 OBJ。Open3D 重新读取到 **60,000 面 / 34,661 顶点**和 **119,999 面 / 66,178 顶点**，两份 OBJ 指纹均与 D6 一致。直接使用 D→scan `work_to_gt_final` 正尺度 Sim(3)，比例为 1.842895251。评价域是同一激光 `Truck.ply`、官方 `Truck.json` Z 轴裁剪和 2.5 mm 体素下采样，共 **6,251,918 个激光体素**。 [输入指纹、矩阵和坐标边界](M5_inputs.json)

面积采样在每份 OBJ 上重跑 250k、500k、1M、2M 和 4M 三角面均匀样本，每个预算分别使用 seed **42、31415、20261201**。另将两份 OBJ 全顶点逐一纳入反例。每组网格点变换到 scan 坐标，使用同一官方裁剪与 2.5 mm 下采样。预算是裁剪前抽样数，精确评分的预测端分母使用裁剪后体素数。两方向都在各自的完整目标域中用 `scipy.spatial.cKDTree` 搜索欧氏最近邻，`eps=0`，无距离截断。Precision 是网格样本落在激光容差内的比例，Recall 是激光落在网格样本容差内的比例。三个阈值统一使用严格小于 5、10、20 mm。F-score 是 P、R 的调和均值，双向 P50/P90 由原始距离数组直接计算。 [运行代码](measure.py)

## 方差与空间置信区间

预算内的均值、样本方差和标准差由三个配对 seed 计算。每个查询点归入以 scan `(0,0,0)` 为原点的 **0.5 m 三维网格块**。全部臂占用块的并集有 355 块，使用该集合做 2,000 次有放回 bootstrap。每次抽到同一块的全部 P/R 分子与分母，在两份网格和三个 seed 使用同一组块权重，再求每 seed 的比率与 F-score 并对 seed 取平均。120k−60k 的百分位区间直接对配对差计算。空间 CI 度量固定场景下对空间取样的敏感性，seed 方差描述面积采样随机性。95% 区间按各预算和阈值单独计算。

双向 P50/P90 的空间 bootstrap 以 1 mm 直方图区间中点计算，原点集与逐块的 P50/P90 表保留精确数值。空间块的度量按查询点位置归类，最近邻搜索仍跨完整评价域。空间图聚合跨 Z 的 0.5 m XY 列，三维块表保留各块坐标、分母、命中数和双向分位数。 [置信区间方法与原始桶统计](confidence_intervals/bootstrap_protocol.json)

## 面积样本的收敛与排名

| 面积预算 | 60k 的 5 mm F-score 均值 ± seed SD | 120k 的 5 mm F-score 均值 ± seed SD | 120k−60k 配对 95% 区间，百分点 | 60k / 120k 胜出的 seed 数 |
|---:|---:|---:|---:|---:|
| 250k | 5.250% ± 0.022 pp | 5.242% ± 0.012 pp | [−0.054, +0.035] | 2 / 1 |
| 500k | 9.263% ± 0.026 pp | 9.272% ± 0.016 pp | [−0.044, +0.059] | 0 / 3 |
| 1M | 14.992% ± 0.069 pp | 14.948% ± 0.034 pp | [−0.113, +0.021] | 2 / 1 |
| 2M | 21.415% ± 0.031 pp | 21.357% ± 0.039 pp | [−0.140, +0.021] | 3 / 0 |
| 4M | 26.749% ± 0.017 pp | 26.716% ± 0.025 pp | [−0.141, +0.062] | 3 / 0 |

2M 的 seed 42 精确复现 D6 的预测体素数、5 mm 两向命中数和双向距离分位数。该 seed 的 F-score 是 21.418% / 21.321%，两者差约 0.096 个百分点。4M 相较 2M，60k 的 5 mm Precision 基本持平于 31.6%，Recall 从 16.190% 增至 23.189%。120k 呈相同变化。10 mm F-score 在最后一次加倍时上升 1.547 / 1.580 个百分点；20 mm 上升 0.252 / 0.286 个百分点，增量明显变小。 [三阈值各臂评分与资源](measurements.csv) · [均值、方差及区间](confidence_intervals/seed_and_ci.csv) · [所有 seed 的排名](confidence_intervals/fscore_rankings.csv)

| 4M 阈值 | 60k Precision / Recall / F-score | 120k Precision / Recall / F-score | 120k−60k F-score 差与 95% 区间，百分点 |
|---:|---:|---:|---:|
| 5 mm | 31.602% / 23.189% / 26.749% | 31.592% / 23.144% / 26.716% | −0.033 [−0.141, +0.062] |
| 10 mm | 50.133% / 49.464% / 49.796% | 50.218% / 49.550% / 49.882% | +0.086 [+0.007, +0.166] |
| 20 mm | 67.507% / 73.195% / 70.236% | 67.515% / 73.254% / 70.268% | +0.031 [−0.024, +0.084] |

4M 时，网格→激光 P50 / P90 为 9.945 / 125.434 mm 与 9.908 / 125.740 mm，激光→网格 P50 / P90 为 10.161 / 40.894 mm 与 10.135 / 40.717 mm。相较 2M，激光→网格 P50 两路均下降约 0.73 mm。4M 的 10 mm 小幅正差仅对应当前预算和阈值，表中三阈值支持不同的排名。 [所有配对差及区间](confidence_intervals/paired_deltas.csv)

## 顶点、空间分块与资源

全顶点经过相同裁剪与下采样得到 14,201 / 25,595 个有效网格体素。5 mm F-score 为 **0.483% / 1.114%**，10 mm 为 3.483% / 7.364%，20 mm 为 19.932% / 34.850%。按三角面均匀采样和直接读取全顶点，样本位置及有效密度均不同，顶点反例报告在独立行中。

4M 的 5 mm Recall 在空间中有局部反向变化。两路平均预测体素至少 100、激光体素至少 1,000 的 295 块中，120k 在 126 块较高、140 块较低、29 块持平。两块最大绝对差分别出现在 scan 网格索引 `(-1, 3, -18)` 和 `(-8, 9, -18)`，120k−60k 为 **−4.095** 和 **+3.656 个百分点**。对应激光体素数为 14,849 与 8,908。空间记录共 11,335 行，坐标取自官方 scan 坐标。 [空间召回图](recall_spatial_blocks.png) · [三维空间分块 CSV](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m5_mesh_convergence_01/summary/spatial_blocks.csv)

32 组测量在四个逻辑 CPU 上共用 340.00 秒墙钟，启动和参考域准备约 15.21 秒，准备阶段 RSS 峰值 2,462 MiB。2M 两路每组耗时中位为 13.10 / 13.02 秒，4M 为 24.35 / 23.86 秒。4M 两路单臂峰值约 1,552 MiB，包括共享的激光点和树。4M 的精确两向最近邻搜索中位耗时约 21.37 / 20.61 秒，每组预测体素中位为 1,387,191 / 1,389,096。扫描树重复使用，反向树逐臂建立。 [运行记录](M5_run.json) · [墙钟与终端日志](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m5_mesh_convergence_01/measure.log)

审阅时先看收敛图上排 5、10、20 mm 的尺度变化，再看排名图每个预算的三次 seed 和配对差区间。指定 5 mm 指标时，现有预算和区间支持将两网格的静态表面分数视为接近。若需复核局部差异，使用空间图定位 XY 列，再在三维表检查分母与 Z 层。

## 复现

从 Phase II 工作树根目录执行。使用 D6 已有的 PGSR CPU 解释器保留 Open3D 0.19.0，并按环境选择四个可用逻辑 CPU。图用已有 vidmap 环境的 Matplotlib。

```bash
m5_work=../fly2twin_work
m5_code=study/phase2/2026-12-01/M5_mesh
m5_run="$m5_work/phase2_20261201/m5_mesh_convergence_$(date -u +%Y%m%dT%H%M%S)"
m5_python=/home/dongxianghong/projects/s20_work/method_baselines/environments/pgsr_r0/bin/python
m5_plot_python=/home/dongxianghong/projects/s20_work/vidmap_s20_pilot/environment/vidmap-py310/bin/python
mkdir -p "$m5_run"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/usr/bin/time -v taskset -c 24-27 "$m5_python" -B -u "$m5_code/measure.py" \
  --work "$m5_work" --out "$m5_run/results" --workers 4 > "$m5_run/measure.log" 2>&1
OPENBLAS_NUM_THREADS=4 taskset -c 24-27 "$m5_python" -B "$m5_code/summarize.py" "$m5_run/results" "$m5_run/summary"
MPLCONFIGDIR="$m5_run/mpl" "$m5_plot_python" -B "$m5_code/plot.py" "$m5_run/summary" "$m5_run/figures"
```
