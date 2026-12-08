# 05 多视图一致性和点云融合

## 直觉

把每张深度图变成三维点后，问其他看得到该位置的相机是否在相近深度也观测到表面。证据通过的点进入体素，近邻同格的点和颜色求平均，形成更紧凑的初始云。

## 公式

\[
X_j=R_{wj}^{\top}(X_w-t_{wj}),\quad
q_j=\operatorname{round}(\pi_{K_j}(X_j)),\quad
e_j=|\log(D_j(q_j)/X_j^z)|,\quad
S=\sum_{j\in V}\mathbf 1[e_j<\tau].
\]
\[
k=\left\lfloor(X_w-o)/h\right\rfloor,\qquad
\bar X_k=\frac{1}{|A_k|}\sum_{X\in A_k}X.
\]

## 变量

\(V\) 是投影在界内且在相机前方的邻居，\(D_j\) 为邻帧深度，\(\tau\) 为 log 深度比阈值；\(k,o,h,A_k\) 分别为体素索引、体素原点、边长和已通过点集合。通用核心默认门限为 0.03，支持门为 \(\min(m,\max(|V|,1))\)，并有源深度范围、边缘、置信度和采样步幅要求。实际实验以具体运行配置为准。

## 源码

[fusion.py](../../../../../recon_core/fusion.py) 的 `partners` 可将近邻关系对称化，因此一个像素验到的候选可能多于单侧选邻上限六个。`frame_points`、`supported_points`、`voxel_down_sample` 分别做批量验证、点查询、均值体素化。`adaptive_cloud` 进一步按点预算重采样。

## 真实输入

Windsor 冻结的内参 `K`、`c2w`、工作深度／有效掩码与 RGB，真实第 18 帧的样例还保留八个邻帧检查。 [像素与邻帧回执](../../../../phase4/2026-12-08/teaching/pixel_trace.json)

## 真实输出

Windsor 冻结融合云有 235,189 点，样例落在云第 121,912 行的体素。S20 输出还有按同一开发相机计算的投影像素覆盖表。 [Windsor 交付读回](../../../../phase4/2026-12-08/W_windsor/W3_final_assets/asset_readback.json) · [S20 点投影表](../../../../phase4/2026-12-08/S_s20/point_projection.csv)

## 成功案例

同一 outdoor1 80 张 RGB，55→80 份教师深度使融合点数由 165,283 变为 228,413，末四视角投影覆盖由 7.30% 到 56.22%。 [Phase IV 55/80 复核](../../../../phase4/2026-12-08/independent_review.md)

## 失败案例

Windsor 第 2066 帧的 log 比约 0.726，超过 0.03 门限；其余支持仍能让源点通过。S20 1050 后段整体覆盖改善后，下中部道路格仍存在裂状缺口。 [Windsor 单点](../../../../phase4/2026-12-08/teaching/pixel_trace.json) · [S20 第 1050 帧](../../../../phase4/2026-12-08/S_s20/figures/fixed_1050.jpg)

Phase V 的 A2 与 A0 固定同一份 228,413 点初始化云，8 个开发相机的点云投影覆盖均值都为 54.4563%。训练后的点数和画质另行检验。 [本轮点云、轨迹与外观对照](../../P1_s20_rgb_coverage/metrics_summary.json)

## 动手

执行两次 `pixel`，把阈值从 0.03 改到 0.005。记录每次支持分子、界内分母与未通过邻帧 ID。用 `coverage` 核对早晚四图的观测像素分母，回到逐图表选一个全图改善但某子区下降的例子。阈值练习只重算已记录的单点邻接门限，输出中的云行保留原始回执。

```bash
python3 study/phase5/2026-12-08/P3_teaching/hands_on/probe.py pixel --threshold 0.03
python3 study/phase5/2026-12-08/P3_teaching/hands_on/probe.py pixel --threshold 0.005
python3 study/phase5/2026-12-08/P3_teaching/hands_on/probe.py coverage
```

## 常见误解

投影命中率衡量投影完整性，点云可能命中同一像素而深度偏移。多视图一致也可能共同保留同源教师的有偏表面。

## 验收题

完成 [05 多视图融合](../quizzes/questions.md#05-多视图融合) 的三道题并附上两次探针差异。

## 上下游

M02–04 提供投影、深度与同窗单位。融合云提供 M06 初始化，也可以单独为 M08 提供与激光比较的几何表示。
