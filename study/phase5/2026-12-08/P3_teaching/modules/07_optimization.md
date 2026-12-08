# 07 Photometric Loss、Depth Loss 与 3DGS 优化

## 直觉

Photometric loss 把渲染画面拉向相机实拍，深度先验帮助确定沿射线的结构。两者可能在错配、遮挡和低纹理区域给出不同梯度。Adam 逐次更新 Gaussian 参数，细化策略按计划修改模型容量。

## 公式

\[
L=0.8\,\mathrm{MAE}(I,\hat I)+0.2(1-\mathrm{SSIM}(I,\hat I))
+\lambda_d\,[1-\rho((\hat z_M)^{-1},(z^*_M)^{-1})]+\lambda_a L_{\mathrm{aniso}}.
\]
\[
\rho(x,y)=\frac{\sum_{p\in M}(x_p-\bar x)(y_p-\bar y)}
{\sqrt{\sum_{p\in M}(x_p-\bar x)^2\sum_{p\in M}(y_p-\bar y)^2}}.
\]

## 变量

\(I,\hat I\) 是同相机同栅格的目标和渲染颜色，\(M\) 是可用深度像素，\(\hat z_M,z^*_M\) 是渲染 expected depth 和教师 camera-z。\(\rho\) 是 Pearson 相关，代码保护小分母。\(\lambda_d\) 是深度权重，\(L_{\mathrm{aniso}}\) 为长短轴比约束。可选相机残差另有正则；本页式子展示主训练项。

## 源码

[train.py](../../../../../recon/gaussian/train.py#L27) 的 `train` 调用 Adam 和策略回调；`mask.sum() >= 2` 时计算深度项。[losses.py](../../../../../recon/gaussian/losses.py#L4) 的 `inverse_depth_pearson`、`anisotropy` 实装两个先验。

## 真实输入

Truck G0/G1 固定 220 张训练 RGB、31 张开发图、40,000 个初始化点、15,000 次更新；同种子唯一干预是深度权重 0.1 与 0。 [训练矩阵](../../../../phase2/2026-12-01/M4_gaussian/experiment_matrix.csv)

## 真实输出

每个臂的损失和训练统计、最终 Gaussian PLY，以及独立读回之后的 31 个固定视角外观和激光表。 [逐视角结果](../../../../phase2/2026-12-01/M4_gaussian/per-view.csv) · [训练曲线](../../../../phase2/2026-12-01/M4_gaussian/curves.csv)

## 成功案例

Truck G0 两种子 5 cm 激光命中分别为 63.903%、59.424%，同种子关深度为 54.880%、53.526%；分母各为 3,444,086 个官方参考投影像素。 [正式训练记录](../../../../phase2/2026-12-01/M4_gaussian/M4_fullscale_gaussian_validation.md)

## 失败案例

Phase IV 的 G3/42 将有效域中 11.46% 的冲突像素置半权，目标区 5 cm 命中提高 4.68 个百分点，全图命中下降 5.107 个百分点，PSNR 降 1.004 dB。归一化的相关项会使局部权重变化传递到整个受监督帧。 [冻结设计与负结果](../../../../phase4/2026-12-08/R_research/adaptive_depth_supervision.md)

本轮 outdoor1 A2 的 4 张新增 RGB 有 95/2,000 次访问，实际深度监督更新从 2,000 减至 1,905 次。累积有效深度像素及固定点云身份保持相同；预算重新分配是这一干预的一部分。种子 42 未通过冻结护栏。 [预注册预算](../../P1_s20_rgb_coverage/experiment_design.md) · [本轮计数](../../P1_s20_rgb_coverage/metrics_summary.json)

## 动手

分别读两种子的 G1−G0 同种子差分。以 \(x=1/[1,2,4]\) 举例，先预测再用计算器验证把 \(x\) 乘 2 或加 0.1 时的相关值。说明 A2 的 RGB-only 帧怎样显式记录零有效深度，并指出哪些初始化、访问预算和评价身份需保持可比。用 `rgb_only_frame_ids`、`depth_loss_eligible_steps`、`train_prior_valid_pixels` 核对本轮入口的计数口径。 [本轮训练代码](../../P1_s20_rgb_coverage/train.py#L22)

```bash
python3 study/phase5/2026-12-08/P3_teaching/hands_on/probe.py scores --seed 42
python3 study/phase5/2026-12-08/P3_teaching/hands_on/probe.py scores --seed 43
```

## 常见误解

逆深度 Pearson 对正线性变换不敏感，较小损失可以和绝对 z 偏差同时出现。有 RGB 无深度的样本仍能提供光度梯度；深度项由有效掩码决定。

## 验收题

完成 [07 优化](../quizzes/questions.md#07-优化) 的三道题，说明 S55/S80 和 G0/G1 的干预差别。

## 上下游

M06 决定初始参数与拓扑调度，M03–05 决定教师有效域。M08 用固定相机和独立激光检验训练所得。
