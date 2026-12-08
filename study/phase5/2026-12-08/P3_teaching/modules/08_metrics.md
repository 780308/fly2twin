# 08 PSNR、SSIM、LPIPS 与激光几何评价

## 直觉

像素误差、区域结构、感知特征和空间距离回答不同问题。同一幅图可以像素均值改善却出现局部高风险缺陷。明确相机、掩码、尺度、深度定义和分母后，才能在两个模型之间对照。

## 公式

\[
\mathrm{PSNR}=10\log_{10}(L^2/\mathrm{MSE}),\quad
\mathrm{SSIM}(x,y)=\frac{(2\mu_x\mu_y+C_1)(2\sigma_{xy}+C_2)}
{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)}.
\]
\[
\mathrm{LPIPS}\approx\sum_l\operatorname{mean}_{p}\|w_l\odot(\hat f_{l,p}(x)-\hat f_{l,p}(y))\|_2^2,\quad
H_{5\,\mathrm{cm}}=\frac{\sum_{p\in\mathcal R}\mathbf 1[\text{valid}_p\land|z_p-z^*_p|<0.05\,\mathrm m]}{|\mathcal R|}.
\]

## 变量

\(x,y\) 是参考与渲染，\(L\) 是像素范围，\(\mu,\sigma\) 为局部均值、方差或协方差，\(C_1,C_2\) 稳定低对比窗。LPIPS 的 \(\hat f\) 是网络各层通道归一化特征、\(w_l\) 为学习的通道权重。\(\mathcal R\) 是冻结激光参考像素，\(z_p,z^*_p\) 为统一到米制的渲染与参考 camera-z。点集的双向近邻距离与这个投影指标分别报告。

## 源码

[evaluate.py](../../../../../recon/evaluation/evaluate.py#L9) 的 `evaluate` 分别记录固定相机和使用目标图优化后的结果。[geometry_score.py](../../../../../scripts/truck/geometry_score.py#L33) 的 `sim3`、`evaluate` 与 [measure.py](../../../../phase2/2026-12-01/M5_mesh/measure.py#L56) 的 `scores` 提供独立几何的配准、距离和双向分数入口。

## 真实输入

Truck 31 张固定相机、对应实拍、官方激光与用训练相机拟合的 Sim(3)。Windsor 22 张开发图只有外观及其自有工作坐标范围内的几何查询证据。 [Truck 配准与域](../../../../phase4/2026-12-08/R_research/regional_error_analysis.md) · [Windsor 资产](../../../../phase4/2026-12-08/W_windsor/W3_final_assets/asset_readback.json)

## 真实输出

固定相机逐图与均值、最差视角、各自阈值命中数和分母。对于先对齐目标图的结果，记录独立组名和对齐参数。 [Truck 逐帧](../../../../phase2/2026-12-01/M4_gaussian/per-view.csv)

## 成功案例

Truck Phase IV 读回六模型共 186 张，固定 RGB 重现历史 PNG，同一激光分母及各 5/10 cm 分子均复算吻合。 [重开回执](../../../../phase4/2026-12-08/R_research/reopen_receipt.json)

## 失败案例

G1/42 的平均 PSNR 比 G0/42 高 0.112 dB，帧 48 却从约 22.82 降到 10.69 dB，画面前景出现浅色遮蔽。两臂的 5 cm 命中下降约 9.02 个百分点。 [固定视角图](../../../../phase2/2026-12-01/M4_gaussian/seed42_fixed_defects.jpg) · [正式配对表](../../../../phase2/2026-12-01/M4_gaussian/paired_metrics.csv)

Phase V 的 outdoor1 A2 相对 A0，早四图停车代理 ROI 的 RGB MAE 上升 0.540%（合计 105,674 有效像素），晚四图近地代理 ROI 上升 26.049%（104,855 像素），8 图 PSNR 下降 0.722 dB，LPIPS 上升 0.02692。ROI 统计按等相机平均。原漫游的 8.70 s、60.83 s 位置没有对应实拍目标图，单独查看配对视频证据。 [逐 ROI](../../P1_s20_rgb_coverage/roi_metrics.csv) · [漫游回执](../../P1_s20_rgb_coverage/paired_walkthrough_receipt.json)

## 动手

打开 [实践 C](../hands_on/C_metrics.md)，先算每臂 5 cm 命中率和最差帧，再检查 31 张等帧均值。另选择一帧把缺失预测保留在激光分母，试算只取 covered pixels 会怎样改变命中率及解释。

## 常见误解

PSNR 单位为 dB，逐帧 PSNR 的算术均值与合并 MSE 后转 dB 通常不同。单个阈值的几何命中也只覆盖其定义的观测域。

## 验收题

完成 [08 评价](../quizzes/questions.md#08-评价) 的三道题并附固定相机比较口径。

## 上下游

M01–02 固定相机和数据分区，M06–07 产出可读回 Gaussian，M09–10 将可观测几何和米制误差纳入碰撞资产验证。
