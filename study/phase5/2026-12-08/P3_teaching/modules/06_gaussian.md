# 06 Gaussian 初始化、SH、Densification 和 Pruning

## 直觉

融合点只是带颜色的位置。初始化把部分点变成三维软椭球，赋予尺寸、朝向和不透明度。渲染按投影覆盖和深度顺序合成颜色。球谐表示颜色随观察方向变化；训练中的分裂、复制与剪枝重新分配表示容量。

## 公式

\[
\sigma_i=\sqrt{(d_1^2+d_2^2+d_3^2)/3},\quad
\Sigma_i=R(q_i)\operatorname{diag}(\sigma_{ix}^2,\sigma_{iy}^2,\sigma_{iz}^2)R(q_i)^\top,
\quad c_i(\hat d)=\sum_{\ell=0}^{L}\sum_{m=-\ell}^{\ell}a_{i\ell m}Y_{\ell m}(\hat d).
\]
\[
C(u,v)=\sum_i T_i\alpha_i(u,v)c_i,\qquad T_i=\prod_{j<i}(1-\alpha_j(u,v)).
\]

## 变量

\(d_k\) 是初始点三名最近邻的距离（自身除外），\(q_i\) 是四元数，\(\Sigma_i\) 是三维协方差，\(Y_{\ell m}\) 是球谐基，\(a\) 是每通道系数，\(\alpha_i\) 是该像素的有效不透明度，\(T_i\) 是按前后顺序累计的透射率。SH3 每通道有 16 个系数，三通道合计 48。

## 源码

[render.py](../../../../../recon/gaussian/render.py#L6) 的 `initialize` 和 `render`， [strategy.py](../../../../../recon/gaussian/strategy.py#L19) 的 `BaselineStrategy.step_post_backward`，以及 [schedule.py](../../../../../recon/gaussian/schedule.py#L3) 的 `schedule`。独立读回入口见 [scene.py](../../../../../recon/io/scene.py#L51) 的 `read_gaussians`。

## 真实输入

Windsor 固定 40,000 个初始索引，归一化后的均值、颜色、三近邻尺度及对应相机。样例云行 121,912 被采样为初始 Gaussian 行 5,647。 [像素到初始行](../../../../phase4/2026-12-08/teaching/pixel_trace.json)

## 真实输出

Windsor 512/42 15k 完整 SH3 PLY 有 669,540 个 Gaussian，含 3 个 DC 和 45 个高阶 SH RGB 系数。W3 单独重开真实 PLY 和相机在共同 1024×576 栅格重绘 22/22 张。 [完整资产](../../../../phase4/2026-12-08/W_windsor/W3_final_assets/asset_readback.json) · [重开回执](../../../../phase4/2026-12-08/W_windsor/W3_final_assets/standalone_reopen.json)

## 成功案例

512/42 的同训练轨 2k、8k、15k 拓扑均为 669,540 个，固定 512 栅格 22 图的平均 LPIPS 逐次由 0.22535 降至 0.14121、0.11962。增密结束后已有参数继续优化。 [复跑与分布](../../../../phase4/2026-12-08/W_windsor/W1_training_steps/README.md)

## 失败案例

历史 2k、同种子本轮 2k 前缀和严格 2k 复跑在原帧 2623 分别得到 19.426、25.210、18.494 dB，拓扑也有差异；历史同一 PLY 重绘吻合。先定位训练哪次细化分歧，随后再归因于参数、调度或非确定过程。 [2623 局部对照](../../../../phase4/2026-12-08/W_windsor/figures/w1-2623-2k-variability.jpg) · [独立复核](../../../../phase4/2026-12-08/independent_review.md)

## 动手

运行项目真实的默认调度函数。读取实际 Windsor W1 的 `frozen_plan` 与回执，写出默认 2k、15k 调度为何不能代替同轨冻住的计划。再把像素回执的 DC 系数还原为三通道颜色，说明它与体素平均颜色的关系。

```bash
python3 -c 'from recon.gaussian.schedule import schedule; print(schedule(154, 2000)); print(schedule(154, 15000))'
```
[同轨计划入口](../../../../phase4/2026-12-08/W_windsor/train_windsor.py)

## 常见误解

Gaussian 数量增长会改变容量和文件大小。尾部外观、渲染效率和几何仍需各自测量。初始化行号只追到初始 Gaussian；训练中的删点和分裂会改变终点索引。

## 验收题

完成 [06 Gaussian](../quizzes/questions.md#06-gaussian) 的三道题，再提交调度函数的实际输出。

## 上下游

M05 提供初始均值与颜色，M07 更新参数和渲染，M08 分别评估外观和几何，M09 另行决定可供碰撞使用的几何层。
