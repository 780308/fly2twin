# 03 VGGT 深度、camera-z 与置信度

## 直觉

像素只给出观察方向，depth 给沿该方向的三维位置。这里的 VGGT 深度是沿相机前向轴的坐标，离主点越远，轴向深度与从镜头到点的直线长度差越明显。置信度帮助筛选像素，还要检查边缘、相机、跨视角支持和尺度来源。

## 公式

\[
r=K^{-1}[u,v,1]^T,\quad z=s_w d_w,\quad X_c=z r,\quad X_w=R_{wc}X_c+t_{wc},\quad \ell=\|X_c\|_2=z\|r\|_2.
\]
当前核心的源掩码还要求 \(q>\operatorname{median}(q)\)、\(z>0\) 及局部 \((z_{\max}-z_{\min})/\max(z,10^{-6})\le0.03\)。

## 变量

\((u,v)\) 是深度模型栅格中的列和行，\(d_w\) 是窗口输出的 camera-z，\(s_w\) 把窗口单位转为轨迹参考单位。\(q\) 是模型输出的置信度，\(\ell\) 是沿射线的距离。\(R_{wc},t_{wc}\) 来自 `c2w`。

## 源码

[depth_vggt.py](../../../../../scripts/truck/depth_vggt.py#L125) 的 `run_model`、`verify_prediction` 产生并校验深度与置信度。[fusion.py](../../../../../recon_core/fusion.py) 的 `confidence_mask` 和 `supported_points` 负责门限与反投影。

## 真实输入

Windsor 原第 18 帧的 392×224 深度栅格，窗口 K000，像素 (192,112)。同一回执保存相机内参、`c2w`、预测深度和置信度。 [像素读回](../../../../phase4/2026-12-08/teaching/pixel_trace.json)

## 真实输出

窗口深度与置信度数组、通过掩码的像素及对应相机点与世界点。Windsor 读回明确采用 SfM 工作单位。 [原追踪函数](../../../../phase4/2026-12-08/teaching/trace_pixel.py) · [真实点位图](../../../../phase4/2026-12-08/teaching/pixel_trace.png)

## 成功案例

该点预测 camera-z 为 0.527124，置信度 5.99635 超过本帧中位 5.88660，缩放后轴向为 1.196088 工作单位，掩码通过。 [逐字段回执](../../../../phase4/2026-12-08/teaching/pixel_trace.json)

## 失败案例

同一 Windsor 像素投到邻帧 2066 时，投影 camera-z 约为 1.232，邻帧观测约为 2.546，拒绝该邻帧支持。Truck 的激光域也显示置信度分组差值的块区间跨零。 [真实冲突](../../../../phase4/2026-12-08/teaching/pixel_trace.json) · [置信度分组](../../../../phase4/2026-12-08/R_research/regional_error_analysis.md)

## 动手

先用回执里的 \(K,u,v,d_w,s_w\) 手算射线、三维坐标和长度，再运行。把射线误归一化后乘 camera-z，计算会导致的相机前向误差，说明一处比中心更容易看出该错误的位置。

```bash
python3 study/phase5/2026-12-08/P3_teaching/hands_on/probe.py pixel
```

## 常见误解

置信度超过中位只说明相对筛选结果。相机畸变、错误配准和有偏深度都可能通过单帧阈值。S20 outdoor1 的 PGSR expected depth 是另一来源，阅读时沿它自己的域和单位。

## 验收题

完成 [03 深度](../quizzes/questions.md#03-深度) 的三道题，并写明原生深度和工作深度的单位。

## 上下游

M02 为反投影提供同栅格相机。M04 解窗口因子，M05 用缩放深度和邻帧验证空间一致。
