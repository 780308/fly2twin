# 02 相机内参、SfM、增量式与全局式、BA

## 直觉

SfM 让不同照片中同一物体的像素观测找到彼此，再共同确定相机和稀疏点。增量式通常从种子对逐张注册、三角化并分轮优化。全局式通常先为姿态图估计相对运动，再聚合求全局姿态和点。BA 让已有相机、内参和点一起降低重投影误差，可优化的参数取决于配置。

## 公式

\[
X_c=R_{cw}X_w+t_{cw},\quad
\pi_K(X_c)=\left(f_xX_c^x/X_c^z+c_x,\ f_yX_c^y/X_c^z+c_y\right),\quad
\underset{R,t,X,K}{\arg\min}\sum_{ij\in\mathcal O}\rho(\|u_{ij}-\pi_{K_i}(R_{cw,i}X_j+t_{cw,i})\|^2).
\]

从去畸变栅格以像素中心规则缩放，\(f'_x=s_x f_x\)、\(c'_x=s_x(c_x+0.5)-0.5\)，纵轴同理。实际应核对产生新栅格的采样约定。

## 变量

\(X_w,X_c\) 是世界和相机点，\(R_{cw},t_{cw}\) 属于 world-to-camera。相机中心 \(C_w=-R_{cw}^{\top}t_{cw}\)。\(K\) 的 \(f_x,f_y\) 为像素焦距，\(c_x,c_y\) 为主点。\(\mathcal O\) 是已匹配像素观测，\(\rho\) 是鲁棒损失。

## 源码

- [sfm.py](../../../../../recon/video/sfm.py#L331) 的 `main` 分派 `pc.incremental_mapping` 与 `pc.global_mapping`，`export` 导出去畸变后的相机。
- [ba.py](../../../../../recon/poses/ba.py#L8) 的 `build` 是外部姿态先验约束的 BA 入口。[compare_cameras.py](../../../../phase3/2026-12-05/Windsor_selection/compare_cameras.py#L30) 的 `get_camera_metrics` 与 `gate` 实施前端比较。

## 真实输入

Windsor A/B 的源 PTS 对齐、冻结 22 张开发图，以及两个各 176 张图的相机求解结果。 [相机对照](../../../../phase3/2026-12-05/Windsor_selection/camera_comparison.md)

## 真实输出

Windsor 的针孔相机包、开发相机身份、相邻轨迹统计与门判定。Phase IV 训练重复使用同一个相机源 NPZ。 [相机门回执](../../../../phase3/2026-12-05/Windsor_selection/camera_gate.json) · [配对相机身份](../../../../phase4/2026-12-08/W_windsor/W2_resolution/paired_input_audit.json)

## 成功案例

Windsor A 注册 176/176，413,038 条像素观测的平均重投影误差约 0.532 px。Truck 全量训练沿用增量式 COLMAP，251/251 注册且保留 220/31 角色。 [Windsor 相机统计](../../../../phase3/2026-12-05/Windsor_selection/camera_gate.json) · [Truck 正式实验](../../../../phase2/2026-12-01/M4_gaussian/M4_fullscale_gaussian_validation.md)

## 失败案例

Windsor B 也全注册，但相邻共享轨迹 P10 仅提高 1.79%，中位数下降 0.40%，未达到预先冻结的至少一项提升 5% 的门槛。Truck 的一次全局式旋转平均出现约束冲突，改权重后旧位置修复却新增 176.32° 跳变。 [Windsor 筛查结论](../../../../phase3/2026-12-05/Windsor_selection/backend_comparison.md) · [Truck 前端定位](../../../../phase2/2026-12-01/M2_glomap/failure_localization.md)

## 动手

运行下列命令，从 `adjacent_edge_metrics.all.shared_sparse_tracks` 读 A/B 的 P10 与中位数。自行复算相对变化和门判定，说明哪个分母属于图像数、哪个属于像素观测数。如果要用颜色图检查前端，先固定同一去畸变域和相机身份。

```bash
python3 study/phase5/2026-12-08/P3_teaching/hands_on/probe.py cameras
```

## 常见误解

全注册只说明图像进入重建。重投影误差低仍可能遇到局部错误、全局尺度未定或姿态跳变。固定开发相机参与过 SfM 时，应在报告中写清外观留出和位姿估计的边界。

## 验收题

完成 [02 相机位姿](../quizzes/questions.md#02-相机位姿) 的三道题，附 A/B 门证据。

## 上下游

M01 提供图像和源身份，M02 导出投影相机。M03 用同栅格内参反投影，M04 使用相机轨迹为尺度提供参考。
