# Day 5 · Truck D40 融合与 Gaussian 受控实验

本轮用 40 张训练图、5 张冻结开发图完成 **11 组 × 500 步** gsplat 训练，11 份完整 SH3 PLY 已在后续进程从磁盘重开并逐视角校验。关闭深度损失使平均 PSNR 提高 **0.48 dB**，同一批激光投影像素的 5 cm 深度命中率下降 **5.07 个百分点**。关闭增密和剪枝后 PSNR 提高 **1.13 dB**，纹理变软，SSIM、LPIPS 和深度命中同时变差。增强融合支持门槛使深度命中率提高 **1.51 个百分点**，PSNR 降低 **0.25 dB**。没有一组同时改善各项筛选指标，因此本轮未启动新的 220 张正式训练。 [汇总 CSV](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/summary.csv) · [外观与几何散点图](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/figures/appearance-and-geometry.jpg)

## 实验控制

- 冻结数据为增量式 COLMAP 的 Truck D 前 45 帧，开发帧固定为 8、16、24、32、40。COLMAP 求解使用过全部 251 张照片。五张开发 RGB 仅用于本轮固定视角评分，融合缓存的五个对应槽均清空。所有组以种子 42 重放相同 500 个训练帧 ID，40 张训练图各访问 12 或 13 次，各 20 张。每组实测 6 个 Gaussian 参数组各执行 500 次 Adam 调用，相机更新 0 次。修剪和增密会改变单个 Gaussian 存在的步数，屏幕外和未启用 SH band 参数可能得到零梯度。 [冻结划分](../../../../../../fly2twin_work/sprint_20261201/d4_d40/prepared/selection.json) · [基线实际更新计数](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/baseline/train/train_stats.json) · [增密和帧访问图](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/figures/topology-and-visits.jpg)
- `c2w` 将右、下、前的光学相机坐标映射到右手世界系。原生 K 用整数像素中心，resize 保持半像素坐标关系，传给 gsplat 时主点加 0.5。归一化使用训练相机中心均值 `[-0.336736, 0.564959, -1.550336]` 和半径 **1.924630 工作单位**，所有组相同，训练 `scene_scale=1.1`。导出重开保存工作系，显示竖直用训练相机估计。 [基线身份](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/baseline/train/identity.json) · [导出场景](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/baseline/export/scene.json)
- 基线训练与评价都是 **640×357**。训练宽度消融用 **480×268**，所有评价仍用 640×357，固定原始位姿，保留整张 RGB，逐帧算 PSNR、SSIM 和 AlexNet LPIPS 再取算术平均。相机优化、外观优化、颜色对齐和开发 RGB 驱动的位姿校正均为 0 次。 [基线逐帧 RGB 指标](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/baseline/evaluation/ply/views.csv) · [实验登记](matrix.json)
- 初始化用每个来源点云的随机排列前 32,000 项，16k 组取基线同一排列的前 16,000 项。初始球状 Gaussian 的尺度按各自样本的 3 个最近邻距离平方均值开根计算，初始 opacity 为 0.10。16k 组同时体现降采样对初始邻域尺度的影响。每个融合消融使用各自点云，数量统一，训练监督始终取基线融合后的 VGGT-1B 光轴深度及训练掩码。revisit 组衡量其生成的初始点云对下游的影响，融合后新深度与点云联合使用的效果仍待测。 [训练入口](run_arm.py) · [基线融合登记](../../../../../../fly2twin_work/sprint_20261201/d5_fusion_d40/baseline/report.json)

### 固定几何域

官方 Truck 激光扫描 8,071,886 点，官方裁剪留下 7,143,563 点。沿用完整 D 220 对训练相机中心拟合的一个固定相似变换，尺度为 **1.862911 米/工作单位**，完整 D 的 31 对开发中心残差 P90 为 **5.53 mm**。这次几何检查未调用 ICP，并在投影前核验 45 个 D40 相机的 K 和 c2w 与完整 D 逐元素相同。五张开发图共 **553,136 个有效激光投影像素**，逐像素取最近正光轴深度。Gaussian 渲染用 alpha 加权期望光轴深度。命中要求 alpha ≥0.5、渲染深度为正且与激光的差值小于 5 cm，分母包括全部激光投影像素。历史 5 mm 双向点距 F-score 另有面采样和分母，单独查阅。激光可见表面投影、遮挡和半透明深度叠加会影响结果，按真实米换算只用于这项外部参考。 [激光投影和相似变换](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/geometry/geometry.json) · [投影代码](geometry.py) · [历史几何协议](../../../../../reports/truck_refined/geometry.md)

## 结果

### 训练消融

| 条件 | 初始→最终 Gaussian | 初始→最终 PSNR（dB） | SSIM ↑ | LPIPS ↓ | 投影深度 5 cm 命中率 ↑ |
|---|---:|---:|---:|---:|---:|
| 基线 | 32,000 → 205,814 | 9.73 → 14.79 | 0.5948 | 0.5120 | 44.49% |
| 深度损失 0.1 → 0 | 32,000 → 210,532 | 9.73 → 15.28 | 0.5999 | 0.5139 | 39.42% |
| 各向异性惩罚 0.1 → 0 | 32,000 → 207,263 | 9.73 → 15.22 | 0.5990 | 0.5039 | 43.89% |
| 初始化减半 | 16,000 → 231,878 | 9.47 → 15.30 | 0.5960 | 0.5089 | 39.27% |
| 训练宽度 640 → 480 | 32,000 → 248,373 | 9.73 → 15.11 | 0.5980 | 0.5074 | 43.48% |
| 关闭增密和剪枝，保留 opacity reset | 32,000 → 32,000 | 9.73 → 15.92 | 0.5449 | 0.6347 | 34.03% |

**深度监督。** 光度损失允许多种几何在颜色上给出接近的图像。基线与关深度分别有 246,090 和 218,058 个像素命中 5 cm 阈值，两者都覆盖约 99% 的固定激光像素。按每帧误差中位数再取五帧中位数，基线为 4.88 cm，关深度为 5.89 cm。关深度的 PSNR 五帧均有上涨。 [逐帧深度基线](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/baseline/evaluation/geometry.csv) · [逐帧深度关监督](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/no-depth/evaluation/geometry.csv)

**初始化与分辨率。** 16k 组从较低的初始 PSNR 得到较高的最终 PSNR，同时生长到 231,878 个 Gaussian，超过基线。训练宽度降至 480 后 Gaussian 增至 248,373，训练段实测 3.29 秒，高于基线 3.13 秒。这两组的容量变化和几何命中下降需要与 RGB 指标一起看。关各向异性惩罚仍学习三个独立轴，最终轴比 P90 从 2.704 到 2.714，惩罚只从轴比 10 以上开始生效。 [训练曲线](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/figures/training-curves.jpg) · [Opacity 与尺度分布](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/figures/Gaussian-distributions.jpg)

**拓扑变化。** gsplat 对屏幕梯度大的小 Gaussian 复制，大 Gaussian 分裂，并按 opacity 和尺度条件剪枝。500 步缩放排程的零基索引 9 至 249 每步调用一次增密与剪枝，共 241 次。基线合计复制 157,372、分裂 37,799、剪枝 21,357，账目得到最终 205,814。全部组在完成第 51、101、151、201 次更新后重置 opacity。只关闭拓扑操作时最终最大尺度中位数从 0.02043 增至 0.03359 工作单位，opacity 中位数从 0.0342 增至 0.0692，基线第 8 帧能分辨较多的车斗木板和轮胎边缘，关闭拓扑操作后边缘更软。 [基线拓扑事件](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/baseline/train/topology_events.json) · [基线与关拓扑的最佳最差对照](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/figures/training-views.jpg)

### 融合消融与初始点云

基线融合保留对每帧中位置信度严格筛选且局部连续的光轴深度，使用相邻视角的深度一致性，至少 2 个支持并按 0.02 工作单位体素归并。下表的点云投影覆盖用**完整融合点云**计算，光度和深度列来自各组等量 32,000 个初始 Gaussian 的本轮训练。 [融合上游计数、固定视角覆盖和激光点距离](../../../../../../fly2twin_work/sprint_20261201/d5_fusion_geometry/geometry.json) · [融合参数登记](../../../../../../fly2twin_work/sprint_20261201/d5_fusion_d40/baseline/report.json)

| 融合点云来源 | 融合点数 | 开发图投影像素覆盖 | PSNR（dB） | SSIM ↑ | LPIPS ↓ | 投影深度 5 cm 命中率 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| 基线 | 83,470 | 23.41% | 14.79 | 0.5948 | 0.5120 | 44.49% |
| 体素 0.02 → 0.03 | 36,199 | 12.01% | 14.63 | 0.5904 | 0.5148 | 40.49% |
| 支持数 2 → 3 | 82,640 | 23.20% | 14.54 | 0.5920 | 0.5089 | 46.00% |
| 深度对数比阈值 0.03 → 0.015 | 81,580 | 23.08% | 15.03 | 0.5926 | 0.5255 | 40.71% |
| 置信度分位 0.50 → 0.25 | 103,708 | 26.87% | 15.04 | 0.5973 | 0.5100 | 42.49% |
| 启用回访校准的云 | 70,987 | 20.98% | 14.94 | 0.5926 | 0.5185 | 42.48% |

体素从 0.02 扩大到 0.03，完整点云只保留基线的 43.37%，等量初始化后仍观察到覆盖、纹理和深度命中损失。支持数增至 3 的组在 5 cm 阈值下多命中 8,331 个像素，逐帧深度误差中位数汇总却高于基线（5.24 cm 对 4.88 cm）。置信度降到第 25 百分位提高初始覆盖 3.46 个百分点，在完整融合云评分中到激光的距离中位数从 25.88 mm 增至 29.30 mm，训练后的预期深度命中率下降 2.00 个百分点。 [同机位点云覆盖图](../../../../../../fly2twin_work/sprint_20261201/d5_fusion_geometry/D40-frame24-fixed-coverage.jpg) · [融合下游曲线](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/figures/fusion-curves.jpg) · [融合下游开发视角](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/figures/fusion-views.jpg)

## 从初始化到重开

训练从融合点的 XYZ/RGB 初始化均值和 SH 的常数项，优化均值、尺度、旋转、opacity 和 SH。每步把高斯投影至训练相机，用颜色与累计透射组合成 RGB。基线目标为 `0.8·L1 + 0.2·(1−SSIM) + 0.1·(1−Pearson(1/z_render,1/z_prior)) + 0.1·L_aniso`。倒深度相关对统一尺度变化不敏感，物理尺度需借助外部几何。SH 启用间隔 16，后端使用训练分辨率下的屏幕梯度触发拓扑变化。基线早期采样 11 点的 RGB loss 中位数为 0.304，最后采样 10 点为 0.148。 [训练循环](../../../../../recon/gaussian/train.py) · [损失实现](../../../../../recon/gaussian/losses.py) · [3D Gaussian Splatting 原论文和项目页](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)

打开开发视角图，左列为各组最差帧 8，右列为最好帧 40。每个拼图从左到右是原图、完整 PLY 重开渲染、RGB 误差热图。基线第 8 帧 12.27 dB，树冠、车斗右侧背景和车体轮廓有明显误差。第 40 帧 16.86 dB。对照第 8 帧的初始渲染，可以看出训练恢复了车轮、车斗边缘和地面线条，树冠仍有黑色空洞和模糊。 [第 8 帧初始化](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/baseline/evaluation/initial/8-pair.jpg) · [第 8 帧重新渲染](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/baseline/evaluation/ply/8-pair.jpg) · [第 40 帧重新渲染](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/baseline/evaluation/ply/40-pair.jpg)

重开进程先用 checkpoint 给出固定视角参考，再从 `scene.json` 读取导出文件与归一化参数，单独加载 full-SH PLY。11 组共 55 张重渲染，最大单通道差为 3 个 8 位等级，最差帧平均绝对通道差为 0.00053 个 8 位等级，低于约定的 0.1。导出相机档 45/45 的帧号、K、c2w 和分辨率逐项匹配输入。 [完整 SH3 PLY](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/baseline/export/gaussians.ply) · [导出完整点云](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/baseline/export/cloud.ply) · [PLY 校验和复核汇总](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/summary.json)

## 历史参照、资源和决定

历史 D-VGGT 的 2k、4k、15k 是同一 15k 排程的三个时间点，实测 18.17、19.03、19.77 dB，SSIM 0.6721、0.7259、0.7604，分母为 31 张完整 D 开发图。D40 只覆盖 Truck 的相邻短片段，40/5 划分和 500 步缩放排程都不同。短训实测的观测权衡只支持筛选，不支持给完整场景排序。本轮保留基线和可追溯的短训模型。 [历史步数台账](../../../../../../fly2twin_work/truck/comparison/checkpoints.csv) · [历史运行过程](../../../../../reports/truck_refined/closure.md)

实测 22 个 GPU 阶段累计墙钟 **92.36 秒**，本轮实验目录约 **1.2 GiB**，PyTorch 单组训练峰值保留 **0.605 GiB**，显卡启动空闲 6,524 MiB、最低 5,278 MiB、最高 43 °C，余量门槛为启动空闲的 20%。共享锁下首次重开曾遇到训练刚结束时的非空闲设备采样，调度器改为短暂复查后继续，已完成的基线训练复用。重开和统计均已完成，原失败门禁记录仍在运行目录。 [门禁采样](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/gpu-gates.jsonl) · [首次门禁日志](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/runner-detached.log) · [恢复后日志](../../../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/runner-resume.log)

### 复跑

从 Fly2Twin 冲刺工作树根目录执行。命名新的 `d5_gaussian*` 运行，融合和相机输入从此次已冻结的目录读取。

```bash
source scripts/truck/env.sh
day5_source=study/sprints/2026-12-01/experiments/day5_gaussian
day5_sprint="$FLY2TWIN_ROOT/../fly2twin_work/sprint_20261201"
day5_sprint=$(realpath "$day5_sprint")
day5_new="$day5_sprint/d5_gaussian_repeat"
day5_cpu="$FLY2TWIN_ROOT/../s20_work/method_baselines/environments/pgsr_r0/bin/python"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
"$day5_cpu" "$day5_source/geometry.py" "${day5_sprint%/*}" "$day5_sprint/d4_d40/prepared" "$day5_new/geometry"
python "$day5_source/run_matrix.py" "$day5_new"
"$day5_cpu" "$day5_source/summarize.py" "$day5_new"
python -m unittest discover -s "$day5_source" -p 'test_controls.py' -v
```
