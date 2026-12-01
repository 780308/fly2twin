# 上游方法对照 · 2026-12-01

本次复跑固定在研究分支的基线 `69a38c381083ea61867e6cf852be31ff2521485a`。作者仓本次查询得到 `5c2961be13d3ace762c3d5a49c64bd723bbde914`。对照读实现时需要指明版本，尤其是位姿前端和高斯初始点的来源。[Fly2Twin 作者版固定源码](https://github.com/ZKHC-Lab/fly2twin/tree/5c2961be13d3ace762c3d5a49c64bd723bbde914) · [复跑固定源码](https://github.com/780308/fly2twin/tree/69a38c381083ea61867e6cf852be31ff2521485a)

| 环节 | 作者版做法 | 本地 Truck D |
|---|---|---|
| 输入与位姿 | 机载可取 LIO；作者版手机预设含 VGGT 窗口拼接、闭环和 BA，并假设步速 | 读取 251 张已有图像；从 B 的已验证匹配数据库增量求解，导入 D 相机到工作单位坐标 |
| 深度与窗口 | 离线默认首窗 40 帧，新增 30 帧、重叠 10 帧；机载另有 40 帧、共享 5 帧的设置 | 公共原版 VGGT-1B，16/12/4。显存、平移范围和重复图像推理次数共同决定窗口成本 |
| 融合与初始点 | 作者版本提供额外的宽松过滤点云作为高斯种子，保留高覆盖与严格观测两类点集 | 历史 D 用严格融合的 225,802 点，采样最多 40,000 点初始化训练；18 窗尺度以轨迹锚及相邻约束解算，回访关闭 |
| 深度监督 | 作者固定版本介绍对数深度差 | Truck 的训练器计算有效域上预测与先验逆深度的 Pearson 相关损失，同时有 RGB 和各向异性项 |

可从作者的窗口说明进入对应的预处理、第二点云生成与训练输入，再回到本地源码对同一个变量做核查。[作者方法说明](https://github.com/ZKHC-Lab/fly2twin/blob/5c2961be13d3ace762c3d5a49c64bd723bbde914/README.md#L55-L64) · [第二点云调用](https://github.com/ZKHC-Lab/fly2twin/blob/5c2961be13d3ace762c3d5a49c64bd723bbde914/recon/pipeline.py#L343-L380) · [Truck 初始化](../../../../scripts/truck/appearance.py) · [本地监督项](../../../../recon/gaussian/losses.py)

**候选实验。** 先固定相机、预测、训练有效域、点预算、采样种子和排程，仅改变初始化点的置信/距离筛选，比较同一开发图的覆盖、误差和激光几何。开发图上最差帧及未观测区域需要单列。这是基于两个版本差异提出的可检验问题，效果尚待实验。

**阅读问题。** VGGT 从一组 RGB 预测局部几何，哪些头在 Truck 实际运行？全局 SfM 怎样整合分散的相对约束？高斯的协方差和视角相关颜色为什么允许相似的图像由不同几何解释？附上对应作者资料。[VGGT 原论文](https://arxiv.org/abs/2503.11651) · [VGGT-Omega 作者权重说明](https://huggingface.co/facebook/VGGT-Omega) · [DA3 官方实现](https://github.com/ByteDance-Seed/Depth-Anything-3) · [GLOMAP 作者论文](https://www.microsoft.com/en-us/research/publication/global-structure-from-motion-revisited/) · [3D Gaussian Splatting 作者页](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)

## 第 7 天初步文献核对

| 本地可复现的现象 | 原论文或作者协议说了什么 | 本地还缺哪一步 |
| --- | --- | --- |
| Truck 上两个前端占用同一匹配库。全局解算的已拟合特征中位重投影误差更小，但三处光轴翻转 | Pan 等把全局流程拆为视图图标定、相对姿态分解、旋转平均、全局定位与 BA。原论文是多场景方法评价，Truck 的三处边需要本地逐边定位。[GLOMAP 论文](https://arxiv.org/abs/2407.20219) | 检查同一对帧的两视图约束、最终共同轨迹和相机方向。记录翻转最早出现的阶段。用第二个种子或另一条闭环轨迹检验是否复现。[同库前端](../experiments/E03_frontend/frontend_study.md) |
| 完全相同的 Truck 碰撞网格，取顶点和按面面积采样得到不同 5 mm F-score | Tanks and Temples 的 P 与 R 分别统计预测样本到扫描、扫描样本到预测的阈内比例。更换样本分布会改变这个统计量。2DGS 将显式表面表示与外观评价分别检验，这为实验设计提供对照。[官方评价公式](https://tanksandtemples.org/tutorial/) · [2DGS 论文](https://arxiv.org/abs/2403.17888) | 固定刚体/相似变换、裁剪、阈值与采样种子，在同一表面上增加采样预算并复核 P、R 各自如何收敛。精简面数后还要比较同一组射线。[相同网格的历史数表](../../../../reports/truck_refined/records/mesh-sampling.json) |

自由空间单列验收。Voxblox 以 TSDF 表面观测更新 ESDF 距离，引入观测空间及机器人规划所需的额外信息。本次 Truck 的资产查询只能说明射线与指定碰撞几何是否相交，导航所需的未观测区、地面、尺度和机体间隙要逐项建立证据。[Voxblox 论文](https://arxiv.org/abs/1611.03631)

这两项均有可检验的反例和下一步实验。已有文献已明确指出相关表示和评价因素，本周结论限于对应的工程现象。
