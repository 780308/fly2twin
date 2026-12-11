# TUM 视觉重建方法

| 方法 | 核实的机制 | 本轮用法 |
| --- | --- | --- |
| Vanilla 3DGS | 从相机标定得到的稀疏点开始，交替优化高斯和密度，并用可微可见性排序渲染。 [Kerbl 等](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) | T1 用固定动捕位姿三角化训练 RGB 特征，使用 gsplat 光栅化与 Fly2Twin 密度控制，以 RGB 重建损失训练。2,000 步验证本地基线的表现。 |
| IndoorGS | 结合线段、近似平面和 SfM 作为种子，为不同几何类型调整密度控制和损失。 [Ruan 等，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Ruan_IndoorGS_Geometric_Cues_Guided_Gaussian_Splatting_for_Indoor_Scene_Reconstruction_CVPR_2025_paper.pdf) | 线和平面可以针对处理支架细边或弱纹理墙的几何破碎。在未来对照中优先从训练 Kinect 深度提取可验证的平面和法线。 |
| GaussianRoom | 联合神经 SDF 和 Gaussian，SDF 指导增密和裁剪，并加入法线、边缘正则。 [Xiang 等](https://arxiv.org/abs/2405.19671) | 联合优化带来新的网络、采样和调参成本。本轮保留表面误差与局部法线作为下一轮方法选择证据。 |
| RGB-D Surface Reconstruction Using 3D Gaussian Splatting | 独立 RGB-D 表面重建工作，DOI 为 `10.1109/ICTC62082.2024.10827483`。发布方页面只开放书目信息和访问验证。 [IEEE](https://ieeexplore.ieee.org/document/10827483/) | RGB-D 初始化及训练深度来自已经验证的 Fly2Twin 实现。 |
| Fly2Twin 与 PGSR | 主线已有 TSDF 或融合点初始化、可插入外部深度、深度相关损失及固定相机评价。PGSR 在其他场景以历史先验出现。 [深度输入约定](../../../../recon/docs/INPUTS.md) · [训练损失](../../../../recon/gaussian/losses.py) | T2 使用真实 Kinect 量测，复用原生逐帧逆深度 Pearson；该损失本身对逆深度的仿射变化不敏感，绝对米制来自输入动捕和初始化。 |

T3 暂缓实施。共同法线 P50 为 51.47°，细边和宽平面仍可见深度噪声。当前 91 张留出结果已经用于诊断，后续若试用绝对 z、平面、法线或 SDF 约束，应预先锁定另一套独立验证，再规定单变量对照。
