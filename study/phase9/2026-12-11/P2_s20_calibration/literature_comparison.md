# 九楼 Camera–LiDAR 标定文献与实验选择

| 方法 | 在九楼检验的变量 | 代码和适用条件 |
| --- | --- | --- |
| 目标式平面／角点 | 棋盘格或 AprilTag 的已知几何和分布姿态可以同时约束近远深度、旋转和平移，也是检查厂商刚体猜测的对照。两段 CAL_DEV 内没有经过尺寸核验的标定靶；用于补采。 | Livox 公布手动对应标定工具，仓库验证的型号包括 Mid-40、Horizon、Tele-15；MID-360 需要转换点格式和实测验证。 [校准综述的馆藏条目](https://vufind2.lib.aegean.gr/EdsRecord/edsdoj%2Cedsdoj.76924ed4a38f4eab9ce98648fb7a3cab?sid=27570708) · [Livox 工具](https://github.com/Livox-SDK/livox_camera_lidar_calibration) |
| 天然边缘 | Yuan 等针对 Livox 的局部平面和深度连续棱边分析表明，分布和方向决定约束。C4 用 MID-360 逐点配姿，检测近远深度跳变的前景候选，匹配 RGB 边缘。C5 额外用墙地平面交线检查深度连续结构，以及门框深度跳变的支持。 | 原 C++/ROS 工具公开，示例是 Livox Avia 与 D435i。此处采用同类可解释残差，运行自有 CPU 代码；遮挡、稀疏采样、墙上字边缘和弱纹理仍能把最近边缘拉向错误结果。 [论文](https://arxiv.org/abs/2103.01627) · [原实现](https://github.com/hku-mars/livox_camera_calib) |
| 强度互信息 | Pandey 等优化图像强度与 LiDAR 反射强度的统计依赖。九楼有近暗远亮、玻璃和饱和窗；视场裁切和候选对应数量会改变统计量。要测试须对相同有效像素和遮挡保持控制。 | Wiley 提供方法摘要；当前流程未接入强度 MI。 [Pandey 等](https://onlinelibrary.wiley.com/doi/abs/10.1002/rob.21542) |
| 深度互信息 | Borer 等以深度对深度缓解强度关联问题，在 KITTI 和 KITTI-360 车载数据上检验初始化鲁棒性。九楼 C2 先检查视觉深度随姿态与尺度跨窗稳定性，C5 用逐像素深度和尺度比提供检验。 | 该候选需要同帧相机模型、可比较深度以及相同遮挡筛选。公开实现检索到第三方原型，当前实验未跑 D2D MI。 [WACV 论文](https://openaccess.thecvf.com/content/WACV2024/papers/Borer_From_Chaos_to_Calibration_A_Geometric_Mutual_Information_Approach_To_WACV_2024_paper.pdf) · [第三方实现](https://github.com/bachzz/AutoCalib_Lidar_Camera) |
| 手眼、连续时间与边缘两步法 | Yu 等先插值视觉与 LiDAR 轨迹并作手眼，再用共视边缘细化。C1/C3 检验设备时钟语义、固定与自由时差、三种轨迹插值、杠杆臂对块划分的敏感性。C4 分块独立比较空间和时间参数。 | Yu 等论文内含数据描述，本轮使用已有本地实现。时空综述强调去畸变和多轴激励，现有 MCU 时间标签仍缺实际曝光绑定。 [Yu 等](https://www.mdpi.com/2072-4292/15/23/5560) · [时空标定综述](https://www.mdpi.com/1424-8220/25/17/5409) |
| CalibRefine | 通过跨模态物体对应、迭代和注意力细化外参。原实验面向道路或交通设施；当前 Livox 室内的物体密度、采样模式、内参与遮挡分布均不同，且本项目还需独立的物理曝光时差。 | 原实现公开，XCalib 另提供特征对应基线权重。当前未验证 MID-360 室内权重和时差模型。 [论文](https://arxiv.org/abs/2502.17648) · [原实现](https://github.com/radar-lab/Lidar_Camera_Automatic_Calibration) · [深度标定综述](https://www.mdpi.com/1424-8220/24/12/3878) |
| VGGT | C2 单窗 8 张 RGB 同时推理，输出相机、光轴深度及置信图。外部 FAST-LIO 给相似变换的米制参考，额外检验未用于相似变换求解的中心和角度。 | 官方模型和代码公开。输出有视觉尺度自由度，坐标拟合前需核对 w2c 方向、轴和图像缩放／裁剪。相似变换仅在当前输入坐标内有量纲换算作用。 [论文](https://arxiv.org/abs/2503.11651) · [原实现](https://github.com/facebookresearch/vggt) |

ScienceDirect 综述全文接口返回访问错误，分类引用其馆藏摘要。其余所列论文的摘要或方法／实现章节可读。现场下一次最能区分故障来源的实验是同一套硬件先作多距离静态目标标定，再记录硬件事件到曝光的对应和独立多轴运动重复。
