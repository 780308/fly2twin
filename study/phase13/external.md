# 外部项目实际改变了什么

VR-Robo 解决“怎样在同一底盘状态下换视觉层”，Habitat-GS 解决“同一碰撞几何换通行表示后还能否信任路径”。本轮先查 `/home/dongxianghong/projects` 等现有目录。VR-Robo 直接复用 `/home/dongxianghong/projects/VR-Robo`；Habitat-GS 只找到旧文档快照，才在 `habitat/run_001` 单独取固定源码。补充项目只读公开材料，未在服务器增加这些工程的 checkout。全部时间见 [成本](cost.md)。

| 项目与等级 | 谁的实现，输入到输出 | 改变输入后的证据 | 采用范围 |
|---|---|---|---|
| [VR-Robo](https://arxiv.org/abs/2502.01536) L1 | [0d519b5 的 GSRenderer](https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/vrrobo_renderer/render_server.py)。从 Isaac Lab 状态追到底盘、相机和 SH3 投影，[逐函数与图 4](learn/03_vr_robo.md) | [接入前问题](vr/commitment.md)涵盖标准 320×180、道具和四元数 | 取相机与着色接口，未复现四足策略、强化学习或实机迁移 |
| L2 | `vr/preflight_001`，原版 CUDA 和官方场景及三色道具逻辑，进程内截取 RGB。官方 Drive 样例 HTTP 404，换自制四份 SH3 | [七帧图](vr/l2_pose_grid.png)，含平移、转向、复位及道具检查，较原位均差 12.31、35.88、0 灰阶 | 复现官方功能，自有输入。未开网络服务 |
| L3 | [改动后调用](../../scripts/phase13/vr/render.py) 官方模型读取与 RGB 光栅，去掉道具，支持实际偏心内参和裁剪。自写 [gsplat 观测](../../scripts/phase13/observe.py) 是 C 主臂，另输出 z 与 alpha | `vr/fr1_001` 602/602 同刻，VR 与 C 平均 RGB 差约 0.032 灰阶；fr1 和 fr3 两组图库、三组查询 100 次首位命中判定相同。另在 [412、440](evidence/vr_sync.json) 两次真实积分间隙同步取图 | 保留离线交叉检查和短同步探针。无 VR 深度借填，图像未进控制。不能把 A→C 全部变化归功于 VR。[命令、补丁、费用与失败](vr/README.md) |
| [Habitat-GS](https://arxiv.org/abs/2604.12626) L1 | [3cbb7d3 的 NavMesh 入口](https://github.com/zju3dv/habitat-gs/blob/3cbb7d3bba0a8b1b52fa377275b516f36bd38e10/tools_gs/generate_navmesh.py)，另循 Viewer 和 PointNav 到 CUDA、PathFinder。[论文图 3 与调用链](learn/04_habitat_gs.md) | 静态外观、碰撞与寻路分层 | 未测动态角色、长程 PointNav 或训练吞吐 |
| L2 | `habitat/run_001`，官方 [scene64](https://huggingface.co/datasets/RukawaY/gs_scenes/tree/9ea47e0f108f4d57db1087ab1468f320e729e72f) 与完整无头包，构建适配。另直接编译未改的 PathFinder 和 Recast/Detour | [两条可达 1.041/2.875 m，抬高终点 10 m 不可达](habitat/scene64_verification.json)。[转 30° 再复位](habitat/scene64_rgbd_report.json)每帧 76,800/76,800 个正深度，跨进程文件一致 | 高斯可见权重归一化光轴深度，独立于碰撞网格 |
| L3 | [自写坐标与 SH 变换](../../scripts/phase13/habitat/pack_tum.py) 后供官方读取。三场原始碰撞三角面经 [C++ 入口](../../scripts/phase13/habitat/nav.cpp) 烘焙，无人工修图、无预膨胀 | [fr1 t0412、t0440、复位](habitat/fr1_rgbd_report.json)。[三场 192 个点对](physical/admission_replay.md) 每条重查两遍，保留原始端点与桥接。另对 44 条开发查询复烘并追踪 [Recast](habitat/diagnostic.md) | D 只供候选与审查。[自写圆柱扫掠](../../scripts/phase13/physical/admission.py) 能标出分歧，独立正确数净增 0。未替代 MapGuard 或 PhysX。[运行账](habitat/STATUS.md) · [复跑](habitat/REPRODUCE.md) |

## 两张补充阅读卡

### NavGSim　若只有大场景高斯，如何制作可查询的地图

[项目与实验说明](https://github.com/2003jiahang/NavGSim/blob/d7b4607397afe3612e624f1ddf65807a26e7c0ed/README.md)用层次高斯组织大场景。读 [slice_volume.py](https://github.com/2003jiahang/NavGSim/blob/d7b4607397afe3612e624f1ddf65807a26e7c0ed/python_slice_extractor/slice_volume.py) 时先关注切片的高度范围和 `slice_map_meta.json`，它们决定图中一个像素在世界中的位置。目标点另存 `location.json`。[run.py](https://github.com/2003jiahang/NavGSim/blob/d7b4607397afe3612e624f1ddf65807a26e7c0ed/run.py) 可以先收集规划器引导的轨迹，[评测入口](https://github.com/2003jiahang/NavGSim/blob/d7b4607397afe3612e624f1ddf65807a26e7c0ed/eval/nonlearning_agents_smooth.py) 留有模型推理接入位置。值得借用的是切片元数据到世界坐标的显式转换，以及先保存轨迹、后换感知对照的方法。若把高斯密度切片直接当障碍，缺测和可穿过仍需区分。这里已有米制深度与独立参考，所以本轮维持原支撑与未知层，未运行 NavGSim。根代码 [Apache-2.0](https://github.com/2003jiahang/NavGSim/blob/d7b4607397afe3612e624f1ddf65807a26e7c0ed/LICENSE)，[层次高斯有单独条款](https://github.com/2003jiahang/NavGSim/blob/d7b4607397afe3612e624f1ddf65807a26e7c0ed/hierarchical_3d_gaussians/LICENSE.md)。

### YUBI-Real2Sim　如何知道换一个背景后任务有没有变

[论文](https://arxiv.org/abs/2610.17521)与[固定版说明](https://github.com/airoa-org/yubi-real2sim/blob/c1d5d416f2d42061e60c32cbb25de5cb6018f804/README.md)以 MuJoCo、Franka FR3 双臂操作、YUBI 和 OpenPI π0.5 做杯子放到盘子上的评测。背景 3DGS、桌面碰撞、运行网格和策略检查点分别管理，逐次尝试有分数、日志与影片。与本轮对应的借鉴是让碰撞场与相机输入逐条可追溯，保留同一次尝试的失败和评分。机械臂桌面任务不提供脚下连续支撑或轮驱通过证据，未移植策略。根代码标 Apache-2.0，GaussianWrapping 另有非商业限制，详见[许可段](https://github.com/airoa-org/yubi-real2sim/blob/c1d5d416f2d42061e60c32cbb25de5cb6018f804/README.md#license)。

## MILo 的触发条件

[MILo 论文](https://arxiv.org/abs/2506.24096)把可微网格提取放进高斯优化中，允许曲面损失回传给高斯参数。可从 [milo.functional 使用说明](https://github.com/Anttwo/MILo/blob/0c38aa65f8b768513964f13246ef1ae54f001c70/README.md) 和 [mesh_extract_sdf.py](https://github.com/Anttwo/MILo/blob/0c38aa65f8b768513964f13246ef1ae54f001c70/milo/mesh_extract_sdf.py) 区分训练约束与最终导出。我们的 C 期望 z 与网格首交在低位有明显差异；视点欠覆盖和两类深度定义本身都会产生差异。尚无同位实拍的低机位定位失败因果证据，独立 ICL 也没训练 C。本轮未启动联合优化。先做[有独立低位观测的证伪实验](research.md)。代码含 [Gaussian Splatting 条款](https://github.com/Anttwo/MILo/blob/0c38aa65f8b768513964f13246ef1ae54f001c70/LICENSE.md)及其他组件许可。

## 数据与发布范围

- TUM RGB-D SLAM Dataset and Benchmark，Jürgen Sturm、Nikolas Engelhard、Felix Endres、Wolfram Burgard、Daniel Cremers。[原始来源及许可](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本目录对照图含实拍裁排、降采样和自建场景渲染，影片为本轮模拟与离线渲染合成。
- ICL-NUIM，Ankur Handa、Thomas Whelan、John McDonald、Andrew J. Davison。[Living Room 场景与观测](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/iclnuim.html)，[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。[独立客厅表面](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/living_room.html)的建模者为 Jaime Vives Piqueres。比较图含本轮合成重投影、独立表面深度可视化和路径标注。原包、参考 OBJ 单独保存。
- A/B 包的机器人显示几何和运动模型由 [ROBOTIS TurtleBot3 2.3.7](https://github.com/ROBOTIS-GIT/turtlebot3/blob/90a68bd2e3c61c12966779da89d8eeaec82730e9/turtlebot3_description/package.xml) 转换。[源文件和改动](NOTICE.md)以及 [Apache-2.0 英文全文](../phase6/2026-12-08/P0_robot_model/robot_description/LICENSE-TurtleBot3)随[取回包](artifacts.md)附上。
- [VR 根 MIT 与组件声明](vr/README.md)分列。CUDA 补丁附[上游许可](../../scripts/phase13/vr/VR_ROBO_RASTERIZER_LICENSE.md)。[Habitat-GS 根 PRL、样例 Apache-2.0 与各组件](habitat/REPRODUCE.md)分列，使用范围为个人学术评估。未上传官方样例影像、上游工程、外部编译包、完整高斯、Isaac 环境或网络权重。已有软件依赖沿用[上一阶段](../phase12/reproduce.md)记录。

[研究结论](README.md) · [个人学习](learn/README.md)
