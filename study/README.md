# Fly2Twin 学习索引

[项目全景与复现手册](PROJECT.md) · [实验结论与研究方向](RESEARCH.md) · [按阶段反查](#按阶段反查) · [分组材料目录](catalog/README.md) · [覆盖与历史映射](catalog/coverage.json)

初次接手可以先在仓库根完成下列两项，再按学习路线选择与手头任务有关的主题。两项都使用仓库随附的轻量证据。

```bash
python3 -B -m scripts.phase13.lesson pixel
bash maintenance/validate17.sh
```

第一项把相机深度变成世界点，再投到轮式机器人相机。预期得到约 3.725 m 的光轴深度。第二项通过独立检出执行第 16–17 阶段归档验收，其中包含 `new2_01_h018` 的五个候选。读这一帧时先按内点数选号，再打开独立真值核对。归档脚本使用冻结提交和 CPython 3.10。

## 学习路线

| 顺序与主题 | 前置与读法 | 学完动手核对 |
| --- | --- | --- |
| 1　采集、时间与标定 | 从 [Windsor 视频与关键帧](phase5/2026-12-08/P3_teaching/modules/01_capture.md) 和 [Truck 的数据划分](../reports/truck_refined/tutorial.md#1-从照片找视差并冻结评价划分) 起步。再对照 [S20 九楼的时基审计](phase3/2026-12-05/S20_calibration/clock_and_frame_audit.md)、[重采协议](phase3/2026-12-05/S20_calibration/recapture_protocol.md) 与 [第 XIV 阶段标定](phase14/evidence/sensor/README.md)。 | 按[输入契约](../recon/docs/INPUTS.md)列出帧、时间、K、分辨率、畸变及划分。标出时间来源和无同步证据的组合。进入第 2 项。 |
| 2　坐标、尺度与位姿 | 先完成第 1 项的帧表。读 [相机与 BA](phase5/2026-12-08/P3_teaching/modules/02_camera.md)、[窗口尺度与回访](phase5/2026-12-08/P3_teaching/modules/04_scale.md)、[同一点跨相机](phase13/learn/02_coordinates.md) 与 [几何核心](../recon_core/README.md)。 | 运行 `lesson pixel`，先手算 c2w 和逆变换。用 [GLOMAP 故障定位](phase2/2026-12-01/M2_glomap/failure_localization.md)区分重投影误差和轨迹问题，再接第 3 项。 |
| 3　深度与融合 | 从第 2 项的位姿和尺度出发。区分 [模型深度与光轴 z](phase5/2026-12-08/P3_teaching/modules/03_depth.md)，读 [邻视图支持](phase5/2026-12-08/P3_teaching/modules/05_fusion.md) 和 [三场数据契约](phase6/2026-12-08/P4_teaching/data_contracts.md)。 | 跑 [RGB 像素到 Gaussian](phase6/2026-12-08/P4_teaching/hands_on/A_pixel_to_gaussian.md) 中的逐像素核对，沿[源码图](phase6/2026-12-08/P4_teaching/source_code_map.md)追置信度与体素。进入第 4 项。 |
| 4　高斯与网格 | 已有初始点和固定评测相机。读 [高斯初始化](phase5/2026-12-08/P3_teaching/modules/06_gaussian.md)、[损失与优化](phase5/2026-12-08/P3_teaching/modules/07_optimization.md)、[Truck 训练与评测](../reports/truck_refined/tutorial.md) 和 [TUM 外观传递诊断](phase11/diagnostics.md)。 | 用 [外观和几何练习](phase6/2026-12-08/P4_teaching/hands_on/C_metrics_and_geometry.md)并排阅读固定机位、激光和几何。把 3DGS、照片纹理网格和 TSDF 分别放进第 5 项。 |
| 5　视觉、碰撞与通行 | 先会重开外观资产。读 [地图、碰撞和占据](phase5/2026-12-08/P3_teaching/modules/09_collision.md)、[Real2Sim 第 1 章](phase13/learn/01_pipeline.md)、[Habitat-GS 第 4 章](phase13/learn/04_habitat_gs.md) 与 [一条分歧第 6 章](phase13/learn/06_case_study.md)。 | 做 [LiDAR 射线到巡航](phase6/2026-12-08/P4_teaching/hands_on/B_lidar_to_patrol.md)。核对 [Phase XIV 静态误放](phase14/evidence/physical/README.md)，注明误封、未知、轮式执行与地图的独立分母。再看第 6 项。 |
| 6　Isaac Sim 与机器人视角 | 先理解世界系、碰撞面与运动判据。读 [九楼实走教程](phase7/2026-12-10/teaching/ISAACSIM_SCENE_TO_ROBOT_TUTORIAL.md)、[TUM 场景配准](phase8/scene_alignment_report.md)、[原始观测到可重开场景](../docs/pipeline/phase12_pipeline.md)、[高斯相机第 3 章](phase13/learn/03_vr_robo.md) 和 [18 cm 低机位案例](phase14/LEARN.md)。 | 在 [Phase XII 展示](https://780308.github.io/fly2twin/showcase/phase12/)按同帧比较两种纹理。在 [Phase XIII 回放](phase13/replay/README.md)查低处盲区与车载状态。有原环境再按对应的服务器复跑手册做实走。进入第 7 项。 |
| 7　检索、匹配、PnP 与核验 | 能从像素、深度和内参得到三维点。顺序读 [Phase XV 找到参考图后怎么算位置](phase15/LEARN.md)、[Phase XVI 第 52 名怎样帮助定位](phase16/LEARN.md)、[Phase XVII 内点数为何可能误导](phase17/LEARN.md)。 | 用 [PnP 支持代码](../scripts/phase17/support.py)和[案例表](phase17/evidence/cases.json)追踪参考图到位姿，运行本页开头的复核命令。继续第 8 项，检查何时拒绝和怎样计算成功率。 |
| 8　设计实验、解释反例 | 已会从输入追到单项结论。读 [第 5 章自己数分母](phase13/learn/05_evaluation.md)、[质量指标课](phase5/2026-12-08/P3_teaching/modules/08_metrics.md)、[期望收益与冻结设计](phase4/2026-12-08/R_research/g3_frozen_design.md) 与 [Phase XVII 冻结协议](phase17/protocol.md)。 | 用 [Windsor、S20、深度监督三道复述题](phase4/2026-12-08/teaching/teach_back.md)复核证据，写出一项可推翻的判断。再读[实验与研究方向](RESEARCH.md)。 |

<a name="教程与早期报告"></a>

## 完整课程与格式

- **Truck 单场景入门。** 从 251 张照片追到位姿、点云、高斯和静态碰撞。保留 [Markdown 分章](../reports/truck_refined/tutorial.md)与[自含图片的离线 HTML](../reports/truck_refined/truck-handbook.html)，复跑时从 [Truck 复现入口](../reports/truck_refined/README.md)找准备数据、深度、训练和几何命令。旧环境记录见[固定提交](https://github.com/780308/fly2twin/blob/f25cb8aeee06c49dd95d85be5f0450af6edb788f/reports/truck_refined/environment.md)。
- **七天冲刺。** 先读[流程讲解](sprints/2026-12-01/pipeline_walkthrough.md)，再读[六个模块问题](sprints/2026-12-01/pipeline/module_lessons.md)，从[第二天像素实操](sprints/2026-12-01/experiments/E01_pipeline/day2_learning/README.md)到[复述题](sprints/2026-12-01/teach_back.md)。相机、深度、融合、训练、仿真实验在[冲刺分组](catalog/README.md#冲刺)。
- **Phase V 十课。** [课程表](phase5/2026-12-08/P3_teaching/curriculum.md)提供推荐顺序、实验号、3 个练习、10 个模块、[全部题目](phase5/2026-12-08/P3_teaching/quizzes/questions.md)和[复述](phase5/2026-12-08/P3_teaching/teach_back.md)。[评分台](phase5/2026-12-08/P3_teaching/learning_dashboard.md)记录当时的完成状态。
- **Phase VI 两条链动手教程。** [RGB 与 LiDAR 教程](phase6/2026-12-08/P4_teaching/FLY2TWIN_PIPELINE_MASTER_TUTORIAL.md)用七个章节追一个像素和一条射线，配套[数据契约](phase6/2026-12-08/P4_teaching/data_contracts.md)、[源码地图](phase6/2026-12-08/P4_teaching/source_code_map.md)、[总体图](phase6/2026-12-08/P4_teaching/pipeline_overview.mmd)、[视觉数据流](phase6/2026-12-08/P4_teaching/visual_reconstruction_dataflow.mmd)、[导航数据流](phase6/2026-12-08/P4_teaching/robot_navigation_dataflow.mmd)和三项[配套实操](catalog/README.md#阶段-vi)。
- **Phase XIII 六章。** [章节表](phase13/learn/README.md)提供 15 分钟速览、2 小时练习、术语和预期数值。依次读 RGB-D、坐标、VR-Robo、Habitat-GS、分母、通行分歧。两套格式为 [Git Markdown](phase13/learn/README.md)和[可取回的离线 HTML 阅读包](phase13/replay/README.md#可直接阅读的整包)，同包还有图、视频和轻量练习。[迁移记录](phase13/external.md)标明外部方法的验证范围。
- **Phase XIV–XVII 短案例。** 先学 [Q20 与低机位](phase14/LEARN.md)，再学 [从相似图到位置](phase15/LEARN.md)、[检索漏选与匹配失败](phase16/LEARN.md)、[候选核验与单解风险](phase17/LEARN.md)。[Phase XVII 案例检查器取回说明](phase17/STATUS.md)提供可打开的浏览器交互证据，模板位于[源码](../scripts/phase17/inspector/index.html)。

## 按阶段反查

原报告与协议保留当时的实验条件和结论。复跑指南中的场景、环境、冻结划分和命令按所在阶段解释。

| 阶段 | 适合查的问题 | 推荐切入与完整分组 |
| --- | --- | --- |
| 早期公开与复现 | Counter 与自采 S20 怎样分开评价，离线与 ROS 怎样接 | [首周固定机位与分帧教学](../reports/weekly/2026-11-29/README.md) · [早期与接口](catalog/README.md#早期与接口) |
| Truck | 照片到正式模型，及姿态、纹理、几何误差 | [八章教程](../reports/truck_refined/tutorial.md) · [Truck 复现](catalog/README.md#truck-复现) |
| 七天冲刺 | 怎样做分段对照、排查 BA 并复算指标 | [流程](sprints/2026-12-01/pipeline_walkthrough.md) · [冲刺](catalog/README.md#冲刺) |
| II | GLOMAP 故障图、窗口尺度、导航验证和 Windsor 全链 | [本轮教学](phase2/2026-12-01/teaching/README.md) · [阶段 II](catalog/README.md#阶段-ii) |
| III | S20 九楼 RGB 时基、重采和 Windsor 选帧 | [标定核对](phase3/2026-12-05/S20_calibration/clock_and_frame_audit.md) · [阶段 III](catalog/README.md#阶段-iii) |
| IV | Windsor 图像尺寸、outdoor1 深度覆盖与训练监督 | [复述三题](phase4/2026-12-08/teaching/teach_back.md) · [阶段 IV](catalog/README.md#阶段-iv) |
| V | 数据覆盖、九楼代理巡航和成体系的十课 | [课程表](phase5/2026-12-08/P3_teaching/curriculum.md) · [阶段 V](catalog/README.md#阶段-v) |
| VI | RGB、LiDAR 与动态机器人，跨场景怎样核对 | [七章教程](phase6/2026-12-08/P4_teaching/FLY2TWIN_PIPELINE_MASTER_TUTORIAL.md) · [阶段 VI](catalog/README.md#阶段-vi) |
| VII | 坐标、Isaac Sim 真正实走和原生多机位录制 | [直行教程](phase7/2026-12-10/teaching/ISAACSIM_SCENE_TO_ROBOT_TUTORIAL.md) · [阶段 VII](catalog/README.md#阶段-vii) |
| VIII | TUM 资产配准、轮驱与独立重开 | [跨场景实验](phase8/experiment_report.md) · [阶段 VIII](catalog/README.md#阶段-viii) |
| IX | TUM 3DGS、长路线、S20 双目时基与 outdoor1 尺度 | [交付与验收](phase9/2026-12-11/final_report.md) · [阶段 IX](catalog/README.md#阶段-ix) |
| X | 质量筛查、冻结验证、把高斯质量传到真实仿真影片 | [阶段 X 报告](phase10/README.md) · [阶段 X](catalog/README.md#阶段-x) |
| XI | 重建与影片的质量诊断，纹理和碰撞层的各自作用 | [流程与可核对案例](../docs/pipeline/phase11_pipeline.md) · [阶段 XI](catalog/README.md#阶段-xi) |
| XII | 从原始 RGB-D 冷复跑、参数与输出、故障恢复 | [运行指南](phase12/reproduce.md) · [阶段 XII](catalog/README.md#阶段-xii) |
| XIII | 视觉与物理分层、跨房间、模块迁移、通过与拒判 | [六章](phase13/learn/README.md) · [阶段 XIII](catalog/README.md#阶段-xiii) |
| XIV | 低机位采集、18 cm 盲区、实做 Q20 与静态反例 | [一扇门的案例](phase14/LEARN.md) · [阶段 XIV](catalog/README.md#阶段-xiv) |
| XV | 任务引导采集、固定图库预算与定位链 | [相似图与位姿案例](phase15/LEARN.md) · [阶段 XV](catalog/README.md#阶段-xv) |
| XVI | 候选漏选、特征排序、NetVLAD 与参考图远景 | [第 52 名案例](phase16/LEARN.md) · [阶段 XVI](catalog/README.md#阶段-xvi) |
| XVII | 盲跑、低重投影错解、重排、拒绝、SIFT 回退 | [内点反例](phase17/LEARN.md) · [阶段 XVII](catalog/README.md#阶段-xvii) |

[线上展示分组](catalog/README.md#在线与离线展示)包含原有 Pages 入口。服务器侧入口可打开同级 `fly2twin_work/maintenance/closeout_20261230/INDEX_CN.md`，补充阅读映射在 `fly2twin_work/maintenance/closeout_20261230/study/local-materials.md`。编号、伪影和失败案例按各自的冻结报告核对。复制独立 HTML 到浏览器前保留它的相对资源目录。
