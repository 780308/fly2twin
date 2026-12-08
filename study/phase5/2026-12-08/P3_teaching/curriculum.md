# Fly2Twin Phase V · Pipeline 课程

**从真实像素追到初始化 Gaussian，从米制三态地图追到代理巡航，再用同相机评价判断资产用途。** 三个实践分别取 Windsor、S20 九楼与 Truck，outdoor1 用于比较数据覆盖的干预。运行命令从仓库根目录执行，CPU 探针只需 Python 3 标准库和随仓库保存的轻量回执。学习者的答题与实践状态均在 [评分台](learning_dashboard.md)。

| 模块 | 项目切入点 | 学习／实操 |
| --- | --- | --- |
| [01 数据采集](modules/01_capture.md) | Windsor 4K 原片与候选 PTS，outdoor1 停车间隙 | 必修，30–40 分钟 |
| [02 相机位姿](modules/02_camera.md) | Windsor A/B、Truck 两种 SfM 求解 | 必修，35–45 分钟 |
| [03 深度](modules/03_depth.md) | Windsor K000 的实际 RGB 像素、深度和置信度 | 必修，30–40 分钟 |
| [04 尺度与回访](modules/04_scale.md) | Truck 窗口、相邻边和回访 | 必修，35–45 分钟 |
| [05 多视图融合](modules/05_fusion.md) | Windsor 邻图支持，S20 点云投影 | 必修，35–45 分钟 |
| [06 Gaussian](modules/06_gaussian.md) | Windsor 初始行、SH3 与三段同轨检查点 | 必修，40–50 分钟 |
| [07 优化](modules/07_optimization.md) | Truck 损失权重对照，S20 深度有效域 | 可选，35–45 分钟 |
| [08 评价](modules/08_metrics.md) | Truck 固定相机、激光、种子与最差视角 | 可选，30–40 分钟 |
| [09 碰撞与占据](modules/09_collision.md) | 九楼 LiDAR 三态图，独立取 Mesh 和 collider | 可选，30–40 分钟 |
| [10 仿真巡航](modules/10_patrol.md) | 九楼坐标、足印过滤与运动学执行 | 必修，45–55 分钟 |

建议三次学习。第一次串 01–04，完成 A 的射线和坐标。第二次串 05–08，完成 A 的融合与初始化并做 C。第三次串 09–10，执行 B，并做三段复述。每模块读真实输入输出，执行命令，答三题。01、02、03、04、05、06、10 七门必修均达到 3/4 分，即达到 7/10 的模块验收要求。07–09 按用途选学。 [全部验收题](quizzes/questions.md) · [复述规则](teach_back.md)

| 实践 | 打开 | 留下的记录 |
| --- | --- | --- |
| A | [Pixel → Gaussian](hands_on/A_pixel_to_gaussian.md) | 点坐标、邻居分子与分母、体素与初始化行 |
| B | [机器人巡航判断](hands_on/B_patrol.md) | 候选路径判断、footprint 计算、注入阻断后的回路 |
| C | [实验指标判断](hands_on/C_metrics.md) | 两种子外观与几何对照、按用途选择及加测理由 |

## 如何运行

```bash
python3 study/phase5/2026-12-08/P3_teaching/hands_on/probe.py --help
python3 study/phase5/2026-12-08/P3_teaching/hands_on/probe.py frames --bin 1
```

从模块里的公式对照实际源码和输入回执。探针默认把计算回写到标准输出，保留原始数据。B 的 ASCII 栅格用于手算和反例，九楼 PhysX 和路径日志在实际 P0 证据中查看。 [探针](hands_on/probe.py) · [教学入口技术核验](verification.md)

## 已有教程

- 初读完整流程和对应代码，用 [Truck 阶段手册](../../../../reports/truck_refined/tutorial.md)。
- 追视频时间、相机、有效域到本地资产，用 [Phase II Windsor 全流程](../../../phase2/2026-12-01/M7_raw_video/M7_raw_video_full_pipeline.md)。
- 精读真实 RGB 像素与覆盖，用 [Phase IV Windsor](../../../phase4/2026-12-08/teaching/module_windsor.md) 和 [Phase IV outdoor1](../../../phase4/2026-12-08/teaching/module_s20.md)。
- 对照米制输入、地面与 PhysX 查询，用 [Phase II S20 九楼](../../../phase2/2026-12-01/M6_navigation/M6_metric_navigation_scene.md) 与 [TUM RGB-D](../../../phase2/2026-12-01/M6_navigation/tum_metric_scene.md)。
