# Fly2Twin 研究与教学

最新成果见 [Phase VIII 真实重建房间巡航](phase8/experiment_report.md)，含原生 Isaac Sim 影片、逐帧物理记录和[复现步骤](phase8/reproduce.md)。早期机器人控制与场景迁移验证见 [Phase VI 实验报告](phase6/2026-12-08/final_report.md)。

| 阶段 | 查什么 | 实验记录 |
|---|---|---|
| Phase VIII · 12 月 10 日 | TUM 彩色 RGB-D 重建中的真实轮驱闭环、原生多机位影片、独立重开 | [实验报告](phase8/experiment_report.md) · [场景配准](phase8/scene_alignment_report.md) · [独立验收](phase8/independent_review.md) |
| Phase VI · 12 月 8 日 | 机器人动力学、S20 九楼与公开 TUM 的跨场景验证、outdoor1 就绪条件 | [报告](phase6/2026-12-08/final_report.md) · [实验登记](phase6/2026-12-08/experiment_registry.csv) · [独立复核](phase6/2026-12-08/independent_review.md) |
| Phase V · 12 月 8 日 | 九楼运动学巡航、outdoor1 训练图增密、Windsor 公开展示 | [报告](phase5/2026-12-08/final_report.md) |
| Phase IV · 12 月 8 日 | Windsor 主资产选型、S20 深度覆盖、Truck 高斯监督消融 | [报告](phase4/2026-12-08/final_report.md) |
| Phase III · 12 月 5 日 | 九楼视觉绑定、Windsor 选帧、Truck 短环 | [报告](phase3/2026-12-05/final_report.md) |
| Phase II · 12 月 1 日 | Truck 正式训练与深度监督对照、导航评估 | [报告](phase2/2026-12-01/final_report.md) |
| 七天冲刺 · 12 月 1 日 | Truck 的先导实验和逐日复核 | [报告](sprints/2026-12-01/final_report.md) · [实验登记](sprints/2026-12-01/experiments/experiment_registry.csv) |

## 教程与早期报告

- [Pipeline 总教程](phase6/2026-12-08/P4_teaching/FLY2TWIN_PIPELINE_MASTER_TUTORIAL.md)从相机像素、点云和高斯讲到激光射线、动力学和巡航评价。[动手练习](phase6/2026-12-08/P4_teaching/hands_on/)对应这三条学习路径。
- [Truck 图文复现手册](../reports/truck_refined/README.md)按相机、深度、融合、训练和几何检查定位命令与产物。[离线图文版](../reports/truck_refined/truck-handbook.html)内嵌了教程配图。
- [11 月 29 日周报](../reports/weekly/2026-11-29/README.md)汇集 Counter 与 S20 的固定相机对照、逐帧数据和完整周报站点的离线打开方法。

阶段目录保存生成当时的清单、签收与复核记录。大型模型、视频及运行输出按原运行编号保存在同级 `fly2twin_work/`。
