# Fly2Twin 研究与教学

**[Phase XIV　低位采集、资产质量与机器人定位](phase14/README.md)** · [从一扇门看懂 Q20](phase14/LEARN.md) · [通行反例](phase14/evidence/physical/README.md)

**[Phase XIII　从室内 RGB-D 到能看、能走的仿真场景](phase13/README.md)** · [同刻轮驱对照片](phase13/media/fr1_onboard.mp4) · [个人学习与练习](phase13/learn/README.md) · [免服务查看页](phase13/replay/README.md)

**[从 TUM 原始数据复跑到 Isaac Sim 轮驱](phase12/reproduce.md)** · [播放原生实走与同帧对照](https://780308.github.io/fly2twin/showcase/phase12/) · [阅读 Phase XII 结题报告](phase12/README.md)

Phase XII 将重建、通行图、纹理、仿真和交付合为一个服务器入口。上一阶段的 [Phase XI 记录](phase11/README.md)保留了转换和真实轮驱的历史对照。

| 阶段 | 查什么 | 实验记录 |
|---|---|---|
| Phase XIV · 12 月 24 日 | 固定 362 帧，分开验证几何、检索、位姿与通行 | [结果](phase14/README.md) · [协议](phase14/protocol.md) · [复跑与取回](phase14/STATUS.md) |
| Phase XIII · 12 月 23 日 | 三场换房、四路线、两项外部迁移和低机位盲区 | [实测与判断](phase13/README.md) · [运行手册](phase13/reproduce.md) · [复核](phase13/review.md) |
| Phase XII · 12 月 17 日 | 原始 RGB-D、完整高斯、可重开 USD、实走和恢复 | [运行指南](phase12/reproduce.md) · [流程图](../docs/pipeline/phase12_pipeline.md) · [独立复核](phase12/independent_review.md) |
| Phase XI · 12 月 12 日 | 模型复现、纹理传递、原生影片与视觉碰撞边界 | [结果](phase11/results.md) · [独立复核](phase11/independent_review.md) |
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
