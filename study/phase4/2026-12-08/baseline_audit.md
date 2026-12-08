# 历史基线与输入身份

2026-12-08 从 Phase III 的 `f6e0a459dc2c73344239a21c9e6f29b21f0f1f40` 新建本轮独立工作树。起始远端状态及重新读取的输入逐文件 SHA-256 见 [输入回执](baseline_inputs.json)。主目录保留 weekly 分支及原有未跟踪文件。

| 远端分支 | 核对的 HEAD |
|---|---|
| gh-pages | `94f154c045ad07ae59de507a6a4ecda6bc46b3b1` |
| main | `9e09834402b84417653a1193d400f82f6fa4e079` |
| research/one-week-sprint-2026-12-01 | `5e15bd174be190fca433ca10e472faf314441cd3` |
| research/phase2-deep-validation-2026-12-01 | `e33edc6921458e6222caee089e877d0b75a8b4c5` |
| research/phase3-s20-calibration-view-selection-2026-12-05 | `f6e0a459dc2c73344239a21c9e6f29b21f0f1f40` |
| weekly/2026-11-29 | `69a38c381083ea61867e6cf852be31ff2521485a` |

| 已重读的基线文档 | 首次入库 | 当前版本最后修改 | 采用版本 Git blob |
|---|---|---|---|
| [final_report.md](../../../study/sprints/2026-12-01/final_report.md) | 5e15bd1 | 5e15bd1 | `7aadfae55a7f` |
| [pipeline_walkthrough.md](../../../study/sprints/2026-12-01/pipeline_walkthrough.md) | aee0b68 | a2220fe | `191c0d943af5` |
| [pipeline_map.md](../../../study/sprints/2026-12-01/pipeline/pipeline_map.md) | aee0b68 | aee0b68 | `55bc1c35d250` |
| [anomaly_ledger.md](../../../study/sprints/2026-12-01/observations/anomaly_ledger.md) | aee0b68 | 5e15bd1 | `30a8928e94d3` |
| [final_report.md](../../../study/phase2/2026-12-01/final_report.md) | bca76a8 | bca76a8 | `c6866a99df17` |
| [M4_fullscale_gaussian_validation.md](../../../study/phase2/2026-12-01/M4_gaussian/M4_fullscale_gaussian_validation.md) | bca76a8 | bca76a8 | `d9961b5236f5` |
| [M7_raw_video_full_pipeline.md](../../../study/phase2/2026-12-01/M7_raw_video/M7_raw_video_full_pipeline.md) | bca76a8 | bca76a8 | `c48344e03100` |
| [tum_metric_scene.md](../../../study/phase2/2026-12-01/M6_navigation/tum_metric_scene.md) | bca76a8 | bca76a8 | `498ed01cdb74` |
| [final_report.md](../../../study/phase3/2026-12-05/final_report.md) | f6e0a45 | f6e0a45 | `c13c6d377270` |
| [independent_review.md](../../../study/phase3/2026-12-05/independent_review.md) | f6e0a45 | f6e0a45 | `2b25093fe0ad` |
| [decision_notes.md](../../../study/phase3/2026-12-05/decision_notes.md) | 573c621 | f6e0a45 | `66e3f24b7575` |
| [recapture_protocol.md](../../../study/phase3/2026-12-05/S20_calibration/recapture_protocol.md) | d032612 | d032612 | `3ef61d32a8ec` |
| [backend_comparison.md](../../../study/phase3/2026-12-05/Windsor_selection/backend_comparison.md) | 51a2c0d | efcbee1 | `a1dfb9f195c8` |

早期 Counter 与 outdoor1 源于 weekly 的 2026-11-29 报告。S 使用 outdoor1 同一 PGSR teacher 的两个历史深度子集，固定同一 80 RGB 与 8 个开发相机。Phase III 的楼层/标定资料属于另一条采集线。Counter 独立验收。

七天 sprint 中 Truck 的 40/5、500 步单种子用于微型消融。R 采用 Phase II M4 的 220 张训练、31 个固定开发相机、15,000 步、种子 42/43 结果。31 张开发 RGB 参与过 SfM，禁止把此处的留出解释为完全独立的新场景测试。激光参照和模型按同一历史对齐计算。

Windsor 基线源于 Phase II M7。Phase III 研究选帧与 SfM 后端，W 保留 M7 原始的 176 相机、154/22 划分、内外参、初始点及视频路线。开发视图参与 SfM，训练与训练深度排除它们。Windsor 只报告 SfM 工作单位，碰撞曲面使用观察区域的静态查询。历史 Truck 静态 PhysX 检查与控制器导航验证分列。

任务书的 Windsor 视频指纹少一位，实际视频 1,260,154,527 字节，重算 SHA-256 为 `577496bcc26d2558b230faa479db9119b1cddf7452d91cf6eeddcf375241a302`，与 Phase II 的源清单相同。

GPU 入场检查为 NVIDIA RTX PRO 6000 Blackwell，UUID `GPU-5a792e18-40f8-49ab-96c5-7bddf4a77dba`，驱动 580.142，20 °C，可用显存 97,227 MiB；初始可用磁盘约 142 GiB。单卡任务共享锁。沿用 Phase III 的 SSH 证据，本轮未获得新网络路径。

决策由 gpt-6.2-astra/xhigh 冻结，三个模块的实施使用 gpt-6.2-sol/high，独立复核另派。见[决策协议](decision_protocol.md)。
