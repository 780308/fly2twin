# 基线和历史成果核对

Gate 0 的运行编号为 `gate0_01`。上海时间 2026-12-08 从 GitHub 经 SSH fetch 最新 main，返回 `4466a0255ed2ba3484ced01814605ab62a5d8757`。以该 SHA 新建 Phase V 研究工作树，主目录 /home/dongxianghong/projects/fly2twin 仍为 weekly/2026-11-29。历史 Sprint、II、III 均有指向原提交的标签，IV 的起始状态见 [任务书](task.md) 和本轮执行日志。

| 实查对象 | 核验结果 |
|---|---|
| 项目说明与阶段记录 | 已读仓库 README、AGENTS、.codex/config.toml、Phase IV 最终报告、独立复核、科学签收和 75 行实验登记。|
| Phase II | 服务器目录约 16 GiB，存在 m6_floor9_02 的三态地图、碰撞网格与位姿，m7_video_01 的原始视频、相机与静态表面，m4_production_d_01 六个历史模型。 |
| Phase III | 约 2.5 GiB，p1_s20_02、p2_windsor_01、p3_cycle_03、p4_m5_high_budget_01 和独立复核仍在。九楼固定 RGB 与 LiDAR 配准未过 10 cm 门槛。|
| Phase IV | 约 7.8 GiB，s_ablation_01、w1_windsor_512_s42_r2、w3_final_512_42_01 仍在。对 Git 清单 152/152 项、服务器清单 2,826/2,826 项完整执行 SHA-256 核对，全部一致。|
| 硬件 | NVIDIA RTX PRO 6000 Blackwell，97,887 MiB；首查 67,882 MiB 已用、0% 利用率、27°C；已有 vLLM 保留。系统内存 125 GiB、可用 75 GiB，磁盘可用 133 GiB。P0 使用 CPU PhysX，P1 按单卡串行。|
| 实验边界 | Truck 生产基线用既有增量 D / G0。Windsor 用冻结 512×288、15k、seed42。outdoor1 固定 80 RGB/8 开发，A0/A1 直接读历史 S80/S55。三者及九楼、Counter 单独验收。|

历史轻量记录在 `study/phase{2,3,4}/`。从项目根目录运行 `sha256sum -c study/phase4/2026-12-08/artifacts.sha256` 和 `sha256sum -c study/phase4/2026-12-08/server_artifacts.sha256` 可复核输入。本轮原始核验逐项输出在同级 `fly2twin_work/phase5_20261208/gate0_01/`。
