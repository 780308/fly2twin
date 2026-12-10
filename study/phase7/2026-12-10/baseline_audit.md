# Phase VII · S20 九楼输入与环境

2026-12-10 在 RTX PRO 6000 Blackwell 主机执行计划第 3 节 P0。原工作树 `fly2twin` 位于 `weekly/2026-11-29` 的 `69a38c381083ea61867e6cf852be31ff2521485a`，其中 `plan7.md`、其他本地计划和编辑器配置均保留。任务文件 SHA-256 为 `f11e917109b2d002314f183e0977651bab22e84b4ec775ef43551d39b22d3e94`。

执行 `git fetch --all --tags` 后，`origin/main` 为 `4466a0255ed2ba3484ced01814605ab62a5d8757`，Phase VI 远端为 `ebbc9cd524a10d85070cad6299d89f02420e1c75`。共同祖先正是 main，Phase VI 报告树在后一个提交中。从后者建立分支 `research/phase7-isaacsim-3d-patrol-demo-2026-12-10` 和同级工作树 `fly2twin_phase7_20261210`。运行编号为 `phase7_20261210/p0_s20_001`。两棵工作树的 AGENTS.md 和 .codex/config.toml 字节相同。决策角色采用 gpt-6.2-astra / xhigh，实施和独立复核分别采用 gpt-6.2-sol / high。

| 项目 | 运行前实查 |
|---|---|
| 物理环境 | 复用本机 `isaac-sim-5.0.0-turbovnc:local`。镜像 ID 为 `sha256:09619306e2f2ac8ab7f8ee9ebd2e4182e7cbf122148f706e9e8aa5caa3980da9`，与 Phase VI 原始运行 ID 相同。镜像内 VERSION 为 `5.0.0-rc.45+release.23960.184afb15.gl`。 |
| GPU | 单张 RTX PRO 6000 Blackwell，97,887 MiB；首次检查空闲 7,933 MiB。物理计算使用 CPU，实际渲染资源以相应进程启动时记录为准。 |
| 主机 | i9-14900K，32 个逻辑 CPU；主机内存 125 GiB，初查可用 91 GiB，工作盘可用 425 GiB。 |
| 数据 | S20 九楼 `cal_dev_high_excitation` 开发窗口。原始 Livox ROS bag 与 FAST-LIO 里程计、重力状态有共同采集时段，来源报告为 900 包、896 包产生配准射线，897 个位姿。 |
| 历史运行 | Phase V 使用 `p0_patrol_01/package`；Phase VI 使用 `p1_exec_01`。后者读回记录指向 `p1_plan_02/source.usdc`。两个近地规划版本的路线相同，02 补充了场景名。 |
| 历史工具 | Phase VI 运行快照为 `ed76dcf` 加当时开发中的文件。精确的运行输入由该次 `code.sha256`、USD、模型和数据哈希标识；本次分支从最终归档提交建立。 |

本次读取 28 个历史文件的完整内容，SHA-256 全部匹配既有清单。每项记录了生产代码或设备、坐标系、单位、数据范围和字节数。原 ROS bag 和 consumer bag 分别从采集目录和 FAST-LIO 记录目录读取。校验如下，在 Phase VII 工作树根执行。[输入明细](P0_s20_scene/historical_assets.json) · [输入清单](P0_s20_scene/historical_inputs.sha256)

```bash
sha256sum -c study/phase7/2026-12-10/P0_s20_scene/historical_inputs.sha256
```

归档的 Phase VI 闭环原始 metrics 行为 3,551 个状态、3.445717 m、跟踪 RMSE 9.383 mm（3,352 个样本）、终点误差 12.781 mm。本阶段只把这条历史轨迹用于空间对照。原始 USD、运行代码与实际轨迹的关系可沿 Phase VI 独立读回核对。[Phase VI 几何与动力学](../../phase6/2026-12-08/P1_s20_floor9/scene_audit.md) · [历史独立回执](../../phase6/2026-12-08/P1_s20_floor9/independent_trajectory_readback.json)

分支、镜像和原工作树状态的机器可读记录见 [baseline.json](baseline.json)。
