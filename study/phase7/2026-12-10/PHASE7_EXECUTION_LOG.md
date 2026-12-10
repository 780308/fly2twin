# Phase VII 第一阶段 · S20 九楼三维场景

本次交付计划第 3 节 P0。九楼实测 LiDAR 场景、静态碰撞地面与障碍、Phase VI 动态差速底盘已组装到一个可独立打开的 Isaac Sim 5.0.0 工程。Gate 0（资产与环境）、Gate 1（三维场景）和闭环起点静置接触通过。

**直接查看**　在现有 Isaac Sim TurboVNC 桌面选 **File → Open**，打开 `/workspace/fly2twin_phase7_p0_s20_001/s20_patrol_scene.usdc`。默认相机朝向巡航区，机器人位于左侧起点。Phase VI 计划与历史实走投影可分别切换，P0 实验为起点落地及静置。宿主工程和测试原件在 `../fly2twin_work/phase7_20261210/p0_s20_001/`。[视角操作与复现命令](P0_s20_scene/scene_validation.md)

| 上海时间，2026-12-10 | 执行与证据 |
|---|---|
| 14:45 起 | 更新远端引用并检查 DAG，从 Phase VI 建独立工作树。核实采集 bag、冻结的 2,841,690 条配准射线、Phase V 场景包和 Phase VI 机器人、地图、路线，28 个输入哈希全部匹配。[来源和基线](baseline_audit.md) |
| 14:51 起 | 按真实地面三角面抬升路线，复算碰撞网格拓扑、完整包络净距和禁区。地面有 214 条、障碍有 3,495 条非流形棱，验收限于检查过的路线区域。[场景审计](P0_s20_scene/scene_audit.md) |
| 14:53 起 | 组装三层 USD 相对依赖，在新进程重读默认起点、两张碰撞面、四个动态刚体、左右轮、五个相机。GUI 工作区可直接重开完整场景。[坐标](P0_s20_scene/coordinates.md) · [GUI 重开](P0_s20_scene/gui_mount_reopen.json) |
| 14:56 起 | 修正 PhysX 射线查询后，对四条候选路线完成 1,910/1,910 次真实碰撞面命中。默认无命令放置和持续零速承重分别重开 Stage 验证；前者严格静置通过，后者末段速度峰 2.081 mm/s，保留 1 mm/s 诊断失败。[接触与射线回执](P0_s20_scene/scene_validation.json) |
| 15:29 | 新目录 `p0_reopen_001` 运行完整 CPU 入口，19/19 个文件 SHA 与原运行一致，四份原始 CSV 逐字节复现。项目数值核心单元测试另有 20/20 通过。[逐文件对照](P0_s20_scene/cpu_reproduction.json) |
| 视口复核 | 改用独立相机视口并检查实际捕获画面，核对三维全景、路线区、底盘、三态图和实测点云。[独立复核](independent_review.md) |

后续 P1 可从本场景和已通过的闭环起点加载原控制器。正常闭环、窄通带实走、动态停车重规划和演示视频尚待后续阶段执行。本轮所有规划和几何判断使用同一 S20 九楼米制 LiDAR 坐标系。

![巡航区实景与起点，Isaac Sim RTX](P0_s20_scene/views/s20_02_patrol_area.webp)
