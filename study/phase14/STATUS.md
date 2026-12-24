# 第十四阶段运行记录

服务器项目根 `/home/dongxianghong/projects`，研究工作树 `fly2twin_phase14_20261224`，运行根 `W=fly2twin_work/phase14_robot_view`。分支 `research/phase14-robot-view-real2sim-2026-12-24` 从远端第十三阶段 `96253e19e67e546b28a339267404cdf42cbaf54a` 建立。启动日为上海 2026-12-24。原目录 `fly2twin` 下更新中的指令、计划、配置及未提交改动原样保留。任务书 SHA-256 为 `e8a398f3ffd6303b3f97f9bdaa8d00d544cc5175d74a1734e7c799beebe244e3`。

按原目录角色表分派，决策 `gpt-6.3-astra xhigh`、传感器、检索、物理实施 `gpt-6.2-sol xhigh`；独立复核按该表用 `gpt-6.2-astra xhigh`。旧分支内配置不覆盖。调度、冻结、评测与结论由主代理汇总。保留原协议、断言及历史运行。

## 预检与校准

运行目录下 `ops/<编号>` 的 `pid/start/end/exit`、`command.sh/log/time` 为作业记录，首项另用 `system.sh/host.log/refs.txt`。恢复先查 `W/STATUS.md`、进程、GPU 锁与磁盘。

- `preflight_001` 取得四条远端分支基线。核实 server.json、容器、本地 VR-Robo 与 ICL 的对象、材质和发布包。无克隆。
- `regression_001/002` 的旧分数与候选见 [历史复算](evidence/baseline.json)。fr3 的车载九帧分别有 0、4、9 个机位满足三维距离、XY 距离、旋转单项，两种距离各自合取旋转均为 0。无车载实拍定位得分。
- `drive_001` 同一受保护路线真实执行一次，[重读记录](evidence/drive.json)。真值位姿闭环，视觉为离线请求。`pilot_sensor_001` 专用高低小样共 62 帧，均通过机位检查。

- [高低配对校准](evidence/sensor/README.md)与[RGB、光轴深度图](evidence/sensor/high_low_calibration.jpg)复核完成。旧 EXR 版本差异、V 翻转负控、地面点及 198 条独立射线均有记录。[实拍可行性](evidence/real.json)另记。
- `pilot_001` 从 24 个配对点各选一档，另有 6 张查询、8 张图库。首次 `pilot_build_001` 遇整帧在 0.5 m 内，旧检查因缺比较点中止。两高度 p004 均是 307,200 个近点。保留全部输入，将第十四阶段训练侧检查扩至全部相机并列出零贡献，原程序和数值门保留。`pilot_build_002` 通过。初版外层计时只得到沙盒启动器的 RSS，`003` 改为同时记录内部工作进程后复跑。
- [小样计时与任务](evidence/pilot/times.json) · [实际融合](evidence/pilot/audit.json) · [挂载核验](evidence/pilot/reopen.json) · [逐帧评分](evidence/pilot/frames.csv)。`pilot_pack_001/render_001/task_001/score_001` 均完成。以下正式结果不合并该批或此前任一回归。

## 冻结和开发

- 协议 `fc38e43`、三份清单和分配 `ad2e8f1`，正式输出 `icl/main_001`。清单 6,548 个候选光心及近锥均通过。`ops/dev_A_001` 跑完七组 A 的开发与重复，两次同输入重建的低位 Q20 变化均为 0。[有效深度](evidence/dev/paired_range.json)中 15 对位姿的两档量程内均无读数。每组按 362 张原预算，347 张向 TSDF 贡献深度。
- [开发决定](evidence/dev/trigger.json)记录 A 主差 60.278 个百分点。`df6ff40` 在读取 M36 得分之前登记唯一可选对照。开发差 2.861 点、最大段差 7.525 点，触发 G36。标定和主增益也触发 E2。[高斯试跑](evidence/dev/gaussian_pilot.json)仅检验重开，`ops/dev_C_001` 两臂均独立从步 0 训练。
- [支架与隔离复核](evidence/review/) · [独立通行复查](evidence/physical/) · [恢复演练](evidence/recovery.json)。开发投票复核 `support_dev_002` 对复建误查不存在的 `inputs/H_r`，在读取前退出。`003` 使用共享 H/M90 和各自独立的复建网格，验证旧三项并完成新两项。未改原始得分。
