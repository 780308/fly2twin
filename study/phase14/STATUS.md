# 第十四阶段运行记录

服务器项目根 `/home/dongxianghong/projects`，研究工作树 `fly2twin_phase14_20261224`，运行根 `W=fly2twin_work/phase14_robot_view`。分支 `research/phase14-robot-view-real2sim-2026-12-24` 从远端第十三阶段 `96253e19e67e546b28a339267404cdf42cbaf54a` 建立。启动日为上海 2026-12-24。原目录 `fly2twin` 下更新中的指令、计划、配置及未提交改动原样保留。任务书 SHA-256 为 `e8a398f3ffd6303b3f97f9bdaa8d00d544cc5175d74a1734e7c799beebe244e3`。

按原目录角色表分派，决策 `gpt-6.3-astra xhigh`、传感器、检索、物理实施 `gpt-6.2-sol xhigh`；独立复核按该表用 `gpt-6.2-astra xhigh`。旧分支内配置不覆盖。调度、冻结、评测与结论由主代理汇总。保留原协议、断言及历史运行。

## 预检与校准

运行目录下 `ops/<编号>` 的 `pid/start/end/exit`、`command.sh/log/time` 为作业记录，首项另用 `system.sh/host.log/refs.txt`。恢复先查 `W/STATUS.md`、进程、GPU 锁与磁盘。

- `preflight_001` 取得四条远端分支基线。核实 server.json、容器、本地 VR-Robo 与 ICL 的对象、材质和发布包。无克隆。
- `regression_001/002` 的旧分数与候选见 [历史复算](evidence/baseline.json)。fr3 的车载九帧分别有 0、4、9 个机位满足三维距离、XY 距离、旋转单项，两种距离各自合取旋转均为 0。无车载实拍定位得分。
- `drive_001` 同一受保护路线真实执行一次，[重读记录](evidence/drive.json)。真值位姿闭环，视觉为离线请求。`pilot_sensor_001` 专用高低小样共 62 帧，均通过机位检查。
