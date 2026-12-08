# 10 机器人坐标、Footprint、规划和巡航

## 直觉

相机和传感器各有坐标系。先用米制 Map、真实重力估计和受支持地面建立共同参考。规划找的是整台代理能够通过的路线；执行中逐步读回位姿，并核对路线偏差、路径扫掠、重叠、地面支持和结束姿态。

## 公式

\[
X_m=T_{m\leftarrow L}T_{L\leftarrow i}(t)T_{i\leftarrow l}X_l,
\quad f(n)=g(n)+h(n),\quad h(n)=|i-i_g|+|j-j_g|.
\]
\[
r=\tfrac12\sqrt{a^2+b^2},\qquad
d_{\min}^{\mathrm{center}}\ge r+m+h_g/\sqrt 2+\Delta/2,qquad
e_{\mathrm{close}}=\|p_{\mathrm{end}}-p_{\mathrm{start}}\|_2.
\]

## 变量

\(T_{\mathrm{dest}\leftarrow\mathrm{src}}\) 按列向量从右往左连乘；\(m,L,i,l\) 在变换式分别为 map、FAST-LIO 初始帧、IMU、LiDAR。后一式 \(a,b\) 为箱体长宽，\(r\) 为足印外接圆，\(m\) 为安全边界，\(h_g\) 为平面格边长。\(g,h\) 是 A* 的累计成本和四连通 Manhattan 启发值，\(i,j\) 是格坐标。\(d_{\min}^{\mathrm{center}}\) 是到阻断格中心的距离，Phase V 公式额外计入栅格半对角与半个采样步长 \(\Delta/2\)。平滑后的连接还使用到阻断方格边界的精确距离索引和线段采样下界。教学小栅格仅用半格对角余量。执行报告还要核对实际扫掠口径及 clearance 相对于何种几何。

## 源码

[历史 plan_routes.py](../../../../phase2/2026-12-01/M6_navigation/plan_routes.py#L17) 的 `astar`；[Phase V prepare.py](../../P0_robot_patrol/prepare.py#L109) 的 `Clearance`、`case_plan`；[patrol_control.py](../../P0_robot_patrol/patrol_control.py#L13) 的 `Command.compute`；[physics.py](../../P0_robot_patrol/physics.py#L110) 的 `Runner.one`、`Runner.foot_support` 和 `rigid_hits`。

## 真实输入

九楼米制地图和实际阶段配置。当前 provisional 箱体长宽高 0.32×0.28×0.42 m，离地 0.10 m，边界 0.05 m。配置含五个计划 waypoint、速度／转速限制和地面探针，机器人身份未定。 [Phase V 二进制场景的导航配置](../../P0_robot_patrol/navigation.json) · [历史坐标与重力来源](../../../../phase2/2026-12-01/M6_navigation/M6_metric_navigation_scene.md)

## 真实输出

米制规划 waypoint、实际逐步位姿、碰撞和接触证据、最小 clearance 与几何闭合误差。实测长宽属于代理配置；采集系与代理 Base Link 的关系由模拟姿态定义，采集传感器与代理之间无实体安装变换。 [执行记录字段与碰撞入口](../../P0_robot_patrol/physics.py#L110)

## 成功案例

本轮 `p0_patrol_01` 闭环通过 5/5 waypoint，读回轨迹长 9.188 m、46.767 s，位置回差约 0.445 mm，航向回差约 0.000735 rad，1,404 次轨迹采样的全程最小包络净距下界 0.2593 m。6/6 条实际测试路线通过且成功路径碰撞为零，含 4/4 条替代路线。Phase II 历史记录是 13 条静态路线，另列它们的扫掠与位置查询分母。 [九楼场景、图和回放](../../P0_robot_patrol/README.md) · [Phase V 回执](../../P0_robot_patrol/acceptance.json) · [历史分母](../../../../phase2/2026-12-01/M6_navigation/M6_metric_navigation_scene.md)

## 失败案例

Phase V 的 occupied 与 unknown 目标分别拒绝 4/4。窄道的放大半径 0.42 m 对照两端可选，中间不可达。四处封路中有两条原路径直接扫到人工挡块，另两条触及规划使用的 5 cm 安全膨胀范围。 [本轮坏例与分母](../../P0_robot_patrol/acceptance.json) · [本轮测试配置](../../P0_robot_patrol/navigation.json)

## 动手

完成 [实践 B](../hands_on/B_patrol.md) 后，在练习地图对 `loop` 先原样验证，再临时注入障碍 `--block 9,7`。比较路长、最小阻断格中心距离、拒绝格与闭环可执行性。根据候选路段手工重规划，提交具有至少三个 waypoint 且闭合的新路线及其证据。

```bash
python3 study/phase5/2026-12-08/P3_teaching/hands_on/probe.py patrol loop
python3 study/phase5/2026-12-08/P3_teaching/hands_on/probe.py patrol loop --block 9,7
```

## 常见误解

闭合的 waypoint 文件只能证明计划闭合。需要实际执行日志才能计算终点与起点的姿态误差。运动学代理可验证所选几何和轨迹控制，关节、足端受力、真实传感器闭环与现场转移各有独立验收条件。

## 验收题

完成 [10 仿真巡航](../quizzes/questions.md#10-仿真巡航) 的三道题并提交实践 B 命令结果。

## 上下游

M02 的坐标约定和 M09 的米制三态证据是前提，规划使用空间证据，执行评审回到实际记录报告碰撞、接触及误差。
