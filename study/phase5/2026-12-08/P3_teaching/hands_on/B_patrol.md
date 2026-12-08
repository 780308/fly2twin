# 实践 B · 机器人巡航判断

预计 25–35 分钟。小栅格用于手算，约束来自九楼案例的三态和保守足印原则。小栅格为教学构造，坐标按列 x、行 y，左上索引 (0,0)，y 随文本行增加。格长 0.20 m。点号是 free，井号是 occupied，问号是 unknown。路线名只标记候选；看 [地图与候选点](patrol_grid.json) 先手判，再验证。

## 操作

1. 输入卡中的候选 `direct` 与 `upper` 有同一起终点。计算代理外接圆半径 0.16 m、安全边 0.05 m、半格对角之和，与候选路线最近阻断格中心距比较。然后尝试把代理和安全边都设为零，解释发生变化的格。
2. 分别对 `unknown`、`occupied` 候选判断目标。给出“即使碰撞查询无命中也须拒绝”的依据，并区分目标状态和中间路线遇到的阻断。
3. 检查 `loop` 的起点终点、路长和最小距离，注入 (9,7) 障碍后重查。用 `custom --via` 提交一条至少三个不同 waypoint、回到起点的修订回路。路线各段沿栅格轴，连续运动安全仍依赖实际碰撞扫掠。这份练习只做离散格检查。
4. 回到真实九楼 P0 配置，查出车身、离地、安全边、转速和采样间隔。在 P0 回放或正式回执中找到至少一个路径执行样例和一个拒绝样例，标注地图端拒绝分母与实际检查段数。 [九楼逐例回放](../../P0_robot_patrol/README.md#查看结果) · [Phase V 执行回执](../../P0_robot_patrol/acceptance.json) · [九楼导航配置](../../P0_robot_patrol/navigation.json) · [历史可查的九楼拒绝与碰撞](../../../../phase2/2026-12-01/M6_navigation/M6_metric_navigation_scene.md)

```bash
B=study/phase5/2026-12-08/P3_teaching/hands_on/probe.py
python3 "$B" patrol direct
python3 "$B" patrol upper
python3 "$B" patrol direct --radius 0 --margin 0
python3 "$B" patrol unknown
python3 "$B" patrol occupied
python3 "$B" patrol loop --block 9,7
python3 "$B" patrol custom --help
```

自定义命令在 `--via` 后按顺序传入 `x,y` 坐标，首尾都写 (3,6)，不要带括号。最终加 `--block 9,7` 复核同一障碍对照。

## 提交

给出每条候选「准许或拒绝、最短距离与阈值、理由、格状态」，并给出改路的新 waypoint、命令输出和地图格闭合判据。最后说明实际九楼日志中接触支持、最小 clearance、闭合误差分别检验什么。 [导航模块](../modules/10_patrol.md)
