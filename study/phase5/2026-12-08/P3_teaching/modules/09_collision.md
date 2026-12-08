# 09 Mesh、Collision、Occupancy、Free 与 Unknown

## 直觉

Mesh 是三角形表面，collision 是引擎选择参与查询的物理表示，occupancy 是空间观测状态。射线穿过的区域能提供自由证据，射线终点提供表面证据。未扫到或被挡住的地方保留未知，规划把未知与障碍都视作约束。

## 公式

对九楼 10 cm 体素 `k`，令 `Nhit` 为不同回波包命中数，`Npass` 为穿越该体素的不同包数。九楼证据门按以下规则分类。
\[
\mathrm{state}(k)=
\begin{cases}
1 & N_{\mathrm{hit}}\ge2\quad(\mathrm{occupied})\\
0 & N_{\mathrm{hit}}=0\;\land\;N_{\mathrm{pass}}\ge3\quad(\mathrm{free})\\
-1 & \text{其余}\quad(\mathrm{unknown}).
\end{cases}
\]

## 变量

计数单位是独立记录包，防止同包多个采样重复抬高证据。\(k\) 是栅格索引。二维可通行性使用地面支持和箱身高度带，将有障碍的柱判占据、证据不足的柱保留未知，并另用足印检查。

## 源码

[build_occupancy.py](../../../../phase2/2026-12-01/M6_navigation/build_occupancy.py#L59) 的 `endpoint_evidence`、`ray_evidence`、`boundary_mesh` 实现回波、射线和网格边界。[Phase V prepare.py](../../P0_robot_patrol/prepare.py) 的 `project` 与 `terrain` 从冻结三态体素派生箱体高度带和地形属性。

## 真实输入

S20 九楼同一采集窗的 Livox MID-360 回波、光束原点、FAST-LIO 米制位姿和 IMU 重力解。体素地图使用实际观测，九楼 RGB 绑定留出另行保存。 [九楼原始审计](../../../../phase2/2026-12-01/M6_navigation/M6_metric_navigation_scene.md)

## 真实输出

10 cm 三态体素、重复观测支持的地面片及障碍碰撞 Mesh。Phase V 派生地形表的真实台阶高度留空，未知栅格保留 `-1`，缺地形结果保留 `NaN`。 [地图构建入口](../../P0_robot_patrol/prepare.py) · [九楼证据图](../../../../phase2/2026-12-01/M6_navigation/figures/floor9_occupancy_paths.png)

## 成功案例

历史九楼 1,512,000 个体素中，244,958 自由、72,047 占据、1,194,995 未知；13 条通过筛选的历史静态路径都有连续 PhysX 检查。 [九楼独立衍生与查询报告](../../../../phase2/2026-12-01/M6_navigation/M6_metric_navigation_scene.md)

## 失败案例

历史 4 个未知目标全部拒绝，部分直达 PhysX 查询可能无命中。九楼 RGB–LiDAR 的两次历史留出米制深度中位误差为 21.2 cm 与 16.0 cm，均未通过 10 cm 门，留待独立标定。 [未知正反控制与标定失败](../../../../phase2/2026-12-01/M6_navigation/M6_metric_navigation_scene.md)

Phase V 以同一九楼 LiDAR 三态体素派生地形和足印。其 37,800 个二维格有 28,906 个未知，地图入口应报告这个分母与 3D 体素分母的区别。 [本轮地图与验收](../../P0_robot_patrol/acceptance.json)

## 动手

先算真实三态地图未知比例并注明 3D 分母，再打开 [实践 B 的小栅格](../hands_on/patrol_grid.json)。手标一个已有 collider、一个拟可通行区、一个碰撞引擎可能未命中但仍须拒绝的区域。运行一次未知目标探针，对照 `goal_state` 与路径证据。

```bash
python3 study/phase5/2026-12-08/P3_teaching/hands_on/probe.py patrol unknown
```

## 常见误解

空的 OBJ 区域表达缺少几何三角面。它还可能包括未观测、遮挡或过滤区域；自由状态取决于独立射线证据。渲染器给出漂亮的地面时，地面仍需由已标定几何支持。

## 验收题

完成 [09 碰撞与占据](../quizzes/questions.md#09-碰撞与占据) 的三道题并附分母。

## 上下游

M08 解释精度证据，M09 产生地图状态和可查询碰撞面，M10 再按机器人模型与安全边界规划执行。
