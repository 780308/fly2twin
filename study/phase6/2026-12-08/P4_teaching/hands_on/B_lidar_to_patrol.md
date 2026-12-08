# 实践 B · 一条真实 LiDAR 射线怎样影响巡航

用原始 Livox/FAST-LIO 记录追到同一测量地图，再核对机器人经过相邻路线时的命令和物理状态。

```bash
W=../fly2twin_work
out="$W/phase6_20261208/teaching_lidar_practice_01"
mkdir -p "$out"
native="$W/environment/native/bin/python"
ros_py=../s20_work/floor9_minimal_scene_pilot/environment/bin/python
"$native" -B scripts/phase6/teaching/trace_ray.py map \
  "$W/phase2_20261201/m6_floor9_02" "$out/map.json"
"$ros_py" -B scripts/phase6/teaching/trace_ray.py raw "$out/map.json" "$out/raw.json"
"$native" -B scripts/phase6/teaching/trace_ray_plan.py "$W/phase6_20261208/p1_plan_02" \
  "$out/raw.json" "$out/plan.json" --execution "$W/phase6_20261208/p1_exec_01"
```

1. 从 `raw.json` 重建 point time。给出 `record_ns`、`header_ns`、`timebase_ns` 三者用于什么，选用两条位姿比较至少一个变换结果。
2. 任选一个射线穿过的格、一个末端格和一个未观测格。用票据、地面高度、包络和净距阈值解释 3D、2D 和中心可行性。对比单删射线与整格 Unknown 两个操作所得结果。
3. 在 `trajectory_closed_loop.csv` 查回时间和位置，用轮距和轮半径从 v、w 复算左右驱动目标，比较实测轮速。用同一 tick 去 `contacts_closed_loop.csv` 命名一个支撑 link，解释整条路径的最小净距、碰撞事件与闭合误差的测量分母。

提交各步的中间数值和一个自行检查的原始日志行。本人状态 `pending`。

[主教程](../FLY2TWIN_PIPELINE_MASTER_TUTORIAL.md) · [本轮机器人可视化](/home/dongxianghong/projects/fly2twin_work/phase6_20261208/p1_view_02/index.html)
