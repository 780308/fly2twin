# Day 3 复跑

从冲刺仓库根目录执行。输出使用新目录。所有 E03 和历史输入按只读使用。

```bash
d3_code=study/sprints/2026-12-01/experiments/day3_ba
d3_work=../fly2twin_work
d3_e03="$d3_work/sprint_20261201/E03_same_database_cpu"
d3_run="$d3_work/sprint_20261201/d3_ba_$(date -u +%Y%m%dT%H%M%S)"
d3_python="$d3_work/environment/native/bin/python"
mkdir "$d3_run"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$d3_python" -B "$d3_code/trace_edges.py" "$d3_e03" "$d3_run/trace"
"$d3_python" -B -u "$d3_code/run_ba.py" "$d3_e03" "$d3_run/results" > "$d3_run/console.log" 2>&1
PYTHONPATH="$PWD" "$d3_python" -B "$d3_code/fixed_depth_sensitivity.py" "$d3_work" "$d3_e03" "$d3_run/results" "$d3_run/downstream"
d3_plot_python=/home/dongxianghong/projects/s20_work/vidmap_s20_pilot/environment/vidmap-py310/bin/python
MPLCONFIGDIR="$d3_run/mpl" "$d3_plot_python" -B "$d3_code/plot.py" "$d3_run"
```

主记录位于 `d3_ba_cpu_02`。首轮执行已完成第一次 Ceres 求解，但求解器记录读取对 PyCOLMAP gauge 属性误用了调用，异常保存在 `d3_ba_cpu_01/console.log`。修正后重开独立输出，四个臂均成功生成和重读模型。为原生 API 绑定读取匹配，追踪在本轮目录建数据库副本。  [研究报告](frontend_study.md) · [本轮证据](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d3_ba_cpu_02)
