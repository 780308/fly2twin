# E03 复跑

从冲刺工作树根目录运行。数据库和原图来自同级 `fly2twin_work`，保持历史输入只读。每次使用新的输出目录。CPU 两路串行，映射独立进程各限时 600 秒，以 PyCOLMAP 的全局和增量原生入口读取内容相同的数据库副本。环境为 native Python 3.11.16、PyCOLMAP 4.2.0、Ceres 2.2.0。图表用已经存在的 vidmap Python 和 Matplotlib 3.10.3。 [研究报告](frontend_study.md)

```bash
e03_code=study/sprints/2026-12-01/experiments/E03_frontend
e03_work=../fly2twin_work
e03_run="$e03_work/sprint_20261201/E03_same_database_cpu_$(date -u +%Y%m%dT%H%M%S)"
e03_python="$e03_work/environment/native/bin/python"
"$e03_python" -B -u "$e03_code/run.py" run --work-root "$e03_work" --output "$e03_run"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$e03_python" -B "$e03_code/analyze.py" "$e03_run"
e03_plot_python=/home/dongxianghong/projects/s20_work/vidmap_s20_pilot/environment/vidmap-py310/bin/python
MPLCONFIGDIR="$e03_run/matplotlib-cache" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$e03_plot_python" -B "$e03_code/plot.py" "$e03_run"
```

本轮输出目录为 `E03_same_database_cpu`，其中 `run.json` 保留起止时间、进程退出码、实参、环境覆盖值、基础提交与运行脚本指纹。`database_identity.json` 保留历史 B/D、只读 SQLite backup、本轮两库的字节与语义指纹。各路 `options.txt` 为原生完整选项，`mapping.log` 是运行日志，`models/0/` 为 native COLMAP 二进制模型。分析从磁盘重新加载模型。`per_frame.csv` 共 502 行数据，`adjacent_edges.csv` 共 500 行数据，`three_original_edges.csv` 共 15 行数据，其中明确标记历史与本轮。 [实际运行目录](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu)

打开三张图中的原图、相邻边图及对齐轨迹，对照 CSV 的帧 ID 与 `route`。`summary.json` 给出精确分母、内参、分组重投影与参考中心/方向的百分位。摘要键 `edges.original_edges_total` 是冻结原图顺序中的全部 250 条相邻边。预登记的三条历史跳变由 `three_original_edges.csv` 与边表的 `original_edge` 字段标识。路径和原图哈希可从 `frames.csv` 复核。 [摘要](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E03_same_database_cpu/summary.json)
