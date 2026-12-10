# 独立启动 S20 巡航

在服务器新终端运行以下命令。每次创建新的运行目录，保存实际使用的配置、代码和输入指纹。第一行进入 Phase VII 工作树。一次启动依次执行五个用例，每个用例重新打开 Stage、从已知 Free 起点放置同一底盘并落地。只跑一个用例时，在最后一行追加其 ID，如 `dynamic_obstacle`。

```bash
cd /home/dongxianghong/projects/fly2twin_phase7_20261210
r=../fly2twin_work/phase7_20261210
p="$r/p0_s20_001"
plan=study/phase7/2026-12-10/P1_robot_patrol/experiment.json
out=$(mktemp -d "$r/patrol_XXXXXXXX")
scripts/phase7/patrol/run.sh "$p" "$plan" "$out/run"
```

`status.json` 汇总每个用例；各子目录的 `trajectory_*.csv` 给出逐步实测位姿、两轮命令与轮速，`contacts_*.csv` 给出接触对、法向冲量与接触距离，`events.json` 给出航点和状态转换，`costmaps_before_after.npz` 可直接比较前后地图。用以下命令验证原始文件、根据当前实物重新生成计划，并用独立实现复算实际轨迹与整车包络净距。地面接触、输入哈希、终点和速度均在本轮回执中保留。[用例指标](metrics/patrol.csv) · [冻结配置](experiment.json) · [扫掠复算](metrics/swept_clearance.json)

```bash
py=../fly2twin_work/environment/native/bin/python
(cd "$out/run" && sha256sum --check --quiet artifacts.sha256)
"$py" scripts/phase7/patrol/prepare.py "$p" "$out/regenerated.json"
cmp "$out/regenerated.json" "$plan"
"$py" scripts/phase7/review/trajectory.py "$p" "$out/sweep.json" \
  "$out/run"/{closed_loop,narrow_measured,narrow_reference,control_no_obstacle,dynamic_obstacle}
```

如需重新组装冻结的 P0 场景，按已有 CPU 和 RTX 入口从历史资产开始。打开场景后按 Play 可检查默认起点静置；上述命令会在独立的 Isaac Sim 进程实际启动控制器。摄像机录屏入口另见展示目录。[组装与 GUI](../P0_s20_scene/scene_validation.md) · [录像与播放器](../P2_video/reproduce.md)
