# 复跑 TUM Freiburg1 Room 的两个局部用例

使用 Phase VI 冻结的 TUM 米制 RGB-D 场景、代价图、路线和实测重力。启动器先与 S20 逐字节比较机器人 USD 和完整车型配置（包含控制器），再分别新开一个 Isaac Sim 5.0.0 CPU PhysX 进程执行局部闭环、紧通带。运行结束后独立遍历原始轨迹、接触及输入哈希。[启动器](../../../../scripts/phase7/tum/run.sh) · [回读校验](../../../../scripts/phase7/tum/verify.py)

```bash
cd /home/dongxianghong/projects/fly2twin_phase7_20261210
r=../fly2twin_work/phase7_20261210
out=$(mktemp -d "$r/tum_XXXXXXXX")
scripts/phase7/tum/run.sh "$out/first"
scripts/phase7/tum/run.sh "$out/repeat"
cmp "$out/first/verification.json" "$out/repeat/verification.json"
```

原始 CSV 在各次运行的 `closed_loop/` 和 `narrow/` 下。检查 `physx_execution.json` 可读四刚体、轮关节、重力与静态 Mesh 指纹，`metrics.csv` 给出时间、误差和支持统计。`verification.json` 包含各自的原始文件 SHA。输入包需保留同级 `fly2twin_work/phase6_20261208/p2_exec_01` 和 `phase7_20261210/p0_s20_001`，可向启动器传入这两个目录的替代位置。
