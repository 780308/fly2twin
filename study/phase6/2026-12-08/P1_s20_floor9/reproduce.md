# s20 复现

从仓库根目录运行下列命令，只读加载 p1_exec_01 的场景包，逐用例重新执行并核对轨迹和接触的 SHA-256。

```bash
work=../fly2twin_work/phase6_20261208
scripts/phase6/dynamics/run.sh replay "$work/s20_verify_01" "$work/p1_exec_01/replay.json"
python3 scripts/phase6/dynamics/verify_replay.py "$work/p1_exec_01" "$work/s20_verify_01"
```

从米制射线开始重建、HTML 和视频入口见[项目复现说明](../reproduce.md)。[首轮执行](physx_execution.json) · [全矩阵重开](full_replay.json) · [实际扫掠](actual_sweeps.json)
