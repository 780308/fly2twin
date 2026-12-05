# P4 高预算网格评价复跑

运行使用 `fly2twin_work/phase3_20261205/p4_m5_high_budget_01/`。Phase II 环境、原始计量方法、扫描文件、裁剪、坐标变换与两个 OBJ 均复用。前置 SHA 审计覆盖 7 个冻结输入、32 个历史 JSON 及 32 个历史 NPZ。新的面积采样按每臂固定 seed 重新初始化。 [冻结协议](predecision.md) · [基线输入](../../../phase2/2026-12-01/M5_mesh/M5_inputs.json)

## 启动

从本目录执行，选择新运行 ID。默认用四个逻辑 CPU `24–27`；如需要更改 affinity，向两个入口传入同一组四个可用逻辑 CPU。三个历史 seed 的 4M 输入从 Phase II 的实际文件读取。

```bash
projects=$(dirname "$(git rev-parse --show-toplevel)")
out="$projects/fly2twin_work/phase3_20261205/p4_m5_replay_01"
./run_extension.sh "$out"
./run_analysis.sh "$out"
```

- `run_extension.sh` 保存每个阶段的命令、源码 SHA、起止、stdout/stderr、退出码与 GNU Time 资源记录。参考准备重开 PLY/裁剪和两个 OBJ，核对点/面数、坐标范围、冻结 Sim(3) 和激光空间分块，持久化一个共同的激光坐标数组。每个面积臂在四线程独立进程中重新打开原 OBJ、裁剪和共同参考，调用原 Phase II 的 `measure.run_case`。输出每臂 JSON 与压缩的空间块 NPZ。测量用同版本 Open3D 0.19.0、NumPy 1.26.4 和 SciPy 1.15.3。
- `run_analysis.sh` 重开史料与新输出，重算整数分母、命中、P/R/F，并从 32 个旧臂恢复历史空间域。重新积算固定共享块权重并生成表与图。该过程检查保留的输出与旧 4M 配对区间。双向距离分位数由测量脚本以全域精确最近邻直接计算；空间 bootstrap 的距离分位数才依赖直方图。
- 原始每臂文件位于 `results/arms/`；`summary/bootstrap_weights.npz` 保存两个域的块索引和全部 2,000 组整数权重；`summary/spatial_blocks.csv` 保存每个空间块逐臂分母、原阈值命中与局部分位数。中心报告、精简统计与 SHA 放在本目录，缓存留在同级工作区。 [读回协议及判定](evidence/bootstrap_readback_and_decision.json) · [运行回执](evidence/run_receipt.json)

```bash
sha256sum -c evidence.sha256
cd "$projects/fly2twin_work/phase3_20261205/p4_m5_high_budget_01"
sha256sum -c run_artifacts.sha256
```
