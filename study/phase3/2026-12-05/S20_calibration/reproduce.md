# S20 证据索引与复跑

正式运行 `p1_s20_02` 从 2026-12-05 13:25:02 CST 开始，双窗主评分在 13:25:54/55 退出，13:27 增补 MCU 零偏移的训练插值选择复验。12 个最终记录退出码均为 0，stderr 为空。流程为 CPU，沿用 Phase II COLMAP 4.2.0 和原始 Livox 状态。正式运行的代码 SHA 逐文件与交付脚本核对。独立复核结果由研究阶段单独登记。 [完整运行回执、命令和 SHA](evidence/run_identity.json) · [门判定](evidence/decision.json)

工作区原始目录为 `fly2twin_work/phase3_20261205/p1_s20_02/`，与 `fly2twin_phase3_20261205` 工作树同级。每窗含 `rgb_timing.csv`、`imu.csv`、`odometry.csv`、`packets.csv`、`rgb_mcu_event_link.csv`、`metadata_pps.csv`、`metadata_livox_clock.csv`、`metadata_camera_trigger.csv`、`mcu_unpaired_events.csv`。原始消息日志、老模型、原始 bag 与完整工作缓存保存在各自原目录。交付的合并 CSV 各有 1,440 条视角行、744 条时钟/手眼扫描行和 3,348 条相对运动验证行。小表和代码的校验见 [本目录文件 SHA 清单](evidence.sha256)。

## 复跑命令

在此目录执行以下命令。示例使用同级工作区中的新 ID，拒绝已有运行目录。B/C 参数拟合结束后才运行留出验证与评分。

```bash
projects=$(dirname "$(git rev-parse --show-toplevel)")
run="$projects/fly2twin_work/phase3_20261205/p1_s20_replay"
mkdir "$run"
./run_stage.sh audit high "$run"
./run_stage.sh audit low "$run"
./run_stage.sh metadata all "$run"
./run_stage.sh observations high "$run"
./run_stage.sh observations low "$run"
./run_stage.sh interpolation all "$run"
./run_stage.sh fit high "$run"
./run_stage.sh fit low "$run"
./run_stage.sh cross all "$run"
./run_stage.sh score high "$run"
./run_stage.sh score low "$run"
PYTHONPATH="$PWD:$(git rev-parse --show-toplevel)/study/phase2/2026-12-01/M6_navigation" \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" \
  "$projects/fly2twin_work/environment/native/bin/python" -B mcu_selection_recheck.py "$run"
```

- `audit` 验证原 bag 与 CAL_DEV SHA、与历史 LIO/Phase II 文件匹配、采集 Header、首末点与相机 YAML。无 `rosbags` 的原生环境只用于后续数值计算。
- `metadata` 复读独立 `info.bag` 的 MCU 序号、逐帧完全相等时间标签、PPS 及状态日志。
- `observations` 复用 Phase II 的图像匹配方法并将新划分拆成独立的训练/留出 NPZ。 `interpolation` 和 `fit` 只读取训练对； `cross` 和 `score` 读取冻结拟合及未参与拟合的空间/时间留出。采用历史 BA 评分和摘要时，它仍含有历史时钟选择的间接依赖。
- `mcu_selection_recheck.py` 用 MCU 精确对应的 0 s 事件标签、同一训练筛选规则复验插值臂选择，正式 C 的参数文件不变。
- 原始尝试 `p1_s20_01` 保留初次导入依赖错误、列表比较类型错误、metadata JSON 整数类型错误及更正；该次评分早于新增 MCU 臂。报告数字全部来自 `p1_s20_02`。

验证本目录和本机工作产物的原始文件。

```bash
sha256sum -c evidence.sha256
cd "$projects/fly2twin_work/phase3_20261205/p1_s20_02"
sha256sum -c run_output.sha256
sha256sum -c high/inputs.sha256
sha256sum -c low/inputs.sha256
```
