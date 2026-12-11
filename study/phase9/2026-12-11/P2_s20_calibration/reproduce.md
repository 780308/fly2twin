# P2 复跑、源文件与产物

从 Fly2Twin 根目录使用已有 CPU 原生环境。两段原始 CAL_DEV bag 与 Phase II 视觉地图及特征库均只读。原始复跑沿用历史 FAST-LIO 固定 B 的观测轨迹，原始袋、配置、源码提交和数值版本登记在每步的日志。工作区新增的大文件均在同级 fly2twin_work。此轮 P2 使用 0 GPU 小时。 [传感器登记](sensor_inventory.csv)

## C0、C1、C3

运行 Phase III 入口，以单独新目录重读两窗原 bag 并复现手眼。主交付使用本轮 s20_replay_001 中的 11 次成功命令。

```bash
p="$PWD/study/phase3/2026-12-05/S20_calibration"
work="$(dirname "$PWD")/fly2twin_work/phase9_20261211"
run="$work/s20_replay_reproduce_001"
mkdir "$run"
for w in high low; do bash "$p/run_stage.sh" audit "$w" "$run"; done
bash "$p/run_stage.sh" metadata all "$run"
for w in high low; do bash "$p/run_stage.sh" observations "$w" "$run"; done
bash "$p/run_stage.sh" interpolation all "$run"
for w in high low; do bash "$p/run_stage.sh" fit "$w" "$run"; done
bash "$p/run_stage.sh" cross all "$run"
for w in high low; do bash "$p/run_stage.sh" score "$w" "$run"; done
```

[本轮 replay 原始目录](/home/dongxianghong/projects/fly2twin_work/phase9_20261211/s20_replay_001) · [Phase III 原始流程](../../../phase3/2026-12-05/S20_calibration/reproduce.md)

## C2 · 原版 VGGT

以下入口读取本轮固定 s20_replay_001，CPU BF16、6 线程，权重与源码使用既有独立模型环境。九楼双窗各从样本 60–104 选择八帧训练图，输入栅格 294×224。脚本还产出同一运行的 outdoor1 比较结果。实际运行 2 分 17 秒，最大 RSS 约 7.70 GiB。

```bash
CUDA_VISIBLE_DEVICES="" ../fly2twin_work/environment/native/bin/python -Bu \
  scripts/phase9/sensors/vggt_windows.py \
  ../fly2twin_work/phase9_20261211/vggt_reproduce_001
```

[脚本](../../../../scripts/phase9/sensors/vggt_windows.py) · [结果与输入指纹](vggt_visual_geometry/results.json) · [本轮相机、深度和置信数组](/home/dongxianghong/projects/fly2twin_work/phase9_20261211/vggt_001)

## C4、C5 · 结构拟合和留出

```bash
scripts/phase9/calibration/run.sh \
  ../fly2twin_work/phase9_20261211/s20_replay_001 \
  ../fly2twin_work/phase9_20261211/calib_reproduce_001
```

正式数字取自 calib_structure_003、calib_heldout_002、calib_surfaces_001、calib_comparison_001。拟合 8.54 秒，双窗 240 图留出和附加 32 个时间边缘测试 26.13 秒，标注结构复核 3.50 秒。四阶段各写退出状态、源码哈希、环境与耗时。留出逐帧表记每个候选、具体帧及排除原因，逐像素表记 PnP-排除像素、固定 PnP 残差、候选误差、视觉/LiDAR 深度和状态。相同像素对照由逐像素表直接重算。 [运行入口](../../../../scripts/phase9/calibration/run.sh) · [正式结构拟合](/home/dongxianghong/projects/fly2twin_work/phase9_20261211/calib_structure_003) · [留出逐帧、逐像素与指纹](/home/dongxianghong/projects/fly2twin_work/phase9_20261211/calib_heldout_002) · [带标注的结构检查](/home/dongxianghong/projects/fly2twin_work/phase9_20261211/calib_surfaces_001)

早期 calib_structure_001 的越界代价只有 40 px，可能奖励把困难候选投出画面。修改命令先遇到无 python 别名，calib_structure_002 仍复跑了初版，calib_heldout_001 对应此版。正式拟合从 003 起使用图像对角线 800 px 处理越界，保留两个初版拟合和验证目录及数值。平面与门框证据也保留采样不足的候选。 [初版记录](/home/dongxianghong/projects/fly2twin_work/phase9_20261211/calib_structure_001) · [旧臂留出](/home/dongxianghong/projects/fly2twin_work/phase9_20261211/calib_heldout_001) · [正式判定](calibration_conclusion.md)

Phase IX 的 C0/C1/C3 记录对应主仓库提交 2be342d9a6422910815f97c75352b26640d04d73，FAST-LIO 工作树记录提交 7cc4175de6f8ba2edf34bab02a42195b141027e9。新 C4/C5 文件由统一入口记录工作区 SHA-256。calib_verified_001 通过 4/4 个阶段，拟合、双窗逐像素表、结构平面回执及共同像素数值逐字节一致。低窗仅边缘诊断的一个汇总 P50 有约 4.8×10⁻⁷ px 浮点差，其余汇总相同。 [源码和环境指纹](targetless/replay_identity.txt) · [统一入口复跑](/home/dongxianghong/projects/fly2twin_work/phase9_20261211/calib_verified_001)
