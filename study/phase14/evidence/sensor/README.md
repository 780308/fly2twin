# ICL RGB-D 传感器标定

第 14 阶段专用校准 `sensor_calibration_002` 通过。取发布序列第 1、753、1508 帧核对相机与深度，再取第 13 阶段轮驱的起点、中点、终点，保持 XY 和旋转，以注册世界的名义地面高度设置 1.40 和 0.18 m。六个位姿只用于校准。[逐射线审计](calibration.json) · [重复渲染摘要](repeat.json)

| 检查 | 实测 |
| --- | --- |
| 发布深度与位姿 | 2,304 / 2,304 有效采样找到同位首交。光轴 z 误差 P50 为 2.22–3.71 mm，P90 为 7.93–14.23 mm。误读成斜射距离后 P50 为 183–307 mm。 |
| 坐标与时基 | 发布负 fy 与 OpenCV 正 fy 的世界射线最大分量差小于 8e-16。位姿编号对应双模态同刻，时间为编号 / 30 s。复用第 13 阶段米制地面注册。 |
| 首交 | 独立 float64 Möller–Trumbore 对照 198 条中心、边缘和内部射线，194 次命中和 4 次未命中状态相同。官方三角面最大 z 差 0.94 µm，独立 OBJ 三角化最大 z 差 1.042 mm。 |
| 低位几何 | 三帧最近表面距离为 184.7–190.0 mm。所有校准位姿的连续 50 mm 近锥无相交，相机中心不在闭合组件内。已知地面点在相机下方 250 mm 时，两种实现的首交偏差均小于 2 µm，移到地面上方 25 mm 时近锥检查拒绝。 |
| 纹理和颜色 | 40 条 MTL 引用需修正。官方渲染包加载完整的 42 张线性 EXR 和 15 张漫反射纹理。发布 RGB 相符深度区的平均通道强度相关 0.897–0.927，RGB RMSE 0.049–0.066。反转 V 后相关 0.067–0.226。 |
| 量化与重开 | 2 线程和 4 线程的独立 RGB-D 批共逐字节一致 18 / 18 文件。六帧约 1.30–1.37 s，峰值 RSS 约 0.48 GiB，含初始化和编码。量程内 PNG 解码最大误差 0.101 mm。 |

三张低位校准图分别有 52,452、64,296、59,792 个参考像素小于 0.5 m，合计 176,540 / 896,255。独立参考保存这些首交，构建深度在 0.5–6 m 内用 `round(z × 5000)` 编码。直接检查机器人预选位姿的连续近锥、中心距表面和闭合组件，为采集可行性门。开口表面使用近锥和最近距离，闭合组件另外检查内部性。

本传感器使用官方 PoseRay 的 48,794 个三角面和逐角 UV。原 OBJ/MTL 与官方压缩包里 42 张同名 EXR 的摘要全部不同。早期版本 `sensor_calibration_001` 的原 OBJ 包 EXR 小样出现硬阴影，正式采用与发布渲染同源的官方 EXR。漫反射按原材质声明的纹理和 UV 变换调制，固定曝光 1.0，线性钳位后编码 sRGB。模型近似省略 POV-Ray 的反射、镜面、透明体、墙面扰动、景深及多重抗锯齿。独立首交、灯罩纹理与材质近似都经过校准，范围限于这个合成场景。[ICL-NUIM Living Room 与源包](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/living_room.html) · [数据来源和许可](../../../../study/phase13/external.md)

以下命令在研究树根运行。校准生成目录每次使用新路径。正式采集沿用同一入口，`--input` 指向自己的观测清单。只有校准批用 `--save-mtl` 保留修订副本。

```bash
set -euo pipefail
W13=../fly2twin_work/phase13_real2sim
W14=../fly2twin_work/phase14_robot_view
PY=../s20_work/method_baselines/environments/pgsr_r0/bin/python
cal=$(mktemp -d "$W14/icl/sensor_replay_XXXXXX")
cp study/phase14/evidence/sensor/{published,paired_fixture}.json "$cal"
scene="$W13/icl/reference_001/raw"
materials="$W13/physical/run_001/official_pov_001/living_room_code.tgz"
world="$W13/icl/run_001/survey/world.json"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
"$PY" -B -m scripts.phase14.sensor --scene "$scene" --materials "$materials" --world "$world" \
  --input "$cal/published.json" --out "$cal/published" --save-mtl
"$PY" -B -m scripts.phase14.sensor --scene "$scene" --materials "$materials" --world "$world" \
  --input "$cal/paired_fixture.json" --out "$cal/pair"
"$PY" -B -m scripts.phase14.sensor --scene "$scene" --materials "$materials" --world "$world" \
  --input "$cal/paired_fixture.json" --out "$cal/camera_check" --check-only
PYTHONPATH="$W13/physical/run_001/site" "$PY" -B -m scripts.phase14.sensor.calibrate \
  --scene "$scene" --materials "$materials" --world "$world" \
  --obj-basis study/phase13/physical/icl_obj_basis.json --published-raw "$W13/icl/input_001/raw" \
  --calibration "$cal" --out "$cal/audit"
```

预期 `PASS 3 published and 6 high/low calibration poses`。高低校准对照与详细数据在服务器 `/home/dongxianghong/projects/fly2twin_work/phase14_robot_view/icl/sensor_calibration_002/audit_floor_controls/`。构建程序只接收本组选中 RGB、量程内深度、K 与位姿。生成器读取的场景、贴图及评测原始 z 单独保存。
