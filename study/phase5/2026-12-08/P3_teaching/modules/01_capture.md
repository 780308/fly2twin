# 01 原始数据、视频时间戳、曝光和关键帧

## 直觉

关键帧是一组覆盖轨迹、场景表面和观察方向的测量。相邻画面需要能认出同一特征，也要有足够的相机平移，才能从两条射线恢复三维位置。纯转动、重复画面和运动模糊都可能让图像数量增加而几何约束很少。

## 公式

\[
t_i^{\mathrm{display}}=(\mathrm{PTS}_i-\mathrm{PTS}_0)\,b,\qquad
S_i=\operatorname{Var}(\nabla^2 I_i),\qquad
\theta=\arccos(\hat r_1\cdot\hat r_2).
\]

## 变量

\(b\) 是秒每 tick，\(\mathrm{PTS}_0\) 是所选显示时间原点，\(I_i\) 是灰度图，\(S_i\) 是拉普拉斯方差清晰度代理。\(\hat r_1,\hat r_2\) 是同一三维点在世界坐标下的两条归一化观察方向，\(\theta\) 是三角化角。曝光中心须有曝光或触发证据，滚动快门下还可能依赖行号。

## 源码

- [extract_frames.py](../../../../../recon/video/extract_frames.py#L97) 的 `sharpness_scan`、`select` 与 `extract` 分别计算清晰度、分时间段保留帧及按源编号输出。
- [select_windsor.py](../../../../phase3/2026-12-05/Windsor_selection/select_windsor.py#L111) 的 `probe_packets`、`measure_pair`、`optimize` 把源 PTS、成对几何和训练候选串起来。

## 真实输入

Windsor 原始 3840×2160 H.264 视频，24 fps、流 time base 为 1/12288 s、start PTS 为 0。复核源 SHA 和时间基准。 [源视频清单](../../../../phase2/2026-12-01/M7_raw_video/source_manifest.json)

## 真实输出

逐帧候选表含源帧 ID、PTS、清晰度、JPEG SHA、A/B 选择状态和候选边异常标签。开发 PTS 另行冻结。 [候选表](../../../../phase3/2026-12-05/Windsor_selection/candidate_manifest.csv) · [冻结开发 PTS](../../../../phase3/2026-12-05/Windsor_selection/frozen_development_pts.csv)

## 成功案例

Windsor A 的 176/176 张选帧全部注册，154 张用于深度和外观优化，22 张保留为固定开发相机。 [输入与资产证据](../../../../phase4/2026-12-08/scientific_signoff.md)

## 失败案例

Phase IV 的 outdoor1 8.70 s 停车位置跨越 10.47 s 的 RGB 锚点间隙，S55 与 S80 画面均模糊。它指出 RGB 假设的诊断位置，验证 RGB 干预须冻结开发图、深度和相机。Phase III 的九楼校准也单独保留了记录时差与物理曝光的证据边界。 [停车区诊断](../../../../phase4/2026-12-08/S_s20/depth_55_80_ablation.md) · [九楼时钟审计](../../../../phase3/2026-12-05/S20_calibration/clock_and_frame_audit.md)

本轮 Phase V 入选 4 张停车训练帧，近地组没有合规新增帧。候选表保存 bag record 时间、header 时间和空的 MP4 PTS 字段。用这种源身份可以分别查实际读取的相机消息和是否有视频时间依据。 [本轮候选表](../../P1_s20_rgb_coverage/candidate_frames.csv)

## 动手

从仓库根目录执行。先手算 bin 1 中两张 A/B 候选的显示时刻和时间差，再用输出核对。改为 `--bin 0`，记录两处候选证据、冻结开发相机的方法及两个可区分纯转动和低视差的检查量。

```bash
python3 study/phase5/2026-12-08/P3_teaching/hands_on/probe.py frames --bin 1
```

## 常见误解

标称帧率是总体属性，逐帧 PTS 才提供单帧的显示时间。较高的清晰度有助于特征定位，深度可观性还取决于相机运动和场景。

## 验收题

完成 [01 数据采集](../quizzes/questions.md#01-数据采集) 的三道题，附候选帧与来源表行。

## 上下游

输入是采集视频和时钟元数据，输出是可追溯的 RGB、时间戳及角色划分。M02 用这些图建立相机和轨迹，M08 按冻结身份评价。
