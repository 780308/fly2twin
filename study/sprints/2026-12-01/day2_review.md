# 计划第 2 天验收 · Truck 端到端重建

执行日期为 2026 年 12 月 1 日。微型重建沿用前一阶段提前完成的 E01，从 16 张训练图经 VGGT、融合、500 步优化得到 286,771 个高斯。本次从 18 个历史预测窗口重新融合完整 D 场景，补渲染微型模型的训练起点，并重算两条相机轨迹。[逐阶段教程](pipeline_walkthrough.md) · [当天日结](daily_log.md) · [独立复核](day2_independent_review.md)

## 计划的七项任务

| 任务 | 怎么检查 | 结果与证据 |
| --- | --- | --- |
| 1．选择教学案例 | 对照相同的三对照片与相邻相机的转角 | D/E 为主案例，公开 A 提供参考，历史 B 展示全局解算跳变。新的受控复跑见下表。[原图](experiments/baseline/jump_pairs.jpg) |
| 2．冻结输入 | 从磁盘重读清单、JPEG、相机、VGGT 权重、预测及初始化点云，核对可用的历史 SHA-256 | 251 张图分为 220 张训练、31 张开发。18 个深度窗口只取训练图。重新生成的四份基线审计文件逐字节等同前一阶段。[输入指纹](experiments/baseline/input_and_result_hashes.csv) · [审计代码](experiments/audit_baseline.py) |
| 3．重开全场中间态 | 以 D 的缓存预测重做尺度、有效域、多视图融合；重开训练种子、训练访问记录、checkpoint 和导出 PLY | 重算得到 225,802 点，融合 PLY 与历史文件逐字节一致。训练访问记录覆盖 220 张图、合计 15,000 步。此前两种表示的 31 帧渲染已留档，本次复核重新读取随图 PNG 核算差异。[全场复算](../../../../fly2twin_work/sprint_20261201/day2_acceptance_01/replay_checks.json) · [历史模型重开](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/historical-D/summary.json) |
| 4．4–16 图完整微型运行 | 重读隔离运行的 12 阶段记录，从 16 张训练图跟到固定相机渲染和导出 | E01 使用已估计的 D 相机，原版 VGGT 实际前向，一个深度窗口，55,293 个融合点，40,000 个初始高斯，500 步后 286,771 个。2/2 张开发图的 PLY 与 checkpoint 重开通过。[输入、命令与阶段退出码](experiments/E01_pipeline/README.md) |
| 5．逐阶段可视化 | 顺序查看照片、轨迹与稀疏点、深度、置信度、掩码、融合点云、0 步和 500 步固定视角、误差图 | 教程给出各阶段对应的图和操作。打开浏览器可移动、切换点云和高斯，或播放 8 秒视频。[教程](pipeline_walkthrough.md) · [训练前后及误差定位](experiments/E01_pipeline/day2_learning/README.md) · [交互展示](http://127.0.0.1:8771/) |
| 6．记录阶段开销 | 看每阶段墙钟、峰值 RSS、设备显存增量和产物大小 | E01 成功运行的 GPU 阶段合计 24.97 秒，含历史 D 重开。峰值显存增量 4,810 MiB，运行目录共 255,018,045 字节。本次全场融合另用 CPU 9.10 秒，峰值 RSS 1,474,388 KiB，输出 206,097,570 字节；0 步渲染墙钟 2.15 秒，显存峰值增量 774 MiB。[12 阶段资源表](experiments/E01_pipeline/README.md) · [全场融合计时](../../../../fly2twin_work/sprint_20261201/day2_acceptance_01/full_fusion.time) · [0 步渲染计时](../../../../fly2twin_work/sprint_20261201/day2_learning_init_01/evidence/initial-render.json) |
| 7．跟踪一个像素 | 取训练帧 10 的深度格点 (258,146)，用该帧的 K 和 c2w 反投影，再投到邻帧 | 相机 z 为 1.62924445 个工作单位，10/10 个可见邻帧支持。9 项归入体素行 35962，种子 42 将其选为初始高斯行 7437（均从 0 数）。训练期间复制、分裂和剪枝，未保存后代行号。[逐项数值](../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/teaching/pixel-trace.json) · [图解与练习](experiments/E01_pipeline/day2_learning/README.md) |

## 固定相机下，训练改善了哪里

| E01 开发帧 | 初始化 PSNR | 500 步 PSNR | 画面上方三分之一占全图 RGB 平方误差 |
| --- | ---: | ---: | ---: |
| 8 | 8.84 dB | 14.37 dB | 87.74% |
| 16 | 9.25 dB | 14.59 dB | 78.83% |

两帧均为 640×357。PSNR 用浮点渲染与参考 RGB 计算；空间占比从已保存的 8 位图按相同像素区域计算。先看树冠和天空边界，再看车身及路面，用图中固定裁框核对。两张图的 RGB 参与了上游 SfM，深度预测和外观训练分别使用已登记的训练图。场景尺度为任意单位，图像指标衡量固定相机的外观。[同相机起点与终点](experiments/E01_pipeline/day2_learning/figures/training-before-after.jpg) · [第 8 帧](experiments/E01_pipeline/day2_learning/figures/frame-08-defects.jpg) · [第 16 帧](experiments/E01_pipeline/day2_learning/figures/frame-16-defects.jpg)

## 完整 D 的复算怎样复验

从研究工作树根执行。以下命令会创建新的运行目录，重用冻结的相机及 VGGT 预测。

```bash
source scripts/truck/env.sh
export CUDA_VISIBLE_DEVICES=''
d2_run=$(mktemp -d "$FLY2TWIN_WORK/sprint_20261201/day2_acceptance_XXXXXX")
git rev-parse HEAD > "$d2_run/source_commit.txt"
study=study/sprints/2026-12-01
python "$study/experiments/audit_baseline.py" "$FLY2TWIN_WORK" "$d2_run/baseline"
python scripts/truck/depth_fuse.py --input "$FLY2TWIN_WORK/data/prepared/D" \
  --depth "$FLY2TWIN_WORK/truck/D/depth/vggt-1b" --output "$d2_run/full_fusion" --cap 300000
python "$study/experiments/E01_pipeline/verify_full_fusion.py" \
  "$FLY2TWIN_WORK" "$d2_run" > "$d2_run/replay_checks.json"
```

重算的 10 个文件中，9 个与历史文件 SHA-256 完全相同。第 10 个是计时报告，逐字段比较仅墙钟秒数不同。导出相机逐项匹配原始相机，深度图的 K 已按 518×294 缩放。31 张开发图的深度及掩码全部为零；220 张训练图合计有 16,309,826 个掩码有效像素。[复验代码](experiments/E01_pipeline/verify_full_fusion.py) · [数值结果](../../../../fly2twin_work/sprint_20261201/day2_acceptance_01/replay_checks.json)

把融合阶段的 `fused.ply` 和导出阶段的 `cloud.ply` 直接相互比较，225,802 个点的坐标和顺序全部一致。在 677,406 个颜色通道中，9,267 个相差一个 8 位色阶，都对应半整数处的舍入。导出路径从 float32 初始化数组再量化，按这条路径重算可逐元素还原导出云的坐标和颜色。[融合写出](../../../scripts/truck/depth_fuse.py) · [导出量化](../../../recon/io/ply.py)

## 按首日日结提前完成的相机对照

两种 CPU 求解器各自读取同一匹配数据库的一份副本，11 张表的内容指纹一致。1,873 对候选中有 1,143 对达到至少 15 个内点。随机种子 42，10 线程。先登记历史跳变位置，再按时间检查全部 250 条边。异常阈值为光轴转角大于 60°、完整相对旋转大于 60°、或位移超过该轨迹相邻步长中位数的 5 倍。

| 本次实际求解 | 注册 | 异常边 | 第 109→110 帧光轴转角 | 开发观测重投影 P50 / P90 | 对齐 A 后开发相机中心误差 P50 / P90 |
| --- | ---: | ---: | ---: | --- | --- |
| GLOMAP | 251/251 | 3/250 | 169.03° | 0.348 / 0.967 px，29,186 个观测 | 1.528 / 3.479 个 A 工作单位 |
| 增量 COLMAP | 251/251 | 0/250 | 9.86° | 0.362 / 1.035 px，28,392 个观测 | 0.00149 / 0.00256 个 A 工作单位 |

GLOMAP 的三处跳变仍在 69→70、109→110 和 226→227。虽然其重投影中位数略低，三处转角仍与公开参考 A 相差很大。A 是公开处理包的相机参考。相似变换仅用 220 张训练图的相机中心拟合，再评价 31 张开发图；重投影误差来自两种解算各自已拟合的特征观测。后续深度对照固定使用历史 prepared/D 的增量相机和工作坐标。单次种子下的受控比较可支持这一选择，更换随机种子及单独改变 BA 参数的影响仍待研究。[两路复跑记录和图](experiments/E03_frontend/frontend_study.md) · [三边逐项表](../../../../fly2twin_work/sprint_20261201/E03_same_database_cpu/three_original_edges.csv)

## 验收结论

微型流程完整、各阶段有图及可追踪的输入输出、历史 D 的 checkpoint 与独立 PLY 在 31/31 个机位的渲染一致性通过，逐阶段教程与教学图齐备。相机矩阵的方向、相机 z、SfM 工作尺度和训练归一化均可从具体像素复算。数值核心 17/17 项通过，通用测试 131 项通过，1 项因缺本地参考窗口跳过。个人讲解掌握程度留给教程末的自测核对。[独立复核记录](day2_independent_review.md) · [数值测试](../../../../fly2twin_work/sprint_20261201/day2_acceptance_01/core_tests.log) · [通用测试](../../../../fly2twin_work/sprint_20261201/day2_acceptance_01/pytest.log)

决策层根据独立复核签收 7/7 项任务、4/4 条技术验收，准予进入第 3 天。前端专题先核对上述三条边在全局求解各阶段的去留与残差，再判断能否构造起点和观测均相同的 BA 对照。
