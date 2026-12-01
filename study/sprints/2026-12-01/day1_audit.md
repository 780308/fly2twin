# 12 月 1 日 · 基线与历史实验审计

本次从周报提交 `69a38c381083ea61867e6cf852be31ff2521485a` 建立独立工作树 `../fly2twin_sprint_20261201`，分支 `research/one-week-sprint-2026-12-01`。实验大文件写入 `../fly2twin_work/sprint_20261201/`。旧 Truck 工作树为 `../fly2twin_truck` 的 `f25cb8a`。周报工作树启动时只有 `.vscode/`、`plan.md`、`truck_reproduction_instruction.md` 三项未跟踪。计划原文与本地研究副本的 SHA 一致。[计划](PLAN.md) · [启动时的工作树清单](../../../../fly2twin_work/sprint_20261201/day1/worktrees.txt)

本轮复核从历史逐帧文件重算均值，从 c2w 矩阵重算相邻光轴夹角。重新读取 D 的 251 张 JPG、18 份训练窗、VGGT 权重、融合初始点、完整 PLY、OBJ、视频及 ZIP，逐文件指纹保存在表中。独立复核另按 frame_map 检查 A/B/C-stills/D 的 251 张图和 S20 F 的 88 张图，并从 ZIP 验证 124 项 CRC。[输入与结果指纹](experiments/baseline/input_and_result_hashes.csv) · [复算脚本](experiments/audit_baseline.py) · [实验登记](experiments/experiment_registry.csv)

## Truck 历史基线

每行均为 15,000 步，31 张固定开发视角，各图等权。PSNR 来自 float 渲染，LPIPS 为 AlexNet。A/B/D 在 640×357 上每图 228,480 个 RGB 像素、218,610 个 SSIM 有效中心。C-stills 在 640×354 上每图 226,560 个像素、216,720 个中心，须在自己的像素域解释。[原始逐帧数据的本次汇总](experiments/baseline/historical_scores.csv)

| 历史相机路线 | VGGT-1B PSNR / SSIM / LPIPS | DA3 PSNR / SSIM / LPIPS |
|---|---:|---:|
| A，公开处理包相机 | 18.4316 / .7294 / .2211 | 17.2149 / .7016 / .2741 |
| B，全局求解 | 15.8709 / .6137 / .3796 | 15.4118 / .6019 / .4234 |
| D，增量求解 | 19.7735 / .7604 / .1799 | 16.6233 / .6815 / .3140 |
| C-stills，官方静态采样图 | 18.2738 / .7205 / .2257 | 16.7487 / .6775 / .3046 |

- **数据用途。** A/B/D 各注册 251/251 张，220 张训练、31 张开发。开发 RGB 参与 SfM 且用于既有模型选型。深度每组 18 窗共 288 次图像输入，去重后为 220 张训练图，开发交集为 0。E 指向 D 的同一个 15k 模型。上表全部为固定机位，Truck 此协议没有拟合目标 RGB 后的对齐分数。
- **为什么选择 D。** B 有 3/250 条跳变边，涉及 6 帧。69→70、109→110、226→227 的光轴转角分别为 148.55°、169.03°、152.73°，D 对应 2.24°、9.86°、9.37°。两者各有 251 帧注册。B 的 205,347 个训练观测重投影误差 P50/P90 为 0.358/0.997 px，D 的 200,461 个为 0.371/1.074 px。只按重投影排序会选错这里的轨迹。对照时打开相邻图和三段前后局部轨迹。[本轮边表](experiments/baseline/camera_edges.csv) · [跳变处的三对原图](experiments/baseline/jump_pairs.jpg) · [历史轨迹图](../../../reports/truck_refined/figures/truck-sfm.png)
- **哪个因素真正改变了。** B/D 的 SQLite 数据库文件字节摘要不同，独立复核逐行核对了 11 张业务表，关键点、描述子与 1,873 对匹配/验证几何一致。A/B/D 的原始 VGGT 窗 18/18 份 SHA 相同。换相机后尺度、邻视图、体素、初始点和训练归一化随之改变。多视支持从 B 的 3,067,740/4,046,148 到 D 的 4,003,102/4,029,194；B/D 的最终体素边长分别为 0.02233/0.02000 工作单位。D 相对 B 的逐帧 PSNR 在 28/31 图上提高，总均值差 3.90 dB。效应包含从前端到渲染的全部变化。[B 融合明细](../../../../fly2twin_work/truck/B/fuse/vggt-1b/report.json) · [D 融合明细](../../../../fly2twin_work/truck/D/fuse/vggt-1b/report.json)
- **一个具体失败。** D 同一排程在 2k、4k、15k 分别为 18.1677、19.0278、19.7735 dB。15k 最差的第 248 帧为 11.36 dB，可在近景看到漂浮物。先打开原图/渲染对照，再检查该处训练视角覆盖和支持深度。[第 248 帧](../../../reports/truck_refined/figures/truck-fixed-248.jpg) · [历史训练曲线](../../../../fly2twin_work/truck/runs/D-vggt-15000/train/curve.csv)
- **展示。** 独立复核在本轮用浏览器实开历史展厅，加载高档 1,117,101 个高斯、前移相机后画面改变，视频可定位到第 10 秒。D 的漫游成片为 30 秒，960×536，24 fps。离线包 391,543,350 字节。点云、高斯、网格各自留有指纹。[离线 ZIP](../../../../fly2twin_work/truck/packages/truck-vggt.zip) · [历史视频](../../../../fly2twin_work/truck/runs/D-vggt-15000/video/walkthrough.mp4)

## 几何、尺度与碰撞

D 的整数中心 K 对应去畸变 RGB，c2w 采用光轴右/下/前。训练稀疏观测的正 z 中位数先映射到 2 个工作单位。激光计分时另用 Sim(3) 转入扫描坐标。场景导出的重力方向、实测米制和可通行自由空间均待测。[源坐标变换](../../../../fly2twin_work/data/prepared/D/source_to_work.json) · [扫描配准](../../../../fly2twin_work/truck/D/laser-alignment.json)

| 历史几何资产及协议 | 预测点中距激光 <5 mm | 激光点中距预测 <5 mm | F-score |
|---|---:|---:|---:|
| D 融合点云，固定裁剪与体素 | 16,055 / 115,568 | 98,746 / 6,251,918 | 2.8364% |
| D 碰撞 OBJ，按面积取 200 万个表面样本后裁剪、体素化 | 227,629 / 723,127 | 1,007,808 / 6,251,918 | 21.3214% |

同一 OBJ 只取网格顶点得到 1.1136%。报告必须交代采样规则。31 个开发机位对重读 OBJ 的射线命中数为 209,128/298,220，中央 68,220/74,555，上方四分之一 14,822/76,570。OBJ 有 119,999 个三角面、13,973 条边界边、66 个分量。未命中可能来自表面缺失或射线离开场景。作为独立参照，官方 COLMAP 点云同协议 F-score 为 64.338%，其采集和点密度与 D 有别。[官方参考点云评分记录](../../../reports/truck_refined/records/reference-colmap-fixed.json)B 的激光配准有 163/220 个训练内点，开发机位残差 P90 为 7.86 m，该对齐下留空几何成绩。[点云评分](../../../../fly2twin_work/truck/D/laser/vggt-1b/summary.json) · [网格采样审计](../../../reports/truck_refined/records/mesh-sampling.json) · [分区射线](../../../../fly2twin_work/truck/runs/D-vggt-15000/surface/rays.csv)

## Counter、S20 及外部阻塞

- Counter 从冻结的 210 训练 / 30 评价中取 80 张训练。Fly2Twin 2k 的固定 30 图为 22.3922 dB / .7590，历史 revisit-on 为 21.7896 / .7537。历史 30k PGSR 使用不同训练集与分辨率。其表面后处理触发内存上限，已有原始网格；视觉模型、原始网格、后处理的状态须分开登记。[Counter 首轮逐帧结果](../../../../fly2twin_work/counter/20261128_v1/evaluation/per_view.csv) · [后处理记录](../../../../s20_work/method_baselines/pgsr_r1_mesh_20260926T125111Z/gate_results.json)
- S20 首轮为 72 张训练 RGB、55 张有效深度和 8 张开发图。历史 PGSR 补覆盖组与 F 均为 80 训练 / 8 开发，8 张开发图是 955–958、1049–1052。PGSR 补覆盖为 15.7337 dB / .6307，F 为 16.5648 dB / .6350，6/8 图改善。初始点云的投影覆盖是按 8×8 像素划格后统计有效格，81,531/117,536 → 26,835/117,536。深度来源、有效域、融合点及归一化半径均改变。F 有固定渲染、PLY 和重开结果，F 专属 HTML/MP4 在历史运行目录未定位。[逐帧对照](../../../../fly2twin_work/truck/F/comparison/per-frame.csv) · [有效域审查](../../../../fly2twin_work/truck/F/comparison/512-domain-audit.json)
- Truck 官网页面采样图 C-stills 已完成。原 MP4 历史取得 81,894,226 / 2,957,849,084 字节，最后的已保存请求返回配额 HTML。Omega 最后的已保存权重请求为 HTTP 401；当天沿用磁盘中已校验的公开 VGGT-1B。两个外部资源的在线访问状态此处按历史记录登记。[视频请求记录](../../../../fly2twin_work/data/video-resume-last-probe.json) · [Omega 请求记录](../../../../fly2twin_work/environment/truck/depth/omega-access.json)
- 本轮 CPU 检查为共享核心 17/17 通过，通用测试 131 通过、1 跳过。跳过项需要未分发的 office_gs_02 参考窗口。审计脚本首轮读取逐帧重投影遇到第 8 帧缺行，回查后确认历史观察表只覆盖训练图。修正后的 CSV 用空值表示开发图该项缺测。[核心测试](../../../../fly2twin_work/sprint_20261201/day1/core-tests.log) · [通用测试](../../../../fly2twin_work/sprint_20261201/day1/tests.log)

完整调用链、机器实测、当天新增实验分别见 [教学图](pipeline/pipeline_map.md)、[集群盘点](cluster_inventory.md) 和 [日结](daily_log.md)。
