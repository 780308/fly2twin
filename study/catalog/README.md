# 分阶段材料目录

[返回学习索引](../README.md) · [机器可读覆盖与历史映射](coverage.json)

先按学习索引练习，再用各组补查材料。组内顺序从课程或复现入口到工具和实验案例，最后是当时的冻结协议与原始验收。教学文档中可独立使用的章节沿正文目录阅读，章节定位也收进覆盖清单。

## 现行维护练习

- 已学过位姿和深度转换后，从[注册输入](../../recon/docs/INPUTS.md#version-1-calibrated-rgb-d-and-embedded-poses)读一帧，再用[原始 TUM 小样](../../maintenance/tum_sample.py)连接相机、深度和留出划分。核对[重开结果](../PROJECT.md#cpu-从真实输入到点云)和[损坏恢复](../../recon/docs/INPUTS.md#stage-receipts-and-restarting-a-run)。
- 已学过 PnP 后，用[四帧工具](../../maintenance/robot_smoke.py)比较清晰图与模糊图，再读[状态含义](../PROJECT.md#读定位结果)。[封存数据复算](../../maintenance/recount17.py)只需已有证据与 NumPy。推断和事后评分分开使用。
- 以上是维护版示例。后面的早期入口保留原有算法与适用范围。每组末尾的快照、原报告和证据用来解释当时结果。

## 早期与接口

前置知识包括 Python 基础。这一组讨论「输入契约、原版 ROS 和查看器怎样接」。动手时可用配置样例列出数据要求。随后读 Truck 或冲刺。

[阶段快照](https://github.com/780308/fly2twin/tree/69a38c381083ea61867e6cf852be31ff2521485a) · 原实验按其阶段环境阅读。

### 接口、图解与可执行入口

- [ROS 兼容层](../../ROS_Compatibility_layer/README.md)
- [G4 独立核心](../../ROS_Compatibility_layer/src/drone3d_reconstruction_core/src/g4_backend/README.md)
- [公共运行时](https://github.com/780308/fly2twin/blob/69a38c381083ea61867e6cf852be31ff2521485a/ROS_Compatibility_layer/src/drone3d_runtime/README.md) · 历史快照 · [现用入口](../../ROS_Compatibility_layer/src/drone3d_runtime/src/reconstruction_runtime/README.md)
- [公共运行时](../../ROS_Compatibility_layer/src/drone3d_runtime/src/reconstruction_runtime/README.md)
- [recon：离线重建](../../recon/README.md)
- [recon_core](../../recon_core/README.md)
- [网页漫游查看器](../../viewer/README.md)
- [ROS 模块边界](../../ROS_Compatibility_layer/docs/ARCHITECTURE.md)
- [机体→相机外参（body → camera_color_optical_frame）](../../ROS_Compatibility_layer/docs/CAMERA_EXTRINSIC.md)
- [ROS 环境与部署边界](../../ROS_Compatibility_layer/docs/ENVIRONMENT.md)
- [G4 算法基线与 ROS 移植规范](../../ROS_Compatibility_layer/docs/G4_BASELINE_SPEC.md)
- [3DGS 离线重建：相机位姿、初始点云与评测](../../ROS_Compatibility_layer/docs/GS_OFFLINE_RECONSTRUCTION.md)
- [长窗分组（100/120 与尾窗规则）](../../ROS_Compatibility_layer/docs/LONG_WINDOW_GROUPING.md)
- [Validated together in ROS Noetic / CPython 3.8 on the local x86_64 test host.](../../ROS_Compatibility_layer/requirements-ros-cpu.txt)
- [G4 接入现有连续会话](../../ROS_Compatibility_layer/src/drone3d_reconstruction_core/docs/G4_INTEGRATION.md)
- [NX Step 2 一键启动说明（single-NX 连续重建）](../../ROS_Compatibility_layer/src/drone3d_reconstruction_core/docs/NX_BRINGUP.md)
- [机载融合、交付包与落地全局 BA](../../ROS_Compatibility_layer/src/drone3d_reconstruction_core/docs/ONBOARD_V1.md)
- [01 origins](../../docs/pipeline/diagrams/01_origins.mmd)
- [02 runtime](../../docs/pipeline/diagrams/02_runtime.mmd)
- [03 experiments](../../docs/pipeline/diagrams/03_experiments.mmd)
- [参考实现等价验收](../../recon/docs/EQUIVALENCE.md)
- [离线重建独立仓库提取报告](../../recon/docs/EXTRACTION_REPORT.md)
- [Input and output contract](../../recon/docs/INPUTS.md)
- [Installation and resource separation](../../recon/docs/INSTALL.md)
- [激光雷达参照地图与点云误差评测](../../recon/docs/LIDAR_EVAL.md)
- [3DGS 展示与复现避坑](../../recon/docs/PITFALLS.md)
- [镜头设计、覆盖度审核与剪辑（reel）](../../recon/docs/REEL.md)
- [Policy evaluation in a reconstructed scene (recon sim)](../../recon/docs/SIM.md)
- [Observed environment, not a clean-environment compatibility guarantee.](https://github.com/780308/fly2twin/blob/69a38c381083ea61867e6cf852be31ff2521485a/requirements-lock/tested-environment.txt) · 历史快照 · [现用入口](../../recon/docs/INSTALL.md)

### 交互、影片与展示

- [demo incremental](../../assets/demo_incremental.gif) · 随关联资料打开
- [demo obstacle avoidance](../../assets/demo_obstacle_avoidance.gif) · 随关联资料打开
- [demo office roam](../../assets/demo_office_roam.gif) · 随关联资料打开
- [demo phone scene](../../assets/demo_phone_scene.gif) · 随关联资料打开
- [S20 · 补覆盖重训对照 ／ Fly2Twin](../../scripts/reproduction/coverage_presentation.html) · 随关联资料打开
- [场景重建进度页面模板](../../scripts/reproduction/presentation.html) · 随关联资料打开
- [S20 · 重建与仿真](../../scripts/reproduction/round2_review.html) · 随关联资料打开
- [空间漫游](../../viewer/index.html) · 随关联资料打开
- [walkthrough](https://github.com/780308/fly2twin/blob/e4eb956fe8785fbd0e48b12fb84f57f3e697cc4b/weekly/2026-11-29/walkthrough.mp4) · 历史快照

### 实验案例、复跑与诊断

- [Fly2Twin 重建与仿真周报 · 2026 年 11 月 29 日](../../reports/weekly/2026-11-29/README.md)
- [Fly2Twin 重建与仿真周报 · 2026 年 11 月 29 日](../../reports/2026-11-29.md) · 旧周报入口，跳转到同一目录。


## Truck 复现

前置知识包括 相机、深度的基本定义。这一组讨论「同一辆车怎样完成离线重建与独立评测」。动手时可按教程八章对照固定相机和静态网格。随后读 冲刺或阶段 II。

[阶段快照](https://github.com/780308/fly2twin/tree/f25cb8aeee06c49dd95d85be5f0450af6edb788f) · 原实验按其阶段环境阅读。

### 课程、章节与练习

- [从 251 张照片重建 Truck](../../reports/truck_refined/tutorial.md)
- [Truck 重建对比：相机、深度和采样各改变了多少](../../reports/truck_refined/historical_comparison.md)
- [Truck 重建 · 图文教程与实测对比](../../reports/truck_refined/truck-handbook.html) · 离线 HTML 合订两篇 Markdown，内嵌图像与格式导航。

### 接口、图解与可执行入口

- [Truck 精细化复现](../../reports/truck_refined/README.md)
- [Truck 输入、相机与尺度](../../reports/truck_refined/data.md)
- [Truck 深度、尺度与融合](../../reports/truck_refined/depth.md)
- [Truck 图像前端与原始视频](../../reports/truck_refined/frontend.md)
- [Truck 的激光几何评价与静态表面](../../reports/truck_refined/geometry.md)
- [历史结果与 S20 回查](../../reports/truck_refined/s20.md)

### 交互、影片与展示

- [Truck 表面查询](../../scripts/truck/web/surface.html) · 随关联资料打开

### 实验案例、复跑与诊断

- [Truck 正式外观与展示验收](../../reports/truck_refined/closure.md)
- [Truck 运行环境与接口验证](https://github.com/780308/fly2twin/blob/f25cb8aeee06c49dd95d85be5f0450af6edb788f/reports/truck_refined/environment.md) · 历史快照 · [现用入口](../../recon/docs/INSTALL.md)
- [teaching figures](../../scripts/truck/teaching_figures.py)

### 原始协议、决策与验收

- [Truck 正式实验计划](../../reports/truck_refined/experiment_plan.md)


## 冲刺

前置知识包括 Truck 入门教程中的相机与深度。这一组讨论「阶段工作流、轻量探针与数据损失」。动手时可跑第二天像素练习，按日查看相机和融合消融。随后读 阶段 II。

[阶段快照](https://github.com/780308/fly2twin/tree/5e15bd174be190fca433ca10e472faf314441cd3) · 原实验按其阶段环境阅读。

### 课程、章节与练习

- [Day 2｜Truck E01 固定视角诊断与六道练习](../../study/sprints/2026-12-01/experiments/E01_pipeline/day2_learning/README.md)
- [从同一辆卡车读懂各阶段](../../study/sprints/2026-12-01/pipeline/module_lessons.md)
- [从一张 Truck 照片到可重开的场景](../../study/sprints/2026-12-01/pipeline/pipeline_map.md)
- [Truck D 微型 Pipeline 教程](../../study/sprints/2026-12-01/pipeline_walkthrough.md)
- [七天教学验收 · 给参与者的题目](../../study/sprints/2026-12-01/teach_back.md)

### 交互、影片与展示

- [Truck D · 16 帧微型重建](../../study/sprints/2026-12-01/experiments/E01_pipeline/index.html) · 随关联资料打开

### 实验案例、复跑与诊断

- [E00 调度](../../study/sprints/2026-12-01/cluster_setup/README.md)
- [E01 单窗口微型重建运行登记](../../study/sprints/2026-12-01/experiments/E01_pipeline/README.md)
- [E03 复跑](../../study/sprints/2026-12-01/experiments/E03_frontend/README.md)
- [Day 3 复跑](../../study/sprints/2026-12-01/experiments/day3_ba/README.md)
- [Day 6 复跑](../../study/sprints/2026-12-01/experiments/day6_asset/README.md)
- [重做第 7 天的配对与来源核查](../../study/sprints/2026-12-01/experiments/day7_audit/README.md)
- [E00 集群盘点与调度验收](../../study/sprints/2026-12-01/cluster_inventory.md)
- [12 月 1 日 · 第一天日结](../../study/sprints/2026-12-01/daily_log.md)
- [12 月 1 日 · 基线与历史实验审计](../../study/sprints/2026-12-01/day1_audit.md)
- [Day 2 独立复核](../../study/sprints/2026-12-01/day2_independent_review.md)
- [计划第 2 天验收 · Truck 端到端重建](../../study/sprints/2026-12-01/day2_review.md)
- [teaching](../../study/sprints/2026-12-01/experiments/E01_pipeline/teaching.py)
- [E03 / F2 同库相机前端对照](../../study/sprints/2026-12-01/experiments/E03_frontend/frontend_study.md)
- [第三天 · 从匹配、轨迹到 BA](../../study/sprints/2026-12-01/experiments/day3_ba/frontend_study.md)
- [Day 4｜Truck 深度、窗口尺度与回访](../../study/sprints/2026-12-01/experiments/day4_depth/depth_scale_fusion_study.md)
- [Day 5｜D40 多视图融合单因素筛选](../../study/sprints/2026-12-01/experiments/day5_fusion/fusion_screening.md)
- [Day 5 · Truck D40 融合与 Gaussian 受控实验](../../study/sprints/2026-12-01/experiments/day5_gaussian/fusion_3dgs_study.md)
- [第六天 · Truck 表面、碰撞与自由空间](../../study/sprints/2026-12-01/experiments/day6_asset/simulation_asset_study.md)
- [失败、反例与恢复](../../study/sprints/2026-12-01/failure_cases.md)
- [尚待解释的三个观测](../../study/sprints/2026-12-01/observations/anomaly_ledger.md)
- [上游方法对照 · 2026-12-01](../../study/sprints/2026-12-01/observations/literature_notes.md)

### 原始协议、决策与验收

- [Fly2Twin 一周高强度复现与 Pipeline 系统学习计划](../../study/sprints/2026-12-01/PLAN.md)
- [Truck 七天复现与系统学习报告](../../study/sprints/2026-12-01/final_report.md)
- [第 3–7 天独立复核](../../study/sprints/2026-12-01/independent_review_days3_7.md)
- [下一阶段可选实验 · 2–4 周](../../study/sprints/2026-12-01/next_steps.md)


## 阶段 II

前置知识包括 冲刺相机与融合。这一组讨论「沿 M0–M8 定位相机、训练、米制表面和工程接口」。动手时可从 M2 故障快照或 M7 Windsor 复跑选择一个。随后读 阶段 III。

[阶段快照](https://github.com/780308/fly2twin/tree/e33edc6921458e6222caee089e877d0b75a8b4c5) · 原实验按其阶段环境阅读。

### 课程、章节与练习

- [用本轮数据理解 Fly2Twin](../../study/phase2/2026-12-01/teaching/README.md)

### 交互、影片与展示

- [Truck · 窗口融合点云](../../study/phase2/2026-12-01/M3_depth_scale/roam.html) · 随关联资料打开

### 实验案例、复跑与诊断

- [可重读快照](../../study/phase2/2026-12-01/M2_glomap/stage_snapshots/README.md)
- [复跑 Windsor 全链](../../study/phase2/2026-12-01/M7_raw_video/reproduce.md)
- [M0 默认融合兼容性与 Truck D 数据身份审计](../../study/phase2/2026-12-01/M0_compatibility/M0_compatibility_audit.md)
- [M0 默认兼容性审计](../../study/phase2/2026-12-01/M0_compatibility_audit.md)
- [M1 网络首测](../../study/phase2/2026-12-01/M1_cluster/checkpoint.md)
- [M2 · Truck 三条异常边的故障定位](../../study/phase2/2026-12-01/M2_glomap/failure_localization.md)
- [完整 220 图的窗口、尺度与回访](../../study/phase2/2026-12-01/M3_depth_scale/M3_window_scale_revisit.md)
- [M3 W1 全量尺度消融的固定激光首审](../../study/phase2/2026-12-01/M3_depth_scale/W1_geometry.md)
- [M4 Truck D 全量 Gaussian 消融](../../study/phase2/2026-12-01/M4_gaussian/M4_fullscale_gaussian_validation.md)
- [M5 · Truck 网格评价的采样收敛与排名置信度](../../study/phase2/2026-12-01/M5_mesh/M5_mesh_metric_convergence.md)
- [M6 米制导航与视觉资产验收](../../study/phase2/2026-12-01/M6_navigation/M6_metric_navigation_scene.md)
- [M6 · TUM fr1_room 学习型深度、共享尺度与回访](../../study/phase2/2026-12-01/M6_navigation/learned_depth/M6_tum_learned_depth.md)
- [米制场景盘点首测](../../study/phase2/2026-12-01/M6_navigation/scene_selection.md)
- [TUM Freiburg1 Room 真实办公室米制验证](../../study/phase2/2026-12-01/M6_navigation/tum_metric_scene.md)
- [M7 · Windsor silo 从原始视频重建](../../study/phase2/2026-12-01/M7_raw_video/M7_raw_video_full_pipeline.md)
- [ROS Noetic 构建与 S20 真实窗口回放](../../study/phase2/2026-12-01/M8_ros/M8_online_offline_architecture.md)
- [失败、反例与恢复记录](../../study/phase2/2026-12-01/observations/anomaly_ledger.md)

### 原始协议、决策与验收

- [Phase II 首个审查点](../../study/phase2/2026-12-01/PHASE2_EXECUTION_LOG.md)
- [Fly2Twin Phase II 实验报告](../../study/phase2/2026-12-01/final_report.md)
- [Fly2Twin 第二阶段独立复核](../../study/phase2/2026-12-01/independent_review.md)
- [M3、M5、M8 独立复核](../../study/phase2/2026-12-01/independent_review_full.md)
- [Fly2Twin 第二阶段：深度实验、三机并行与仿真闭环](../../study/phase2/2026-12-01/plan2.md)


## 阶段 III

前置知识包括 帧表、标定与位姿方向。这一组讨论「什么时候能够把 S20 影像、轨迹和 LiDAR 放一起」。动手时可复查帧时钟、插值和独立窗格。随后读 阶段 IV。

[阶段快照](https://github.com/780308/fly2twin/tree/f6e0a459dc2c73344239a21c9e6f29b21f0f1f40) · 原实验按其阶段环境阅读。

### 课程、章节与练习

- [用户复述记录](../../study/phase3/2026-12-05/teaching/teach_back_status.md)

### 实验案例、复跑与诊断

- [P3 实验入口](../../study/phase3/2026-12-05/GLOMAP_cycle/README.md)
- [独立复核回执与复跑](../../study/phase3/2026-12-05/review/README.md)
- [S20 证据索引与复跑](../../study/phase3/2026-12-05/S20_calibration/reproduce.md)
- [P4 高预算网格评价复跑](../../study/phase3/2026-12-05/optional_M5_or_TUM/reproduce.md)
- [Truck GLOMAP 短环一致性](../../study/phase3/2026-12-05/GLOMAP_cycle/conclusion.md)
- [多服务器准入](../../study/phase3/2026-12-05/M1_cluster/network_decision.md)
- [Windows 侧准入条件](../../study/phase3/2026-12-05/M1_cluster/reverse_tunnel.md)
- [S20 九楼时钟与坐标审计](../../study/phase3/2026-12-05/S20_calibration/clock_and_frame_audit.md)
- [S20 九楼插值、手眼和留出验收](../../study/phase3/2026-12-05/S20_calibration/interpolation_comparison.md)
- [S20 九楼最小补采与放行](../../study/phase3/2026-12-05/S20_calibration/recapture_protocol.md)
- [Windsor 后端对照](../../study/phase3/2026-12-05/Windsor_selection/backend_comparison.md)
- [Windsor 关键帧 A/B 相机筛查](../../study/phase3/2026-12-05/Windsor_selection/camera_comparison.md)
- [Windsor P2 关键帧前端](../../study/phase3/2026-12-05/Windsor_selection/method.md)
- [Truck 网格在 8M 与 16M 面积采样下的收敛与排名](../../study/phase3/2026-12-05/optional_M5_or_TUM/M5_high_budget_convergence.md)
- [P4 预决策 · Truck 网格面积采样扩展](../../study/phase3/2026-12-05/optional_M5_or_TUM/predecision.md)

### 原始协议、决策与验收

- [Phase III 执行记录](../../study/phase3/2026-12-05/PHASE3_EXECUTION_LOG.md)
- [Phase III 阶段决策签收](../../study/phase3/2026-12-05/decision_notes.md)
- [Phase III 实验决策协议](../../study/phase3/2026-12-05/decision_protocol.md)
- [Fly2Twin Phase III 实验报告](../../study/phase3/2026-12-05/final_report.md)
- [Phase III 独立复核](../../study/phase3/2026-12-05/independent_review.md)
- [Fly2Twin 最新进展审查与 Phase III Codex 执行 Prompt](../../study/phase3/2026-12-05/plan3.md)


## 阶段 IV

前置知识包括 固定相机与训练划分。这一组讨论「图像分辨率、不同深度覆盖和 Gaussian 监督各改变什么」。动手时可用三道复述题解释一个区域误差。随后读 阶段 V。

[阶段快照](https://github.com/780308/fly2twin/tree/4466a0255ed2ba3484ced01814605ab62a5d8757) · 原实验按其阶段环境阅读。

### 课程、章节与练习

- [深度监督、Gaussian 优化与资产验证](../../study/phase4/2026-12-08/teaching/module_depth_supervision.md)
- [S20 outdoor1 · 从一份深度到一个 Gaussian](../../study/phase4/2026-12-08/teaching/module_s20.md)
- [Windsor · 从视频像素到可漫游 Gaussian](../../study/phase4/2026-12-08/teaching/module_windsor.md)
- [三道现场复述题](../../study/phase4/2026-12-08/teaching/teach_back.md)
- [trace pixel](../../study/phase4/2026-12-08/teaching/trace_pixel.py)

### 交互、影片与展示

- [Windsor silo · Phase IV](../../study/phase4/2026-12-08/W_windsor/W3_final_assets/index.html) · 随关联资料打开

### 实验案例、复跑与诊断

- [W1 · 固定 512×288 延长 Gaussian 优化](../../study/phase4/2026-12-08/W_windsor/W1_training_steps/README.md)
- [W2 · 同步数的 512×288 与 1024×576](../../study/phase4/2026-12-08/W_windsor/W2_resolution/README.md)
- [Windsor 完整展示资产与独立重开](../../study/phase4/2026-12-08/W_windsor/W3_final_assets/README.md)
- [outdoor1 复跑](../../study/phase4/2026-12-08/S_s20/reproduce.md)
- [可训练的近表面冲突权重 · R2/R3](../../study/phase4/2026-12-08/R_research/adaptive_depth_supervision.md)
- [可训练的近表面冲突权重 · R2/R3](../../study/phase4/2026-12-08/R_research/g3_frozen_design.md)
- [文献与创新性评估 · R4](../../study/phase4/2026-12-08/R_research/literature_review.md)
- [Truck D 深度监督区域误差 · R1](../../study/phase4/2026-12-08/R_research/regional_error_analysis.md)
- [Truck 深度监督的研究候选](../../study/phase4/2026-12-08/R_research/research_candidates.md)
- [S20 outdoor1 · 固定 80 张 RGB 的 55/80 深度覆盖消融](../../study/phase4/2026-12-08/S_s20/depth_55_80_ablation.md)
- [S1 · outdoor1 输入和教师身份](../../study/phase4/2026-12-08/S_s20/input_identity.md)
- [trace pixel](../../study/phase4/2026-12-08/S_s20/trace_pixel.py)
- [W0 · Windsor 画质缺陷定位](../../study/phase4/2026-12-08/W_windsor/W0_quality_diagnosis.md)

### 原始协议、决策与验收

- [Phase IV 执行记录](../../study/phase4/2026-12-08/PHASE4_EXECUTION_LOG.md)
- [历史基线与输入身份](../../study/phase4/2026-12-08/baseline_audit.md)
- [Phase IV 决策协议 · 2026-12-08](../../study/phase4/2026-12-08/decision_protocol.md)
- [Fly2Twin Phase IV 实验报告](../../study/phase4/2026-12-08/final_report.md)
- [Fly2Twin Phase IV 独立复核 · 2026-12-08](../../study/phase4/2026-12-08/independent_review.md)
- [Phase IV 科学签收](../../study/phase4/2026-12-08/scientific_signoff.md)
- [Fly2Twin Phase IV：高质量数字孪生资产优化与深度监督机制研究](../../study/phase4/2026-12-08/task.md)


## 阶段 V

前置知识包括 采集、相机和场景单位。这一组讨论「完整十课以及从地图到巡航的首组实验」。动手时可按课程做 A、B、C 三项探针。随后读 阶段 VI。

[阶段快照](https://github.com/780308/fly2twin/tree/1f532573a5f9e715f11f3945fc2ce9579604dee4) · 原实验按其阶段环境阅读。

### 课程、章节与练习

- [Fly2Twin Phase V · Pipeline 课程](../../study/phase5/2026-12-08/P3_teaching/curriculum.md)
- [实践 A · Pixel → Gaussian](../../study/phase5/2026-12-08/P3_teaching/hands_on/A_pixel_to_gaussian.md)
- [实践 B · 机器人巡航判断](../../study/phase5/2026-12-08/P3_teaching/hands_on/B_patrol.md)
- [实践 C · 在外观和几何指标分歧时选择资产](../../study/phase5/2026-12-08/P3_teaching/hands_on/C_metrics.md)
- [probe](../../study/phase5/2026-12-08/P3_teaching/hands_on/probe.py)
- [Phase V 学习评分台](../../study/phase5/2026-12-08/P3_teaching/learning_dashboard.md)
- [01 原始数据、视频时间戳、曝光和关键帧](../../study/phase5/2026-12-08/P3_teaching/modules/01_capture.md)
- [02 相机内参、SfM、增量式与全局式、BA](../../study/phase5/2026-12-08/P3_teaching/modules/02_camera.md)
- [03 VGGT 深度、camera-z 与置信度](../../study/phase5/2026-12-08/P3_teaching/modules/03_depth.md)
- [04 窗口尺度、共享帧、Revisit 与 Sim(3)](../../study/phase5/2026-12-08/P3_teaching/modules/04_scale.md)
- [05 多视图一致性和点云融合](../../study/phase5/2026-12-08/P3_teaching/modules/05_fusion.md)
- [06 Gaussian 初始化、SH、Densification 和 Pruning](../../study/phase5/2026-12-08/P3_teaching/modules/06_gaussian.md)
- [07 Photometric Loss、Depth Loss 与 3DGS 优化](../../study/phase5/2026-12-08/P3_teaching/modules/07_optimization.md)
- [08 PSNR、SSIM、LPIPS 与激光几何评价](../../study/phase5/2026-12-08/P3_teaching/modules/08_metrics.md)
- [09 Mesh、Collision、Occupancy、Free 与 Unknown](../../study/phase5/2026-12-08/P3_teaching/modules/09_collision.md)
- [10 机器人坐标、Footprint、规划和巡航](../../study/phase5/2026-12-08/P3_teaching/modules/10_patrol.md)
- [模块验收题](../../study/phase5/2026-12-08/P3_teaching/quizzes/questions.md)
- [Phase V · 三段复述](../../study/phase5/2026-12-08/P3_teaching/teach_back.md)
- [Phase V 教学包技术核验](../../study/phase5/2026-12-08/P3_teaching/verification.md)

### 交互、影片与展示

- [S20 九楼巡检回放](../../study/phase5/2026-12-08/P0_robot_patrol/viewer.html) · 随关联资料打开
- [S20 outdoor1 · RGB 观察覆盖](../../study/phase5/2026-12-08/P1_s20_rgb_coverage/index.html) · 随关联资料打开
- [Windsor 筒仓 · Fly2Twin](../../study/phase5/2026-12-08/P2_windsor_showcase/index.html) · 随关联资料打开

### 实验案例、复跑与诊断

- [S20 九楼机器狗巡检](../../study/phase5/2026-12-08/P0_robot_patrol/README.md)
- [失败测试和改道正控](../../study/phase5/2026-12-08/P0_robot_patrol/failure_tests/README.md)
- [地图与碰撞面](../../study/phase5/2026-12-08/P0_robot_patrol/map_and_collision/README.md)
- [导航配置](../../study/phase5/2026-12-08/P0_robot_patrol/navigation/README.md)
- [巡检路线与真实回读指标](../../study/phase5/2026-12-08/P0_robot_patrol/patrol_routes/README.md)
- [仿真执行与读回](../../study/phase5/2026-12-08/P0_robot_patrol/sim/README.md)
- [P0 复现](../../study/phase5/2026-12-08/P0_robot_patrol/reproduce.md)
- [P1 · 复跑与打开产物](../../study/phase5/2026-12-08/P1_s20_rgb_coverage/reproduce.md)
- [机器人资产与仿真工具审计](../../study/phase5/2026-12-08/P0_robot_patrol/robot_asset_audit.md)
- [S20 九楼场景坐标审计](../../study/phase5/2026-12-08/P0_robot_patrol/scene_coordinate_audit.md)
- [P1 · S20 outdoor1 RGB 观测密度冻结协议](../../study/phase5/2026-12-08/P1_s20_rgb_coverage/experiment_design.md)
- [P1 · 原始观测、冻结相机与 PGSR 先验](../../study/phase5/2026-12-08/P1_s20_rgb_coverage/input_identity.md)
- [P1 · outdoor1 增加四张停车区 RGB 后的结果](../../study/phase5/2026-12-08/P1_s20_rgb_coverage/results.md)
- [无登录浏览器验收](../../study/phase5/2026-12-08/P2_windsor_showcase/browser_validation.md)
- [Windsor 公共部署审计](../../study/phase5/2026-12-08/P2_windsor_showcase/deployment_audit.md)
- [导师访问入口](../../study/phase5/2026-12-08/P2_windsor_showcase/public_links.md)

### 原始协议、决策与验收

- [Phase V 执行记录（上海时间，2026-12-08）](../../study/phase5/2026-12-08/PHASE5_EXECUTION_LOG.md)
- [基线和历史成果核对](../../study/phase5/2026-12-08/baseline_audit.md)
- [Phase V 冻结判据](../../study/phase5/2026-12-08/decision_protocol.md)
- [Fly2Twin Phase V 实验报告](../../study/phase5/2026-12-08/final_report.md)
- [Phase V 独立技术复核](../../study/phase5/2026-12-08/independent_review.md)
- [科学签收](../../study/phase5/2026-12-08/scientific_signoff.md)
- [Fly2Twin Phase V：数据覆盖优化、机器狗巡航仿真场景与 Pipeline 教学验收](../../study/phase5/2026-12-08/task.md)


## 阶段 VI

前置知识包括 Phase V 的像素、地图和评价课。这一组讨论「对一条射线、一个像素和两套资产做原始证据核对」。动手时可执行源码地图对应的三项练习。随后读 阶段 VII。

[阶段快照](https://github.com/780308/fly2twin/tree/ebbc9cd524a10d85070cad6299d89f02420e1c75) · 原实验按其阶段环境阅读。

### 课程、章节与练习

- [Fly2Twin 从原始观测走到三维资产和机器人巡航](../../study/phase6/2026-12-08/P4_teaching/FLY2TWIN_PIPELINE_MASTER_TUTORIAL.md)
- [audit outdoor1](../../scripts/phase6/teaching/audit_outdoor1.py)
- [trace pixel source](../../scripts/phase6/teaching/trace_pixel_source.py)
- [trace ray](../../scripts/phase6/teaching/trace_ray.py)
- [trace ray plan](../../scripts/phase6/teaching/trace_ray_plan.py)
- [从原始文件到下游契约](../../study/phase6/2026-12-08/P4_teaching/data_contracts.md)
- [实践 A · RGB 像素到 Gaussian](../../study/phase6/2026-12-08/P4_teaching/hands_on/A_pixel_to_gaussian.md)
- [实践 B · 一条真实 LiDAR 射线怎样影响巡航](../../study/phase6/2026-12-08/P4_teaching/hands_on/B_lidar_to_patrol.md)
- [实践 C · 渲染外观与几何指标如何共同决定用途](../../study/phase6/2026-12-08/P4_teaching/hands_on/C_metrics_and_geometry.md)
- [Fly2Twin 学习进度](../../study/phase6/2026-12-08/P4_teaching/learning_dashboard.md)
- [pipeline overview](../../study/phase6/2026-12-08/P4_teaching/pipeline_overview.mmd)
- [robot navigation dataflow](../../study/phase6/2026-12-08/P4_teaching/robot_navigation_dataflow.mmd)
- [源码如何接起来](../../study/phase6/2026-12-08/P4_teaching/source_code_map.md)
- [visual reconstruction dataflow](../../study/phase6/2026-12-08/P4_teaching/visual_reconstruction_dataflow.mmd)

### 交互、影片与展示

- [Fly2Twin · 物理轨迹回放](../../scripts/phase6/scenes/viewer.html) · 随关联资料打开

### 实验案例、复跑与诊断

- [s20 复现](../../study/phase6/2026-12-08/P1_s20_floor9/reproduce.md)
- [tum 复现](../../study/phase6/2026-12-08/P2_tum_public/reproduce.md)
- [查看、重建与核验](../../study/phase6/2026-12-08/reproduce.md)
- [平地动力学基线](../../study/phase6/2026-12-08/P0_robot_model/dynamics_baseline.md)
- [动态底盘来源与物理参数](../../study/phase6/2026-12-08/P0_robot_model/license_and_source.md)
- [机器人模型选择](../../study/phase6/2026-12-08/P0_robot_model/model_selection.md)
- [S20 九楼实测地面与运行边界](../../study/phase6/2026-12-08/P1_s20_floor9/scene_audit.md)
- [TUM Freiburg1 Room 的局部米制验证](../../study/phase6/2026-12-08/P2_tum_public/scene_audit.md)
- [outdoor1 传感器、时钟与标定](../../study/phase6/2026-12-08/P3_outdoor1_readiness/outdoor1_calibration_status.md)
- [S20 outdoor1 米制导航就绪性](../../study/phase6/2026-12-08/P3_outdoor1_readiness/outdoor1_metric_readiness.md)
- [outdoor1 最小补采协议](../../study/phase6/2026-12-08/P3_outdoor1_readiness/outdoor1_recapture_protocol.md)
- [同一底盘在两种实测地图上的表现](../../study/phase6/2026-12-08/cross_scene_comparison.md)

### 原始协议、决策与验收

- [2026-12-08 执行记录（上海时间）](../../study/phase6/2026-12-08/PHASE6_EXECUTION_LOG.md)
- [输入、分支与机器审计](../../study/phase6/2026-12-08/baseline_audit.md)
- [Phase VI 冻结条件](../../study/phase6/2026-12-08/decision_protocol.md)
- [Fly2Twin Phase VI 实验报告](../../study/phase6/2026-12-08/final_report.md)
- [Phase VI 独立复核](../../study/phase6/2026-12-08/independent_review.md)
- [Phase VI 科学签收](../../study/phase6/2026-12-08/scientific_signoff.md)
- [Fly2Twin Phase VI](../../study/phase6/2026-12-08/task.md)


## 阶段 VII

前置知识包括 米制地图、碰撞和刚体。这一组讨论「如何在 Isaac Sim 重开 S20 九楼和真实执行轮驱」。动手时可先查坐标与复跑，再比较同进程多机位影片。随后读 阶段 VIII。

[阶段快照](https://github.com/780308/fly2twin/tree/87b720e28e2235173c60ae16ddd4fa3941ab6f54) · 原实验按其阶段环境阅读。

### 课程、章节与练习

- [从 S20 九楼的一块地面到机器人的第一段直行](../../study/phase7/2026-12-10/teaching/ISAACSIM_SCENE_TO_ROBOT_TUTORIAL.md)

### 实验案例、复跑与诊断

- [独立启动 S20 巡航](../../study/phase7/2026-12-10/P1_robot_patrol/reproduce.md)
- [从同一 Isaac Sim 进程录制真正的巡航](../../study/phase7/2026-12-10/P2_video/reproduce.md)
- [复跑 TUM Freiburg1 Room 的两个局部用例](../../study/phase7/2026-12-10/P3_tum_optional/reproduce.md)
- [九楼地图与底盘坐标](../../study/phase7/2026-12-10/P0_s20_scene/coordinates.md)
- [S20 九楼三维场景审计](../../study/phase7/2026-12-10/P0_s20_scene/scene_audit.md)
- [P0 · 打开九楼场景与复验](../../study/phase7/2026-12-10/P0_s20_scene/scene_validation.md)
- [S20 九楼巡航独立复核](../../study/phase7/2026-12-10/P1_robot_patrol/independent_audit.md)
- [在 TurboVNC 中实时运行 S20 巡航](../../study/phase7/2026-12-10/P1_robot_patrol/live_view.md)
- [S20 九楼巡航视频独立复核](../../study/phase7/2026-12-10/P2_video/independent_visual_review.md)
- [TUM Freiburg1 Room 局部巡航与独立重开](../../study/phase7/2026-12-10/P3_tum_optional/scene_audit.md)

### 原始协议、决策与验收

- [Phase VII 执行记录 · S20 三维场景与轮式巡航](../../study/phase7/2026-12-10/PHASE7_EXECUTION_LOG.md)
- [Phase VII · S20 九楼输入与环境](../../study/phase7/2026-12-10/baseline_audit.md)
- [S20 九楼 · Isaac Sim 三维动力学巡航](../../study/phase7/2026-12-10/final_report.md)
- [P0 独立复核](../../study/phase7/2026-12-10/independent_review.md)


## 阶段 VIII

前置知识包括 Isaac 坐标和轮约束。这一组讨论「TUM 重建与导航地图怎样配准和重开」。动手时可先核对独立验收，再复跑四圈场景。随后读 阶段 IX。

[阶段快照](https://github.com/780308/fly2twin/tree/2be342d9a6422910815f97c75352b26640d04d73) · 原实验按其阶段环境阅读。

### 实验案例、复跑与诊断

- [重开场景与复现巡航](../../study/phase8/reproduce.md)
- [Freiburg1 Room 真实重建场景轮式机器人巡航](../../study/phase8/experiment_report.md)
- [Burger 视觉资产与刚体装配](../../study/phase8/robot_asset_report.md)
- [真实重建房间与米制碰撞配准](../../study/phase8/scene_alignment_report.md)

### 原始协议、决策与验收

- [Phase VIII 独立复核](../../study/phase8/independent_review.md)


## 阶段 IX

前置知识包括 重建与真实仿真日志。这一组讨论「TUM 高斯、导航远程、S20 标定及尺度的不同口径」。动手时可四个 P 子目录先各读结论，再看补验。随后读 阶段 X。

[阶段快照](https://github.com/780308/fly2twin/tree/32ac9c1d00e38e29b34181b1b08841bde21ad731) · 原实验按其阶段环境阅读。

### 交互、影片与展示

- [Fly2Twin 第九阶段 · 重建与动态巡航](../../scripts/phase9/delivery/completion.html) · 随关联资料打开
- [Fly2Twin · 第九阶段实验](../../scripts/phase9/delivery/index.html) · 随关联资料打开
- [九楼双目与 LiDAR 几何核验](../../scripts/phase9/metric_supplement/floor9_gallery.html) · 随关联资料打开
- [TUM Freiburg1 Room · T3 固定机位对照](../../scripts/phase9/t3/gallery.html) · 随关联资料打开
- [TUM Freiburg1 Room · 固定视角对照](../../study/phase9/2026-12-11/P0_tum_3dgs/visual_comparison/index.html) · 随关联资料打开
- [TUM Freiburg1 Room · T3 固定机位对照](../../study/phase9/2026-12-11/supplement/t3/gallery/index.html) · 随关联资料打开
- [t3 progress](../../study/phase9/2026-12-11/supplement/t3/gallery/t3_progress.mp4) · 随关联资料打开

### 实验案例、复跑与诊断

- [第九阶段独立复核](../../study/phase9/2026-12-11/supplement/review/README.md)
- [TUM 3DGS 复现与打开方式](../../study/phase9/2026-12-11/P0_tum_3dgs/reproduce.md)
- [工程通行图和配对结果复跑](../../study/phase9/2026-12-11/P1_tum_long_patrol/engineering/reproduce.md)
- [Phase IX 导航复现](../../study/phase9/2026-12-11/P1_tum_long_patrol/reproduce.md)
- [P2 复跑、源文件与产物](../../study/phase9/2026-12-11/P2_s20_calibration/reproduce.md)
- [复现](../../study/phase9/2026-12-11/P3_outdoor1_metric/reproduce.md)
- [九楼 CPU 复跑](../../study/phase9/2026-12-11/supplement/floor9/reproduce.md)
- [工程路线运动复跑](../../study/phase9/2026-12-11/supplement/motion/reproduce.md)
- [Outdoor1 补验复跑](../../study/phase9/2026-12-11/supplement/outdoor/reproduce.md)
- [T3 复现和重开](../../study/phase9/2026-12-11/supplement/t3/reproduce.md)
- [本地观看与资产来源](../../scripts/phase9/delivery/sources.md)
- [T0、T1 和 T2 实验设计](../../study/phase9/2026-12-11/P0_tum_3dgs/experiment_design.md)
- [TUM 视觉重建方法](../../study/phase9/2026-12-11/P0_tum_3dgs/literature_notes.md)
- [P0 · TUM 视觉重建验收](../../study/phase9/2026-12-11/P0_tum_3dgs/results.md)
- [TUM Gaussian 视觉层与 TurtleBot3 动力学](../../study/phase9/2026-12-11/P0_tum_3dgs/robot_integration.md)
- [TUM Freiburg1 Room 的现有工作流](../../study/phase9/2026-12-11/P0_tum_3dgs/workflow_audit.md)
- [工程通行图与配对巡检验收](../../study/phase9/2026-12-11/P1_tum_long_patrol/engineering/gate.md)
- [Freiburg1 Room 工程通行图与 T0/T2 配对实跑](../../study/phase9/2026-12-11/P1_tum_long_patrol/engineering/results.md)
- [TUM 全场观测与原 126 格来源](../../study/phase9/2026-12-11/P1_tum_long_patrol/full_scene_map_audit.md)
- [连续路线与 PhysX 执行](../../study/phase9/2026-12-11/P1_tum_long_patrol/route_design.md)
- [P1 运行环境与登记约定](../../study/phase9/2026-12-11/P1_tum_long_patrol/run_environment.md)
- [P2 · S20 九楼 RGB–LiDAR 配准](../../study/phase9/2026-12-11/P2_s20_calibration/calibration_conclusion.md)
- [九楼 Camera–LiDAR 标定文献与实验选择](../../study/phase9/2026-12-11/P2_s20_calibration/literature_comparison.md)
- [九楼时间戳和坐标核对](../../study/phase9/2026-12-11/P2_s20_calibration/timestamp_audit.md)
- [重力、地面与占据](../../study/phase9/2026-12-11/P3_outdoor1_metric/gravity_ground_report.md)
- [outdoor1 的尺度测量](../../study/phase9/2026-12-11/P3_outdoor1_metric/metric_scale_report.md)
- [outdoor1 的导航判定](../../study/phase9/2026-12-11/P3_outdoor1_metric/navigation_readiness.md)
- [同次采集的尺度来源](../../study/phase9/2026-12-11/P3_outdoor1_metric/scale_source_audit.md)
- [第八阶段到第九阶段的可比变化](../../study/phase9/2026-12-11/cross_stage_comparison.md)
- [Phase IX 续作科学验收](../../study/phase9/2026-12-11/supplement/decision/acceptance.md)
- [九楼左右目–LiDAR 米制对照](../../study/phase9/2026-12-11/supplement/floor9/results.md)
- [TUM 工程路线上的 T3 运动与画面](../../study/phase9/2026-12-11/supplement/motion/results.md)
- [Outdoor1 桥接与米制补验](../../study/phase9/2026-12-11/supplement/outdoor/metric_scale_report.md)
- [Outdoor1 导航验收](../../study/phase9/2026-12-11/supplement/outdoor/navigation_readiness.md)
- [TUM Freiburg1 Room · T3 固定机位复核](../../study/phase9/2026-12-11/supplement/t3/results.md)

### 原始协议、决策与验收

- [King’s Hall 原生巡航与逐帧验收](../../study/phase9/2026-12-11/P1_tum_long_patrol/recording_status.md)
- [第九阶段运行记录 · 2026-12-11](../../study/phase9/2026-12-11/PHASE9_EXECUTION_LOG.md)
- [起点核验](../../study/phase9/2026-12-11/baseline_audit.md)
- [Fly2Twin 第九阶段交付与逐项验收](../../study/phase9/2026-12-11/final_report.md)
- [Fly2Twin 第九阶段实验报告](../../study/phase9/2026-12-11/first_pass_report.md)
- [第九阶段独立复核](../../study/phase9/2026-12-11/independent_review.md)
- [第九阶段科学签署](../../study/phase9/2026-12-11/scientific_signoff.md)
- [九楼 CAL_DEV 左右目米制对照协议](../../study/phase9/2026-12-11/supplement/floor9/protocol.md)
- [outdoor1 CPU 补验协议](../../study/phase9/2026-12-11/supplement/outdoor/protocol.md)


## 阶段 X

前置知识包括 TUM 资产和高斯评估。这一组讨论「如何设训练预算、比较同起点模型、传到原生影片」。动手时可从评分协议到影片复跑。随后读 阶段 XI。

[阶段快照](https://github.com/780308/fly2twin/tree/82b6dcb19218682f646354706a77020aa35ca80d) · 原实验按其阶段环境阅读。

### 交互、影片与展示

- [Fly2Twin · Freiburg1 Room](../../scripts/phase10/delivery/index.html) · 随关联资料打开

### 实验案例、复跑与诊断

- [在 RTX PRO 6000 上复现](../../scripts/phase10/reproduce/README.md)
- [Phase X Freiburg1 Room training](../../scripts/phase10/training/README.md)
- [Fly2Twin 第十阶段 · Freiburg1 Room 的高斯优化与原生轮驱影片](../../study/phase10/README.md)
- [TUM 原生电影复跑](../../scripts/phase10/film/reproduce.md)

### 原始协议、决策与验收

- [Phase X 输入与运动证据复核](../../scripts/phase10/audit/PROTOCOL.md)


## 阶段 XI

前置知识包括 同机位比较与几何评分。这一组讨论「外观诊断、视觉与碰撞分层和可比影片」。动手时可比较诊断和独立影片审查。随后读 阶段 XII。

[阶段快照](https://github.com/780308/fly2twin/tree/90dca6b0c90a36a6b319d96b71cdd58b6d258c01) · 原实验按其阶段环境阅读。

### 接口、图解与可执行入口

- [从 TUM 实测观测到 Isaac 原生轮驱影片](../../docs/pipeline/phase11_pipeline.md)

### 交互、影片与展示

- [Freiburg1 Room 机器人巡检 · Fly2Twin](../../scripts/phase11/index.html) · 随关联资料打开
- [RGB C-color 原生影片独立复核](../../study/phase11/film_review.md)

### 实验案例、复跑与诊断

- [Fly2Twin · TUM 房间重建与机器人巡检](../../study/phase11/README.md)
- [Phase XI 复现与交付](../../study/phase11/reproduce.md)
- [TUM 外观传递诊断](../../study/phase11/diagnostics.md)
- [Phase XI 完整高斯质量](../../study/phase11/model.md)
- [完整模型与候选选择的独立复核](../../study/phase11/pipeline_model_review.md)
- [从完整高斯到轮驱影片](../../study/phase11/results.md)

### 原始协议、决策与验收

- [Phase XI 独立复核](../../study/phase11/independent_review.md)
- [Phase XI 实验协议](../../study/phase11/protocol.md)


## 阶段 XII

前置知识包括 RGB-D 标定和 Isaac 场景。这一组讨论「把实测数据变成可转移的交付和可恢复阶段」。动手时可先开影片，再核对冷复跑与一次输入转换。随后读 阶段 XIII。

[阶段快照](https://github.com/780308/fly2twin/tree/55a545b54e3a56cea9b88915226819f26c8ac7fc) · 原实验按其阶段环境阅读。

### 接口、图解与可执行入口

- [04 phase12 runtime](../../docs/pipeline/diagrams/04_phase12_runtime.mmd)
- [从原始观测到可重开的机器人场景](../../docs/pipeline/phase12_pipeline.md)

### 交互、影片与展示

- [冻结工程版的空目录实跑](../../study/phase12/replay/README.md)
- [Freiburg1 Room · Fly2Twin 实测重建](../../scripts/phase12/index.html) · [在线发布版](https://780308.github.io/fly2twin/showcase/phase12/)
- [两段实走的影片复核](../../study/phase12/film_review.md)

### 实验案例、复跑与诊断

- [Phase XII · 从 TUM 原始数据到 Isaac Sim 轮驱](../../study/phase12/README.md)
- [从原始 Freiburg1 Room 数据生成机器人场景](../../study/phase12/reproduce.md)
- [Fly2Twin · Freiburg1 Room 离线场景](../../scripts/phase12/offline.md)
- [一次转换比较](../../study/phase12/appearance.md)
- [验收记录和数值边界](../../study/phase12/audit_notes.md)
- [工程验收与实测成本](../../study/phase12/engineering.md)

### 原始协议、决策与验收

- [Phase XII 独立复核](../../study/phase12/independent_review.md)
- [Phase XII 运行计划与判据](../../study/phase12/protocol.md)


## 阶段 XIII

前置知识包括 RGB-D 与碰撞层。这一组讨论「不同表示是否支持同一帧、同一路线和检索」。动手时可按六章练习顺序，离线回放与原始证据交叉看。随后读 阶段 XIV。

[阶段快照](https://github.com/780308/fly2twin/tree/96253e19e67e546b28a339267404cdf42cbaf54a) · 原实验按其阶段环境阅读。

### 课程、章节与练习

- [从一束光线学会检查 Real2Sim](../../study/phase13/learn/README.md)
- [01　看得见地板，为什么还不能下达前进指令？](../../study/phase13/learn/01_pipeline.md)
- [02　原相机的 2.491 米，为什么到车上变成了 3.725 米？](../../study/phase13/learn/02_coordinates.md)
- [03　把轮驱状态变成 VR-Robo 机载 RGB](../../study/phase13/learn/03_vr_robo.md)
- [04 · Habitat-GS 的画面、碰撞与通行](../../study/phase13/learn/04_habitat_gs.md)
- [05　看懂分母，再决定能不能走](../../study/phase13/learn/05_evaluation.md)
- [06　直走时圆形足迹被挡，为什么仍有路可走](../../study/phase13/learn/06_case_study.md)

### 接口、图解与可执行入口

- [Phase XIII · 从标定 RGB-D 到可检验的导航资产](../../docs/pipeline/phase13_pipeline.md)

### 交互、影片与展示

- [离线查看页](../../study/phase13/replay/README.md)
- [fr1 onboard](../../study/phase13/media/fr1_onboard.mp4) · 随关联资料打开
- [Fly2Twin · 三间房的实测记录](../../study/phase13/replay/index.html) · 随关联资料打开

### 实验案例、复跑与诊断

- [Phase XIII　从室内 RGB-D 到能看、能走、能复核的仿真场景](../../study/phase13/README.md)
- [静态短段通行验证](../../study/phase13/physical/README.md)
- [让实拍照片在合成图库里找位置](../../study/phase13/visual/README.md)
- [Phase XIII　VR-Robo 运行账](../../study/phase13/vr/README.md)
- [Habitat-GS 复查](../../study/phase13/habitat/REPRODUCE.md)
- [复跑手册](../../study/phase13/reproduce.md)
- [lesson](../../scripts/phase13/lesson.py)
- [服务器产物、取回和校验](../../study/phase13/artifacts.md)
- [从原始 RGB-D 重开到具体的一帧](../../study/phase13/engineering.md)
- [外部项目实际改变了什么](../../study/phase13/external.md)
- [接线后正式运行登记](../../study/phase13/formal.md)
- [Freiburg3 事后核查 · Habitat-GS 低障碍分歧](../../study/phase13/habitat/diagnostic.md)
- [D 路径后置准入](../../study/phase13/physical/admission.md)
- [D 后置准入双遍复测](../../study/phase13/physical/admission_replay.md)
- [自动短路线实走的补充检验](../../study/phase13/physical/exploration.md)
- [FR3 实载机器人有向静态扫掠](../../study/phase13/physical/oriented.md)
- [哪些问题值得再做一轮](../../study/phase13/research.md)
- [独立复核与勘误](../../study/phase13/review.md)
- [VR-Robo 迁移承诺](../../study/phase13/vr/commitment.md)

### 原始协议、决策与验收

- [Fly2Twin Phase XIII 场景包随附说明](../../study/phase13/NOTICE.md)
- [Phase XIII 进度与续接](../../study/phase13/STATUS.md)
- [时间、存储与人工投入](../../study/phase13/cost.md)
- [Habitat-GS 实验记录](../../study/phase13/habitat/STATUS.md)
- [开发结束后的确认方案](../../study/phase13/lock.md)
- [Phase XIII 事前方案 · 2026-12-23](../../study/phase13/protocol.md)


## 阶段 XIV

前置知识包括 相机 z、固定分母和独立碰撞。这一组讨论「低位图像怎样改变网格可观测性」。动手时可先看 LEARN，再核对传感器和物理误放。随后读 阶段 XV。

[阶段快照](https://github.com/780308/fly2twin/tree/5e3eab9b337a3b4ebe4b4d27c3299252bfa50620) · 原实验按其阶段环境阅读。

### 课程、章节与练习

- [同一间客厅，离地 18 厘米时发生了什么](../../study/phase14/LEARN.md)

### 实验案例、复跑与诊断

- [第十四阶段　相机降到 18 厘米后，重建还能用吗](../../study/phase14/README.md)
- [E3 独立物理资产对照](../../study/phase14/evidence/physical/README.md)
- [ICL RGB-D 传感器标定](../../study/phase14/evidence/sensor/README.md)
- [lesson support](../../scripts/phase14/review/lesson_support.py)
- [唯一可选小对照的事前条件](../../study/phase14/explore-lock.md)

### 原始协议、决策与验收

- [第十四阶段运行计划　2026-12-24](../../study/phase14/PLAN.md)
- [第十四阶段运行记录](../../study/phase14/STATUS.md)
- [第十四阶段预注册协议　ICL Living Room](../../study/phase14/protocol.md)


## 阶段 XV

前置知识包括 网格、共视和图像匹配。这一组讨论「为何任务引导并未稳定胜出，找到参考图后位姿怎样解出」。动手时可对照候选筛法与独立房间准备。随后读 阶段 XVI。

[阶段快照](https://github.com/780308/fly2twin/tree/d42357cf70e4dfc0a5c2a70a0efee01affd8a80e) · 原实验按其阶段环境阅读。

### 课程、章节与练习

- [找到参考图，为什么还不知道自己在哪儿？](../../study/phase15/LEARN.md)

### 实验案例、复跑与诊断

- [第十五阶段｜低位视觉定位，先看图库找到了什么](../../study/phase15/README.md)
- [King’s Hall 独立房间准备](../../study/phase15/room/README.md)
- [先采选点证据](../../study/phase15/selection/README.md)

### 原始协议、决策与验收

- [第十五阶段执行和恢复](../../study/phase15/STATUS.md)
- [M90 rank_input_npySHA=PASS, self, n/top1,top5 ［96, 96］ 40 0 0 best_eligible min/med/max ［38.0, 65.0, 89.0］ full permutation eq True top5eq True max cosine diff ](../../study/phase15/evidence/review/formal.txt)
- [Room coverage 40/40, median build distance 0.492 m, footprint overlap 18/40](../../study/phase15/evidence/review/portable.txt)
- [第十五阶段预注册协议](../../study/phase15/protocol.md)


## 阶段 XVI

前置知识包括 候选库和 PnP。这一组讨论「检索截断、局部匹配和几何各在哪里丢信息」。动手时可读第 52 名、NetVLAD 和试验协议。随后读 阶段 XVII。

[阶段快照](https://github.com/780308/fly2twin/tree/2a8aa851de645dc465581ddaf7f63a4a444352de) · 原实验按其阶段环境阅读。

### 课程、章节与练习

- [第 52 名怎么帮机器人找回了位置？](../../study/phase16/LEARN.md)

### 实验案例、复跑与诊断

- [Fly2Twin XVI｜为什么有可用的三维地图，机器人还是找不到位置？](../../study/phase16/README.md)
- [hloc NetVLAD 地点检索](../../study/phase16/evidence/vpr/README.md)

### 原始协议、决策与验收

- [XVI 实验与恢复记录](../../study/phase16/STATUS.md)
- [XVI 预注册 · 机器人定位信息损失](../../study/phase16/protocol.md)


## 阶段 XVII

前置知识包括 PnP、划分切分和阈值解释。这一组讨论「什么时候应该重排、拒绝或保留原默认」。动手时可复算单帧案例，用冻结提交重跑全量核验。随后读 研究方向。

[阶段快照](https://github.com/780308/fly2twin/tree/115f9dd5274e9210455f24e555228464864d9c18) · 原实验按其阶段环境阅读。

### 课程、章节与练习

- [为什么 304 个内点可能输给 117 个？](../../study/phase17/LEARN.md)

### 交互、影片与展示

- [Phase XVII 案例检查器模板](../../scripts/phase17/inspector/index.html) · [取回含数据的页面](../phase17/STATUS.md)

### 实验案例、复跑与诊断

- [第 17 阶段｜机器人在照片网格中该选哪个位姿，何时拒绝定位？](../../study/phase17/README.md)
- [部署成本证据](https://github.com/780308/fly2twin/blob/6bc592cf0771708cec3478ab5868cbbb75d68081/study/phase17/evidence/costs/README.md) · 历史快照 · [现用入口](../../study/phase17/evidence/costs/FIELDS.md)
- [房间、路线和资产核验](https://github.com/780308/fly2twin/blob/6bc592cf0771708cec3478ab5868cbbb75d68081/study/phase17/evidence/scene/README.md) · 历史快照 · [现用入口](../../study/phase17/evidence/scene/SOURCES.md)
- [计时字段和统计口径](../../study/phase17/evidence/costs/FIELDS.md)
- [场景来源和机位清单说明](../../study/phase17/evidence/scene/SOURCES.md)

### 原始协议、决策与验收

- [第 17 阶段运行与复核索引](../../study/phase17/STATUS.md)
- [XVII 位姿核验预注册](../../study/phase17/protocol.md)


## 在线与离线展示

- [中期演示与讲解](https://780308.github.io/fly2twin/) · [房间轮驱](https://780308.github.io/fly2twin/#tum) · [重建流程](https://780308.github.io/fly2twin/#reconstruction) · [大厅长程](https://780308.github.io/fly2twin/#hall)
- [首周数据与操作入口](https://780308.github.io/fly2twin/weekly/2026-11-29/) · [仿真回放](https://780308.github.io/fly2twin/weekly/2026-11-29/replay.html) · [交互场景](https://780308.github.io/fly2twin/weekly/2026-11-29/scene.html) · [离线下载说明](https://780308.github.io/fly2twin/weekly/2026-11-29/downloads/)
- [Windsor 展示](https://780308.github.io/fly2twin/showcase/windsor/) · [Windsor 表面](https://780308.github.io/fly2twin/showcase/windsor/surface.html) · [Windsor 查看器](https://780308.github.io/fly2twin/showcase/windsor/viewer/)
- [Phase XI 原生影片](https://780308.github.io/fly2twin/showcase/phase11/) · [Phase XII 同帧比较](https://780308.github.io/fly2twin/showcase/phase12/) · [Phase XIII 离线阅读包](../phase13/replay/README.md#可直接阅读的整包) · [Phase XVII 案例取回](../phase17/STATUS.md)

发布源码与素材固定版本见机器清单的 `pages` 组。
