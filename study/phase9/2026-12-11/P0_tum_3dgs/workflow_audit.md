# TUM Freiburg1 Room 的现有工作流

审计基准为 `2be342d9a6422910815f97c75352b26640d04d73`。原始归档重新计算 SHA-256 为 `5ace47a1d2e53696bc939a84999293a04a7226958e848a609666691fd3cc38da`。实际 Phase VIII USD 和重新打开的 T0 使用同一个 345,681 顶点、601,282 面的 RGB-D TSDF 网格，源 PLY SHA-256 为 `d458d60651ba3684fec98a2b730be7d0d0c3ab7833905f431fc682937401de9c`。Phase VIII 离线包通过历史 SHA-256 校验。冻结帧表与 survey 的哈希见配置。 [正式回放的历史记录](../../../phase8/experiment_report.md) · [本轮输入审计](input_audit.json) · [本轮协议](configs/protocol.json)

| 审计问题 | 主线和历史证据 |
| --- | --- |
| 主线是否已有完整路径 | 有。Phase II M6 TUM 的 `reproduce_tum.sh` 接上 RGB-D survey、Kinect 测量、训练 TSDF 点、`recon.gaussian.train` 优化及完整 Gaussian PLY 导出。通用 `recon.cli` 配置入口主要处理项目内部格式，TUM 专用入口在研究目录。 |
| 是否直接读取 TUM | Phase II 入口先读取 TUM 图像、深度、原始 RGB/深度时间戳及动捕轨迹，建立冻结 survey。后续适配使用 survey 内参和逐帧动捕位姿，并按路径读原图和深度。 |
| 是否有深度监督 | 有。原生训练器接收外部深度，使用有效像素上的逆光轴深度 Pearson 损失。Phase II 同时从仅训练侧 TSDF 抽取初始点。 |
| 是否固定训练和留出 | 有。历史 362/91 划分在融合前冻结。Phase II 从导出 PLY 重开并评价固定的 91 个留出相机。 |
| 可否独立展示 | 可。历史 PLY 曾转换成 Isaac Sim 6 原生 Gaussian USD，同一米制世界里重开并核对坐标。历史 GPU 视口截图未生成，当时的可见留出图由 PLY 重开渲染。本轮另在 Spark/Three.js 中载入了新 PLY。 |
| 历史 Gaussian 证据强度 | 源码和运行产物齐全。现存 2,000 步优化回执、SH3 训练配置、相机档案、逐帧 CSV、877,965 个高斯 PLY 和二进制 USD 子层。历史报告的 19.19 dB 与 6.84 cm 属于其评价协议，当时的深度时间对齐、损失和误差聚合与本轮不同。 |

[Phase II 实验与历史入口](../../../phase2/2026-12-01/M6_navigation/tum_metric_scene.md) · [原始训练与导出](../../../../recon/gaussian/train.py) · [Phase VIII 场景构建](../../../../scripts/phase8/scene/build_room.py)

本轮新增 Phase IX 输入适配，利用训练 RGB 特征和固定动捕三角化出独立 T1 种子，复用历史 T2 初始化和现有训练器。T2 将 Kinect 深度按各自时间戳的动捕变换到 RGB 相机，再 z-buffer。两个候选训练完才重新使用留出相机进行导出和评分。同时补齐 T0 同机位 RGB、同域深度、法线、点到实测 TSDF 距离、独立浏览器和逐帧记录。 [实验设计](experiment_design.md) · [复现](reproduce.md)
