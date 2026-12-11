# P1 运行环境与登记约定

P1 的输入和回执均在项目相邻的 fly2twin_work 目录，脚本由主线 2be342d9a6422910815f97c75352b26640d04d73 派生的 Phase IX 分支运行。各 Isaac Sim 启动时生成独立的 source_commit.txt、source_status.txt、code.sha256、start_utc.txt 与 command.sh。登记以每次实际启动源码记录为准。主机 CPU 实验没有统一的启动记录器，时间采用各原始日志或首个产物的文件系统创建时间。登记从运行日志确认已有的输入和配置 SHA。早期 CPU 启动缺少源码快照，初次代码故障的源码文件 SHA 留空。以当前实现重开时先运行 P1 的 SHA 检查并使用新输出目录。[运行登记](run_registry.csv) · [复现入口](reproduce.md)

| 环境 | 软件与运行参数 |
| --- | --- |
| 原始射线和报表 | fly2twin_work/environment/native/bin/python，Python 3.11.16，NumPy 1.26.4，SciPy 1.15.3，OpenCV 4.11.0，Numba 0.68.1，Pillow 11.2.1。TUM 地图使用 OMP_NUM_THREADS=2、OPENBLAS_NUM_THREADS=2。 |
| King’s Hall 地图 003 | 使用相同原始射线环境，并从 pgsr_r0 环境加载 Open3D 0.19.0。OMP_NUM_THREADS=4，OPENBLAS_NUM_THREADS=2。 |
| 路线和图 | s20_work/method_baselines/environments/pgsr_r0/bin/python，Python 3.11.16，SciPy 1.15.3，Matplotlib 3.11.2。路线使用 OMP_NUM_THREADS=2、OPENBLAS_NUM_THREADS=2。 |
| USD 组合 | s20_work/floor9_minimal_scene_pilot/environment/bin/python，Python 3.10.21，OpenUSD 0.25.11，NumPy 1.26.4。 |
| PhysX | 本地 Isaac Sim 5.0.0 镜像 isaac-sim-5.0.0-turbovnc:local，SHA-256 镜像 ID 为 09619306e2f2ac8ab7f8ee9ebd2e4182e7cbf122148f706e9e8aa5caa3980da9。容器内禁网络、OPENBLAS_NUM_THREADS=1、OMP_NUM_THREADS=2。CPU 120 Hz 物理，dry/formal 使用禁 NVIDIA 的 runc 容器。 |
| 原生录制 | RTX PRO 6000 Blackwell Workstation Edition，驱动 580.142，总显存 97,887 MiB。录制用捕获 Kit 和 580.142 图形运行库，RGB 从 Hydra RTX 原生视口 LdrColor 写出。预检及录制过程保留显存实读。 |
| 后处理 | 原始射线 Python 环境。FFmpeg 7.0.2 和 ffprobe 8.1.2，libx264 H.264，BT.709，1920 × 1080、30 FPS。解码核对全帧呈现时间戳。 |

登记中的 input_sha256_map 和 config_sha256_map 是 JSON 字典。USD 运行的 package_receipt.json 包含所有子层和地图 SHA。TUM 深度 PNG 全部见 input_depth_manifest.csv，其 SHA 见建图登记。SHA 清单把本轮小回执与运行工作盘证据绑定。[TUM 建图回执](occupancy/tum_map_summary.json) · [King’s Hall 建图回执](occupancy/kings_hall_map_summary.json)
